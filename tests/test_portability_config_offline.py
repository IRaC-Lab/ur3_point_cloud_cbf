from __future__ import annotations
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import types
import yaml

root=Path(__file__).resolve().parents[1]
human=root/'src/ur3_human_cbf'

# Build a lightweight stand-in for the ament package-index in this runtime.
ament=types.ModuleType('ament_index_python')
packages=types.ModuleType('ament_index_python.packages')
class PackageNotFoundError(Exception):pass
share=[str(human)]
def get_share(name):
    assert name=='ur3_human_cbf'
    if share[0] is None:raise PackageNotFoundError()
    return share[0]
packages.get_package_share_directory=get_share
packages.PackageNotFoundError=PackageNotFoundError
sys.modules['ament_index_python']=ament
sys.modules['ament_index_python.packages']=packages

spec=importlib.util.spec_from_file_location('portable',human/'ur3_human_cbf/deployment.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

# Original calibrated TF values in standalone example.
config=module.load_camera_setup()
assert module.camera_serial_argument(config,'camera1')=="'920312072876'"
assert module.camera_serial_argument(config,'camera2')=="'920312072654'"
assert module.camera_tf_arguments(config, 'camera1')==[
    '-0.481806','0.989606','1.146273',
    '-0.181844','0.774186','-0.584559','0.160811',
    'base','camera1_color_optical_frame'
]
assert module.camera_tf_arguments(config, 'camera2')==[
    '-0.710031','1.012361','1.127877',
    '-0.099133','0.775629','-0.61316','0.112284',
    'base','camera2_color_optical_frame'
]

# Without model, a clear package path is returned rather than an old ~/ws path.
assert module.default_engine()==str(human/'models/yolov8n-seg.engine')

with tempfile.TemporaryDirectory() as temp:
    temp=Path(temp)
    engine=temp/'my.engine'
    engine.write_bytes(b'example')
    os.environ['YOLO_ENGINE']=str(engine)
    assert module.default_engine()==str(engine)
    os.environ.pop('YOLO_ENGINE')

    # Model is discovered from the installed ROS package models/ directory.
    share[0]=str(temp)
    (temp/'models').mkdir()
    (temp/'models/yolov8n-seg.engine').write_bytes(b'test')
    assert module.default_engine()==str(temp/'models/yolov8n-seg.engine')
    share[0]=str(human)

    # User settings should override both serials and TF, preserving parsing.
    custom=yaml.safe_load((human/'config/camera_setup.example.yaml').read_text())
    custom['camera1']['serial_no']='123456'
    custom['camera1']['translation_xyz']=[1,2,3]
    cam=temp/'camera_setup.local.yaml'
    cam.write_text(yaml.safe_dump(custom))
    os.environ['UR3_CAMERA_CONFIG']=str(cam)
    actual=module.load_camera_setup()
    assert module.camera_serial_argument(actual,'camera1')=="'123456'"
    assert module.camera_tf_arguments(actual,'camera1')[:3]==['1','2','3']
    os.environ.pop('UR3_CAMERA_CONFIG')

# Also runs if package index is unavailable but sources exist.
share[0]=None
assert module.load_camera_setup()['parent_frame']=='base'
assert module.default_engine().endswith('models/yolov8n-seg.engine')
print('PASS: engine precedence, default/source paths, camera TFs, local config overrides')
