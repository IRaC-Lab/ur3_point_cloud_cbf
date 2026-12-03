# UR3 Point Cloud–CBF Workspace

A ROS 2 Humble research implementation of human–robot collision avoidance for **UR3 (CB-series, non-e) pick-and-place tasks**, using two Intel RealSense D435 cameras, YOLOv8 segmentation, point clouds, Control Barrier Functions (CBFs), and a Robotiq 2F-85 gripper.

> **Research prototype, not a certified safety system.** Before enabling motion, verify robot calibration, camera TFs, TCP, target poses, collision geometry and independent safeguarding/emergency stop. Never assume the reference configuration is safe for another workcell.

## 1. Overview

```text
Dual RealSense D435 → YOLOv8n-seg → Human point cloud
    → Human–robot distance / obstacle position and velocity
    → Cartesian P/DLS + lateral avoidance + CBF-QP
    → Joint velocity commands → UR3
```

- `src/ur3_human_cbf/`: perception, point cloud and distance estimation.
- `src/ur3_cartesian_pick_place/`: pick-and-place controller, CBF-QP, 15 robot/gripper spheres and 3 conditional payload spheres, work-table and singularity constraints.
- `tools/`, `tests/`, `docs/`: analysis scripts, offline checks and technical documentation.

The distance node evaluates point-cloud proximity for each active sphere; the controller receives a filtered representative obstacle point and its estimated velocity, not a per-sphere array of nearest human points.

## 2. Requirements

| Component | Tested Jetson configuration |
| --- | --- |
| Device | NVIDIA Jetson AGX Orin (ARM64) |
| OS / ROS / Python | Ubuntu 22.04.5 / ROS 2 Humble / Python 3.10.12 |
| Jetson Linux / CUDA / TensorRT | R36.4.7 / 12.6 / 10.3.0 |
| Robot / gripper | UR3 (non-e) / Robotiq 2F-85 |
| Cameras | Intel RealSense D435 × 2 |
| Model / control | YOLOv8n-seg, 416 × 416, FP16 / CPU JAX |

A compatible NVIDIA GPU PC can also be used. Install [ROS 2 Humble](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html), a compatible CUDA/TensorRT stack (including Python bindings), and the robot-side [External Control program and calibration](https://docs.universal-robots.com/Universal_Robots_ROS2_Documentation/doc/ur_robot_driver/ur_robot_driver/doc/installation/robot_setup.html) first. The steps below assume these system prerequisites are available.

## 3. Installation

### 3.1 Clone and install ROS dependencies

```bash
sudo apt update
sudo apt install -y git python3-pip python3-venv \
  python3-colcon-common-extensions python3-rosdep python3-vcstool \
  ros-humble-ur ros-humble-ros2controlcli
# Only if the RealSense ROS driver is not already installed:
# sudo apt install -y ros-humble-realsense2-camera

cd ~
git clone https://github.com/IRaC-Lab/ur3_point_cloud_cbf.git
cd ~/ur3_point_cloud_cbf
source /opt/ros/humble/setup.bash
# Run once if rosdep has not been initialized: sudo rosdep init
rosdep update
rosdep install --from-paths src --ignore-src --rosdistro humble -r -y
```

Skip installing drivers that are already working. If apt binaries are unavailable, follow the [UR driver](https://github.com/UniversalRobots/Universal_Robots_ROS2_Driver) or [RealSense ROS wrapper](https://github.com/realsenseai/realsense-ros) source-build instructions.

### 3.2 Python environment (optional, recommended)

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip wheel
touch .venv/COLCON_IGNORE
```

`--system-site-packages` keeps ROS 2 and system TensorRT bindings accessible. If using an existing system Python environment, skip this block, install Python packages with `--user` as appropriate, and check for conflicts. Do not use `sudo pip`.

### 3.3 Install Python libraries

```bash
python3 -m pip install numpy==1.26.4 scipy==1.11.4

# Jetson ARM64 / CUDA 12.6 only:
python3 -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url=https://pypi.jetson-ai-lab.io/jp6/cu126
```

For an x86_64 PC or a different JetPack/CUDA release, install compatible PyTorch and TorchVision builds from the [PyTorch selector](https://pytorch.org/get-started/locally/) or [NVIDIA Jetson guide](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html) instead.

```bash
# Tested Jetson package versions; keep the installed CUDA-enabled torch build.
python3 -m pip install --only-binary=open3d open3d==0.20.0
python3 -m pip install ultralytics==8.3.200 opencv-python==4.11.0.86 \
  numpy==1.26.4 scipy==1.11.4 torch==2.8.0 torchvision==0.23.0
python3 -m pip install jax==0.4.30 jaxlib==0.4.30 \
  cbfpy==0.1.0 qpax==0.1.4 onnx==1.17.0
python3 -m pip check
```

On a PC with a different compatible PyTorch pair, substitute those two version pins in the second command. Keep NumPy 1.x for Humble's `cv_bridge`, and keep the four CBF-related versions together. CBFpy 0.0.3 is incompatible with the controller's additional `obstacle_velocity` argument. PyYAML, pandas and matplotlib were inherited from Ubuntu in the tested installation; if missing, install `python3-yaml`, `python3-pandas`, and `python3-matplotlib` via apt (the latter two are for analysis).

Verify the environment:

```bash
python3 - <<'PY'
import rclpy, numpy, cv2, yaml, open3d, torch, torchvision, tensorrt
import ultralytics, jax, jaxlib, cbfpy, qpax
from cv_bridge import CvBridge
from importlib.metadata import version
for p in ('jax', 'jaxlib', 'cbfpy', 'qpax'):
    print(p, version(p))
assert torch.cuda.is_available(), 'CUDA unavailable'
print(torch.ones(3, device='cuda'))
img = numpy.zeros((10, 10, 3), dtype=numpy.uint8)
b = CvBridge()
assert numpy.array_equal(img, b.imgmsg_to_cv2(b.cv2_to_imgmsg(img, 'bgr8'), 'bgr8'))
print('Imports, CUDA and CvBridge OK')
PY
```

### 3.4 Generate the TensorRT model

The engine is not included in Git. Generate it once on the target GPU or provide a known compatible engine.

```bash
python3 - <<'PY'
from ultralytics import YOLO
model = YOLO('yolov8n-seg.pt')
model.export(format='engine', imgsz=416, half=True, device=0,
             batch=1, dynamic=False, simplify=False)
PY
```

`simplify=False` avoids the observed ARM64 `onnxruntime-gpu` installation failure. Engine building may produce no logs for several minutes; it took about seven minutes on the tested Jetson. Check GPU activity with `tegrastats` if needed.

```bash
python3 - <<'PY'
import numpy as np
from ultralytics import YOLO
model = YOLO('yolov8n-seg.engine', task='segment')
model.predict(np.zeros((416, 416, 3), dtype=np.uint8), imgsz=416, device=0)
print('TensorRT inference OK')
PY
```

No detections are expected for the black test image. The model input size must match the launch setting (default 416).

## 4. Configure the hardware

Replace all `YOUR_...` placeholders with actual values. The tracked YAML files contain laboratory reference settings; keep them unchanged and edit local copies.

**Robot:** set the host Ethernet address (`YOUR_HOST_IP`) on the same subnet as `YOUR_UR3_IP`, without duplicate addresses. Set the robot-side External Control host address to `YOUR_HOST_IP` and follow the UR driver calibration guide.

**Cameras:** connect both D435 devices, identify their serial numbers and configure a local file:

```bash
rs-enumerate-devices -s
cp -n src/ur3_human_cbf/config/camera_setup.example.yaml \
  src/ur3_human_cbf/config/camera_setup.local.yaml
nano src/ur3_human_cbf/config/camera_setup.local.yaml
```

Set the respective `serial_no` fields to `YOUR_CAMERA1_SERIAL` and `YOUR_CAMERA2_SERIAL`. Update `translation_xyz`, `rotation_xyzw` and frame names using measured camera-to-robot extrinsics. Verify TF alignment in RViz.

**Gripper and workcell:**

```bash
mkdir -p local_config
cp -n src/ur3_cartesian_pick_place/config/pick_place_human_cbf_params.yaml \
  local_config/pick_place_human_cbf_params.yaml
nano local_config/pick_place_human_cbf_params.yaml
```

Set `gripper_ip` to `YOUR_GRIPPER_IP` and verify the gripper port (reference: 63352), A/B target poses, TCP, velocity/acceleration limits, table/base geometry and observation timeout. Inspect `src/ur3_cartesian_pick_place/config/ur3_collision_spheres.yaml`; the reference payload is approximately 145 × 80 × 60 mm. Adapt the sphere model if needed and supply the same `sphere_config` to both nodes. Local configuration files are Git-ignored.

## 5. Build and test (no robot motion)

With the intended Python environment active:

```bash
python3 "$(command -v colcon)" build --symlink-install \
  --packages-select ur3_human_cbf ur3_cartesian_pick_place
source install/setup.bash
ros2 pkg executables ur3_human_cbf
ros2 pkg executables ur3_cartesian_pick_place
```

If using system Python, `colcon build --symlink-install` is also suitable. With a virtual environment, verify the entry-point shebangs use its Python:

```bash
find -L install -type f \( -path '*/lib/ur3_human_cbf/*' \
  -o -path '*/lib/ur3_cartesian_pick_place/*' \) -exec head -n 1 {} \;
```

Run the offline checks from the workspace root:

```bash
python3 tools/checks/check_payload_config.py
python3 tools/checks/check_singularity_offline.py
python3 tests/test_payload_csv_logging_offline.py
python3 tests/test_singularity_offline.py
python3 tests/test_portability_config_offline.py
```

Expected: all checks pass. These checks do not validate physical sphere placement or a complete CBFpy QP solve.

## 6. Run the system

Run the following setup in **each new terminal**. Adjust the workspace path if cloned elsewhere. The virtual environment line is optional.

```bash
cd ~/ur3_point_cloud_cbf
source /opt/ros/humble/setup.bash
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
source install/setup.bash
export YOLO_ENGINE="$PWD/yolov8n-seg.engine"
export UR3_CAMERA_CONFIG="$PWD/src/ur3_human_cbf/config/camera_setup.local.yaml"
```

If using an engine stored elsewhere, set `YOLO_ENGINE` to its absolute path (`YOUR_ENGINE_PATH`).

### Terminal 1 — UR3 driver

Verify network connectivity and the robot-specific calibration/driver options first. Replace `YOUR_UR3_IP` with the actual address (no leading `$`).

```bash
ping -c 4 YOUR_UR3_IP
ros2 launch ur_robot_driver ur_control.launch.py \
  ur_type:=ur3 robot_ip:=YOUR_UR3_IP
```

### Terminal 2 — Cameras and point cloud

```bash
ros2 launch ur3_human_cbf point_cloud.launch.py view_img:=true
```

Omit `view_img:=true` for headless use. In a separate terminal, check the following while the robot is stationary:

```bash
ros2 topic hz /person_point_cloud_voxel_050mm
# Ctrl+C, then:
ros2 topic echo /person_point_cloud_voxel_050mm --once --field width
```

With a detected person in the configured region, expect a nonempty point cloud. Verify both camera streams, masks and TFs before enabling motion.

### Terminal 3 — Activate velocity control

With the workcell cleared, independent safeguards ready and External Control configured/running, check the actual robot state and controller states:

```bash
ros2 topic echo /joint_states --once
ros2 control list_controllers
```

If `scaled_joint_trajectory_controller` is active, switch to velocity control:

```bash
ros2 control switch_controllers --deactivate scaled_joint_trajectory_controller \
  --activate forward_velocity_controller --strict
```

If `joint_trajectory_controller` is active instead, substitute its name. If no conflicting motion controller is active and the velocity controller is loaded but inactive, use `ros2 control switch_controllers --activate forward_velocity_controller --strict`. Skip switching if already active. If missing, configure the velocity controller through the UR driver. Confirm `forward_velocity_controller` and `joint_state_broadcaster` are active, joint order is correct, and no unintended velocity publisher exists.

### Terminal 4 — CBF pick-and-place

**This launch can start physical motion.** Confirm the robot pose, perception, local parameters and independent emergency stop. Supervise a low-speed initial test with no person in the motion area; stop on invalid sensor/state data or unexpected motion.

```bash
ros2 launch ur3_cartesian_pick_place pick_place_human_cbf.launch.py \
  controller_config:="$PWD/local_config/pick_place_human_cbf_params.yaml"
```

Optional overrides: `distance_config:=...`, `sphere_config:=...`. Do not run another velocity-command publisher concurrently.

## 7. FPS, latency and analysis

FPS benchmark (stop the normal camera launch first):

```bash
ros2 launch ur3_human_cbf point_cloud_fps.launch.py fps_camera:=1
# Repeat with fps_camera:=2
```

Integrated latency experiment (UR driver runs separately; this launch can move the robot after readiness). Use instead of the normal perception and CBF launches, not simultaneously:

```bash
ros2 launch ur3_cartesian_pick_place final18_latency.launch.py \
  controller_config:="$PWD/local_config/pick_place_human_cbf_params.yaml"
# Optional: require_human_detection:=true
```

To add only the passive recorder to an existing run:

```bash
ros2 launch ur3_cartesian_pick_place final18_latency_recorder.launch.py
```

Default logs: `~/ur3_cbf_logs/`. Analyze the relevant CSV files (replace the sample filenames):

```bash
python3 tools/analysis/analyze_final18_latency.py \
  ~/ur3_cbf_logs/final18_latency_matched_YYYYMMDD_HHMMSS.csv --carrying-only
python3 tools/analysis/analyze_final18_latency.py \
  ~/ur3_cbf_logs/final18_controller_cycles_YYYYMMDD_HHMMSS.csv --carrying-only
python3 tools/analysis/plot_final_trajectory.py \
  ~/ur3_cbf_logs/pick_place_cbf_YYYYMMDD_HHMMSS.csv
```

`--carrying-only` selects the 18-active-sphere condition. `cbfpy_filter_ms` measures the full filter call, not only the QP solver. Camera-to-command latency excludes physical robot response. See [latency documentation](docs/LATENCY.md) for measurement details.

## 8. Troubleshooting

| Error / symptom | Solution |
| --- | --- |
| apt `404 Not Found` | Run `sudo apt clean` and `sudo apt update`; if package lists remain stale, refresh `/var/lib/apt/lists/` and retry. Avoid unnecessary full system upgrades. |
| rosdep `Invalid email` | Remove leading whitespace in the maintainer email attribute in the affected `package.xml` (older checkout). |
| `onnxruntime-gpu` / `No module named onnx` | Install `onnx==1.17.0` and export with `simplify=False`. |
| TensorRT export appears stalled | Check `tegrastats`; tactic profiling may be quiet for several minutes. |
| `pynacl ... requires cffi` | Run `python3 -m pip install cffi` in the intended environment, then `python3 -m pip check`. |
| `ModuleNotFoundError` during launch | Source ROS and the correct Python environment; check executable shebangs and rebuild with that interpreter if needed. |
| `invalid choice: control` | Install `ros-humble-ros2controlcli`. |
| RViz robot missing / spawner timeout | Check earlier UR driver logs, robot IP (no `$`), network, External Control and `/joint_states`. |
| `Error switching controllers` | Check actual active/inactive states, External Control and claimed interfaces before switching. |
| `f() missing ... obstacle_velocity` | Install `cbfpy==0.1.0 qpax==0.1.4 jax==0.4.30 jaxlib==0.4.30`; do not change CBF formulas to work around this. |
| No camera / cloud / TF output | Check serial numbers, USB power/bandwidth, aligned depth, TF and engine path. |
| Incomplete ROS node list | Check ROS domain/middleware; run `ros2 daemon stop` then `ros2 daemon start`. |
| No latency rows / TCP stalls | Inspect human detection, timestamps, target reachability, workcell geometry and CBF/QP diagnostics; do not disable safety constraints to force motion. |

## 9. Validation and technical notes

Deployment on a separate Jetson AGX Orin succeeded with the existing laboratory UR3 and camera workcell: dependency installation, ROS build, five offline checks, FP16 engine generation/inference, point-cloud streaming, UR driver connection and reported CBF controller operation. ROS 2, CUDA, TensorRT and the RealSense wrapper were already installed. The consolidated instructions have not been rerun from a factory-clean image, and these core package pins are not a complete lockfile. This deployment is not a new quantitative collision-avoidance or safety-certification experiment.

The system uses a fixed calibrated task, workcell and payload. Sensing/communication delays and soft CBF constraints limit safety guarantees; independent safeguarding is required.

- [Latency measurement](docs/LATENCY.md)
- [Payload and work-table CBF](docs/PAYLOAD_CBF.md)
- [Singularity CBF and command guard](docs/SINGULARITY_CBF.md)
- [Model directory](src/ur3_human_cbf/models/README.md)
- [Ultralytics export](https://docs.ultralytics.com/modes/export/) · [TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/latest/) · [JAX](https://docs.jax.dev/en/latest/installation.html) · [CBFpy](https://pypi.org/project/cbfpy/)
