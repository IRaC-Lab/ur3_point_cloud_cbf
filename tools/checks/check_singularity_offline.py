#!/usr/bin/env python3
"""Offline check of the current singularity CBF, without ROS 2 or CBFpy.

Uses the real UR3SphereCBFConfig source extracted from the controller, then
checks JAX vs numpy kinematics, barrier dimensions, and directional derivative.
This does NOT simulate the controller, ROS2 timing, or hardware motion.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import os
os.environ.setdefault('XLA_FLAGS', '--xla_cpu_multi_thread_eigen=false')
os.environ.setdefault('JAX_ENABLE_X64', 'True')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import yaml

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
CTRL = WORKSPACE_ROOT / 'src/ur3_cartesian_pick_place/ur3_cartesian_pick_place/pick_place_original_cbf_controller.py'
KIN = WORKSPACE_ROOT / 'src/ur3_cartesian_pick_place/ur3_cartesian_pick_place/ur3_kinematics.py'
CONF = WORKSPACE_ROOT / 'src/ur3_cartesian_pick_place/config'

class CBFConfig:  # Minimal base used for this offline formula-only check
    def __init__(self, **kwargs):
        self._offline_params = kwargs

source = ast.parse(CTRL.read_text(encoding="utf-8"))
cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'UR3SphereCBFConfig')
module = ast.Module(body=[cls], type_ignores=[])
context = dict(CBFConfig=CBFConfig, jax=jax, jnp=jnp, np=np, List=list, float=float)
from typing import List
context['List'] = List
context['CollisionSphere'] = SimpleNamespace
exec(compile(module, str(CTRL), 'exec'), context)
UR3SphereCBFConfig = context['UR3SphereCBFConfig']
spec = importlib.util.spec_from_file_location('ur3_kin', KIN)
kinmodule = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kinmodule)
kin = kinmodule.UR3Kinematics((0.0, 0.0, 0.160))

yaml_spheres = yaml.safe_load((CONF/'ur3_collision_spheres.yaml').read_text(encoding="utf-8"))['collision_spheres']
spheres = [SimpleNamespace(name=s['name'], group=s.get('group','robot'),
                           link_index=s['link_index'],radius=s['radius'],
                           fraction=s.get('fraction',1.), local_offset=s.get('local_offset'))
           for s in yaml_spheres]
yaml_params = yaml.safe_load((CONF/'pick_place_human_cbf_params.yaml').read_text(encoding="utf-8"))['ur3_pick_place_old_avoidance_cbf_controller']['ros__parameters']
assert yaml_params['singularity_cbf_enabled'] is True
assert not any(k.startswith('singularity_guard_') and k!='singularity_command_lookahead_s'
               for k in yaml_params)
base_kwargs=dict(obstacle_radius=0., capsule_half_height=0., margin=.04,
    base_plate_height=0.,base_plate_size_x=.5,base_plate_size_y=.5,
    base_mount_radius=.095,base_plate_margin=.01,base_plate_cbf_enabled=True,
    work_table_height=0.,work_table_size_x=.91,work_table_size_y=.61,
    work_table_center_x=0.,work_table_center_y=.555,work_table_margin=.01,
    work_table_cbf_enabled=True,work_table_gamma=1.,
    work_table_apply_mask=[True]*len(spheres),gamma=1.,base_plate_gamma=1.,
    max_speed=.2,slack_weight=20000.,
    singularity_cbf_enabled=True,singularity_manipulability_min=.0005,
    singularity_cbf_gamma=2.,tcp_offset_xyz=(0.,0.,.16))
config=UR3SphereCBFConfig(spheres,**base_kwargs)
assert len(spheres)==18, f'Unexpected number of spheres {len(spheres)}'
q = np.array([-5.1,-1.2,-1.1,4.0,4.6,-1.0],float)
Jnp = kin.tcp_pose_and_jacobian(q)[2]
Jjax = np.asarray(config._tcp_geometric_jacobian(jnp.asarray(q)))
assert np.allclose(Jnp,Jjax,atol=1e-12), f'Jacobian mismatch {np.max(abs(Jnp-Jjax))}'
mu = abs(float(np.linalg.det(Jnp)))
h = float(config._singularity_h(jnp.asarray(q)))
assert np.isclose(h, mu/.0005-1., atol=1e-7)
z=np.concatenate([q,np.array([1.,.3,1.]),np.array([1.,1.])])
h_values=np.asarray(config.h_1(jnp.asarray(z),jnp.zeros(3)))
assert h_values.shape==(3*len(spheres)+1,),h_values.shape
alpha=np.asarray(config.alpha(jnp.asarray(h_values)))
assert alpha.shape==h_values.shape
assert np.isclose(alpha[-1],2*h_values[-1]),(alpha[-1], h_values[-1])
# Directional CBF derivative from autodiff must agree with finite differences.
gr=np.asarray(jax.grad(config._singularity_h)(jnp.asarray(q)))
v=np.array([.025,-.015,.03,.005,-.02,.01])
eps=1e-5
finite=(float(config._singularity_h(jnp.asarray(q+eps*v))) -
        float(config._singularity_h(jnp.asarray(q-eps*v))))/(2*eps)
assert np.isfinite(gr).all() and np.isclose(gr@v,finite,rtol=1e-4,atol=1e-6),(gr@v,finite)
# Actual near-straight-elbow pose measured by user must be flagged for threshold validation.
qnear=np.array([-5.546156946812765,-.9109185377704065,.01947021484375,
                5.413692474365234,4.737599849700928,-1.015444580708639])
h_near=float(config._singularity_h(jnp.asarray(qnear)))
assert h_near<0,('expected threshold violation at prior measured pose',h_near)
# Disabled mode must keep exact old constraint count.
base_kwargs['singularity_cbf_enabled']=False
config_off=UR3SphereCBFConfig(spheres,**base_kwargs)
assert np.asarray(config_off.h_1(jnp.asarray(z),jnp.zeros(3))).shape==(3*len(spheres),)
# Test the command guard behavior without creating a ROS node.
node_class=next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'PickPlaceOldAvoidanceCBFController')
selected=[m for m in node_class.body if isinstance(m, ast.FunctionDef) and
          m.name in ('singularity_metrics','guarded_singularity_command')]
test_node_type=ast.ClassDef(name='TestNode', bases=[], keywords=[], body=selected, decorator_list=[])
test_mod=ast.Module(body=[test_node_type], type_ignores=[])
exec(compile(ast.fix_missing_locations(test_mod), str(CTRL), 'exec'), context)
node=context['TestNode']()
node.kinematics=kin
node.q=qnear.copy()
# Slightly above the boundary, almost straight elbow.
node.q[2]=0.033
node.dt=.02
node.singularity_cbf_enabled=True
node.singularity_command_guard_enabled=True
node.singularity_manipulability_min=.0005
node.singularity_command_lookahead_s=.10
node.singularity_mu,node.singularity_sigma_min,node.singularity_h=node.singularity_metrics(node.q)
node.get_logger=lambda : SimpleNamespace(warning=lambda msg:None)
# Define numerically worst and best direction for a near-boundary posture.
finite_grad=np.zeros(6)
for i in range(6):
    dq=np.zeros(6); dq[i]=1.e-5
    finite_grad[i]=(node.singularity_metrics(node.q+dq)[2]-node.singularity_metrics(node.q-dq)[2])/(2.e-5)
axis=finite_grad/np.linalg.norm(finite_grad)
unsafe_dir=-.2*axis
safe_dir=.2*axis
if node.singularity_h >= 0.0:
    unsafe_out=node.guarded_singularity_command(unsafe_dir)
    assert node.singularity_command_blocked and np.allclose(unsafe_out,0),(
        node.singularity_h,node.singularity_metrics(node.q+.1*unsafe_dir)[2])
safe_out=node.guarded_singularity_command(safe_dir)
assert not node.singularity_command_blocked and np.allclose(safe_out,safe_dir)
print('PASS: 18 spheres preserved; 55 CBF constraints enabled, 54 when off')
print('PASS: Jacobian, mu, h, JAX gradient, alpha gain match')
print(f'mu_normal={mu:.8g}, h_normal={h:.4f}, h_near_elbow={h_near:.4f}')
print('NOTE: offline math test only; no CBFpy QP / ROS2 execution')
