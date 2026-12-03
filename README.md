# UR3 Point Cloud–CBF Workspace

ROS 2 Humble research workspace for **human–robot collision avoidance during UR3 (CB-series, non-e) pick-and-place tasks**. The system uses two Intel RealSense D435 RGB-D cameras, YOLOv8 segmentation, a point-cloud-based human state estimate, and Control Barrier Functions (CBFs) with a quadratic-programming (QP) safety filter. A Robotiq 2F-85 gripper handles the object.

> **Research prototype — not a certified safety system.** Cloning this repository does **not** make a robot installation safe or ready to move. You must recalibrate the cameras, verify the UR3's kinematics and joint-controller configuration, update the robot/gripper network settings and workcell geometry, inspect the planned motion, and provide appropriate independent safeguarding and an emergency stop. Supervise initial tests.

## Contents

- [1. Overview](#1-overview)
- [2. Hardware and software requirements](#2-hardware-and-software-requirements)
- [3. Installation](#3-installation)
- [4. YOLO TensorRT engine preparation](#4-yolo-tensorrt-engine-preparation)
- [5. Hardware configuration](#5-hardware-configuration)
- [6. Build and offline verification](#6-build-and-offline-verification)
- [7. Run the system](#7-run-the-system)
- [8. FPS, latency and data analysis](#8-fps-latency-and-data-analysis)
- [9. Troubleshooting](#9-troubleshooting)
- [10. Deployment validation and limitations](#10-deployment-validation-and-limitations)
- [11. References](#11-references)

**First-time users:** complete Sections 2–6 before running the system. All shell commands below use Bash and assume the repository is cloned to `~/ur3_point_cloud_cbf`. Replace every `YOUR_...` placeholder with your own installation-specific value; never enter an example placeholder literally. Run commands in order, and resolve errors before proceeding.

## 1. Overview

The software is divided into two ROS 2 Python packages:

- **`ur3_human_cbf`**: launches the cameras, detects the person, produces a filtered point cloud, and estimates human–robot distance, a representative human position, and velocity.
- **`ur3_cartesian_pick_place`**: executes a predefined A↔B pick-and-place sequence, generates nominal Cartesian velocity commands with a damped least-squares (DLS) Jacobian inverse, and applies lateral avoidance and a CBF-QP filter to joint velocities.

```text
Dual RealSense D435 cameras
         |
     YOLOv8n-seg + RGB-D point cloud
         |  /person_point_cloud_voxel_050mm
     human_robot_distance.py
         |  /obstacle_position, /obstacle_velocity
         v
     pick_place_original_cbf_controller.py
         |  Cartesian P/DLS + lateral avoidance + CBF-QP
         v
     /forward_velocity_controller/commands
         v
         UR3
```

**Implementation detail:** `human_robot_distance.py` evaluates point-cloud proximity for each active robot sphere. The current controller, however, receives **one filtered representative human point** on `/obstacle_position` (plus its estimated velocity); it does **not** receive a separate closest human point for every sphere. That same representative point is used for the controller's individual sphere constraints.

### Repository layout

```text
ur3_point_cloud_cbf/
├── src/
│   ├── ur3_human_cbf/
│   │   ├── config/                 # Distance settings and camera setup example
│   │   ├── launch/                 # Point cloud and FPS launch files
│   │   ├── models/                 # Local TensorRT engine (not tracked by Git)
│   │   └── ur3_human_cbf/          # Point cloud, distance and deployment helpers
│   └── ur3_cartesian_pick_place/
│       ├── config/                 # Controller parameters and 15+3 sphere model
│       ├── launch/                 # Pick/place and latency launch files
│       └── ur3_cartesian_pick_place/
├── tools/analysis/                 # Latency summaries and trajectory plots
├── tools/checks/                   # Offline configuration/formula checks
├── tests/                          # Offline regression tests
├── docs/                           # Technical notes
└── README.md
```

## 2. Hardware and software requirements

### 2.1 Required hardware and interfaces

| Component | Requirement / purpose |
| --- | --- |
| OS and ROS | **Ubuntu 22.04**, **ROS 2 Humble**; typically the Ubuntu-provided Python 3.10 |
| Build tools | `colcon`, `rosdep`, `ament_python`, Git |
| Robot | **UR3 (non-e)** with the Universal Robots ROS 2 driver, the robot-side External Control URCap/program, and a correctly configured ROS 2 controller |
| Motion interface | An active `forward_velocity_controller` accepting `std_msgs/msg/Float64MultiArray` on `/forward_velocity_controller/commands` |
| Cameras | **Two RealSense D435** devices publishing color images and color-aligned depth; `realsense2_camera` |
| Gripper | **Robotiq 2F-85**, accessible over the socket/IP/port protocol expected by the controller (default port in the YAML: `63352`) |
| Perception accelerator | An **NVIDIA GPU** with a compatible TensorRT runtime and a locally generated **YOLOv8n-seg `.engine`** file |
| Calibration | Camera-to-robot extrinsics, valid ROS TF frames, robot TCP calibration, and accurate table/base/payload geometry |

For the UR driver, follow the [official setup and calibration guide](https://docs.universal-robots.com/Universal_Robots_ROS2_Documentation/doc/ur_robot_driver/ur_robot_driver/doc/installation/robot_setup.html) before sending motion commands. If the `forward_velocity_controller` is not already supplied by your driver configuration, you must configure a velocity forward-command controller for the six UR joints; this repository does **not** install a full robot controller configuration for you.

### 2.2 Verified Jetson environment

The following host configuration was used to deploy this repository on a separate Jetson AGX Orin on December 3, 2026. ROS 2, CUDA, TensorRT and the RealSense ROS wrapper were already installed on that device. The same laboratory robot, cameras and workcell were reused.

| Component | Version / configuration |
| --- | --- |
| Computing device | NVIDIA Jetson AGX Orin Developer Kit |
| CPU architecture | ARM64 (`aarch64`) |
| OS | Ubuntu 22.04.5 LTS (Jammy) |
| ROS distribution | ROS 2 Humble |
| Python | 3.10.12 |
| Jetson Linux (L4T) | R36.4.7 |
| CUDA | 12.6 |
| TensorRT | 10.3.0 (Python); 10.3.0.30 system libraries |
| Robot | UR3 (CB-series, non-e) |
| Cameras | Intel RealSense D435 × 2 |
| Gripper | Robotiq 2F-85 |
| YOLO model | YOLOv8n-seg, 416 × 416, FP16 TensorRT engine, batch 1 |
| CBF computation | CPU-only JAX / JAXlib |

Ubuntu's **Jammy** is the OS release name; **Humble** is the ROS 2 distribution. They are not alternative ROS distributions.

### 2.3 Python dependency versions

These are the principal package versions used or observed during the Jetson deployment. This is not a complete lockfile: transitive dependencies, ROS package revisions and the vendor system libraries are not fully pinned.

| Package | Version | Purpose / source |
| --- | --- | --- |
| NumPy | `1.26.4` | Numerical computation |
| SciPy | `1.11.4` | Scientific computation |
| opencv-python | `4.11.0.86` (import: `4.11.0`) | RGB-D image processing |
| Open3D | `0.20.0` | Point cloud processing |
| torch | `2.8.0` | Jetson CUDA-enabled PyTorch |
| torchvision | `0.23.0` | Vision utilities; matching Jetson build |
| ultralytics | `8.3.200` | YOLOv8 segmentation |
| onnx | `1.17.0` | Engine export dependency |
| jax | `0.4.30` | CBF computation and differentiation |
| jaxlib | `0.4.30` | CPU runtime for JAX |
| **cbfpy** | **`0.1.0`** | CBF safety filter |
| **qpax** | **`0.1.4`** | QP solver |
| PyYAML | `5.4.1` | Configuration; inherited from system Python |
| pandas | `1.3.5` | Offline analysis; inherited from system Python |
| matplotlib | `3.5.1` | Offline visualization; inherited from system Python |
| tensorrt | `10.3.0` | NVIDIA system Python bindings |
| cffi | Not pinned | Install if required by an inherited PyNaCl dependency |

**Important:** `cbfpy==0.0.3` is incompatible with this controller's additional `obstacle_velocity` argument. Use the four pinned CBF-related packages above together. NumPy 1.x is retained to avoid binary compatibility problems with ROS 2 Humble's `cv_bridge`.

### 2.4 ROS dependencies

The workspace uses the normal ROS interfaces and utilities declared in its `package.xml` files, including `rclpy`, `launch`, `launch_ros`, `ament_index_python`, `sensor_msgs`, `sensor_msgs_py`, `geometry_msgs`, `std_msgs`, `visualization_msgs`, `message_filters`, `tf2_ros`, `tf2_geometry_msgs`, `cv_bridge` and the RealSense wrapper.

The Universal Robots driver, ros2_control controller manager and `ros2controlcli` are external runtime requirements. This workspace does not provide a complete robot driver or controller configuration.

## 3. Installation

### 3.1 Check the host environment

For a fresh host, first install a compatible Jetson Linux/JetPack stack (on Jetson) and [ROS 2 Humble](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html). The commands below assume that the ROS apt repository and the NVIDIA CUDA/TensorRT runtime are already configured. Do not replace an existing working Jetson stack merely to follow this guide.

```bash
lsb_release -a
uname -m
ls /opt/ros
python3 --version
cat /etc/nv_tegra_release   # Jetson only
cat /proc/device-tree/model; echo  # Jetson only
nvcc --version
dpkg -l | grep nvinfer
```

On Jetson, `dpkg -l | grep nvidia-jetpack` may return nothing even if the individual NVIDIA components are installed. Check CUDA and TensorRT directly. If the host differs from Section 2.2, select appropriate vendor wheels instead of assuming the Jetson installation commands will work unchanged.

### 3.2 Install basic tools and ROS drivers

```bash
sudo apt update
sudo apt install -y \
  git python3-pip python3-venv python3-colcon-common-extensions \
  python3-rosdep python3-vcstool
```

Check which ROS packages already exist:

```bash
source /opt/ros/humble/setup.bash
for pkg in ur_robot_driver realsense2_camera cv_bridge sensor_msgs_py \
  tf2_ros controller_manager forward_command_controller ros2controlcli
do
  ros2 pkg prefix "$pkg" 2>/dev/null || echo "[MISSING] $pkg"
done
```

Install missing drivers and command-line tools as needed (skip a driver already installed and working):

```bash
sudo apt install -y ros-humble-ur ros-humble-ros2controlcli
# If the RealSense wrapper is not already installed:
sudo apt install -y ros-humble-realsense2-camera
```

Package availability varies with architecture and repository configuration. If binary packages are unavailable, follow the upstream [UR driver](https://github.com/UniversalRobots/Universal_Robots_ROS2_Driver) or [RealSense ROS wrapper](https://github.com/realsenseai/realsense-ros) installation instructions. Do not mix incompatible source-built and apt-installed drivers. Avoid unnecessary `apt upgrade` or `full-upgrade` on a configured Jetson.

### 3.3 Clone the repository and install ROS dependencies

```bash
cd ~
git clone https://github.com/IRaC-Lab/ur3_point_cloud_cbf.git
cd ~/ur3_point_cloud_cbf
source /opt/ros/humble/setup.bash
```

If the repository is private, authenticate with an authorized GitHub account. Do not put access tokens in the README or command history.

```bash
# Only if rosdep has not been initialized before:
# sudo rosdep init
rosdep update
rosdep install --from-paths src --ignore-src --rosdistro humble -r -y
rosdep check --from-paths src --ignore-src --rosdistro humble
```

If rosdep reports an invalid maintainer email, see Section 9 before proceeding.

### 3.4 Create a Python virtual environment

The virtual environment keeps new pip packages separate from other projects while making ROS and NVIDIA system Python packages visible through `--system-site-packages`.

```bash
cd ~/ur3_point_cloud_cbf
source /opt/ros/humble/setup.bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel
which python
python --version
```

The Python path should end with `ur3_point_cloud_cbf/.venv/bin/python`. Do not use `sudo pip install`.

Create a local constraints file to protect the core dependency versions during subsequent installs:

```bash
cat > .venv/constraints.txt <<'EOF'
numpy==1.26.4
scipy==1.11.4
opencv-python==4.11.0.86
open3d==0.20.0
torch==2.8.0
torchvision==0.23.0
ultralytics==8.3.200
onnx==1.17.0
jax==0.4.30
jaxlib==0.4.30
cbfpy==0.1.0
qpax==0.1.4
EOF
export PIP_CONSTRAINT="$PWD/.venv/constraints.txt"
```

This constraint file is created locally, not supplied as a tracked repository file. It restricts versions but does not install packages. If you reopen the terminal to install more packages, activate the environment and export `PIP_CONSTRAINT` again.

### 3.5 Install NumPy, SciPy and Jetson PyTorch

```bash
python -m pip install numpy==1.26.4 scipy==1.11.4
```

For the ARM64 Jetson / CUDA 12.6 environment in Section 2.2, use the Jetson-specific wheel index used during deployment:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url=https://pypi.jetson-ai-lab.io/jp6/cu126
```

Do not use this wheel index for an x86_64 PC. If the index or matching wheels are unavailable, consult the Jetson PyTorch installation resources in Section 11. Do not silently substitute a CPU-only PyTorch build.

Check CUDA and the inherited ROS/TensorRT modules:

```bash
python - <<'PYTHON'
import torch
import torchvision
import tensorrt
import numpy
import cv2
import cv_bridge
print('PyTorch:', torch.__version__)
print('TorchVision:', torchvision.__version__)
print('CUDA:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
print('TensorRT:', tensorrt.__version__)
print('NumPy:', numpy.__version__)
print('OpenCV:', cv2.__version__)
assert torch.cuda.is_available(), 'CUDA is not available'
print('GPU:', torch.cuda.get_device_name(0))
print(torch.ones(3, device='cuda'))
PYTHON
```

Expected on the tested device: CUDA available is `True`, GPU is `Orin`, and the tensor resides on `cuda:0`. Resolve any error before installing additional packages.

### 3.6 Install perception and CBF libraries

```bash
python -m pip install --only-binary=open3d open3d==0.20.0
python -m pip install ultralytics==8.3.200 opencv-python==4.11.0.86
python -m pip install jax==0.4.30 jaxlib==0.4.30
python -m pip install cbfpy==0.1.0 qpax==0.1.4
python -m pip install onnx==1.17.0
```

JAX is used on the CPU; a CUDA-enabled JAX build is not required because YOLO uses the GPU independently. ONNX is needed to export a new engine, not to run an already generated TensorRT engine.

Check the ROS image bridge after installing pip OpenCV:

```bash
python - <<'PYTHON'
import cv2
import numpy as np
from cv_bridge import CvBridge
bridge = CvBridge()
img = np.zeros((10, 10, 3), dtype=np.uint8)
msg = bridge.cv2_to_imgmsg(img, encoding='bgr8')
result = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
assert np.array_equal(img, result)
print('CvBridge test: OK; OpenCV:', cv2.__version__)
PYTHON
```

Check JAX CPU execution and CBF-related package versions:

```bash
JAX_PLATFORMS=cpu python - <<'PYTHON'
import jax
import jax.numpy as jnp
from cbfpy import CBF, CBFConfig
from importlib.metadata import version
for name in ('jax', 'jaxlib', 'cbfpy', 'qpax'):
    print(name, version(name))
print('Backend:', jax.default_backend())
print('JIT test:', jax.jit(lambda x: x ** 2)(jnp.array([1., 2., 3.])))
PYTHON
```

Expected: CPU backend and `[1. 4. 9.]`. This is not a test of the complete robot CBF-QP controller.

### 3.7 Verify dependencies

```bash
python - <<'PYTHON'
import importlib
modules = ['rclpy', 'numpy', 'scipy', 'cv2', 'cv_bridge', 'yaml',
           'open3d', 'torch', 'torchvision', 'tensorrt', 'ultralytics',
           'onnx', 'jax', 'jaxlib', 'cbfpy', 'qpax', 'pandas', 'matplotlib']
failed = []
for name in modules:
    try:
        m = importlib.import_module(name)
        print(f'[OK] {name:15s} {getattr(m, "__version__", "-")}')
    except Exception as e:
        failed.append(name)
        print(f'[FAIL] {name:15s} {e}')
if failed:
    raise SystemExit('Resolve missing or incompatible packages before continuing.')
PYTHON
python -m pip check
ros2 pkg prefix ur_robot_driver
ros2 pkg prefix realsense2_camera
```

PyYAML, pandas and matplotlib were inherited from system Python on the tested Jetson. If they are missing, install the corresponding Ubuntu packages (`python3-yaml`, `python3-pandas`, `python3-matplotlib`) or compatible versions in the virtual environment. If `pip check` reports `pynacl ... requires cffi`, install `cffi` in the virtual environment and repeat the check.

```bash
# Only when required by the dependency check:
python -m pip install cffi
python -m pip check
```

Resolve remaining import errors and dependency conflicts before proceeding. An import check alone does not prove that a complete CBF-QP solve or live ROS integration will work.

### 3.8 Alternative installation on an x86_64 PC

The workspace can also be used with a compatible NVIDIA-equipped Ubuntu 22.04 / ROS 2 Humble PC. The Jetson wheel installation in Section 3.5 is ARM64-specific. On a PC:

1. Install ROS 2 and the drivers as in Sections 3.1–3.4.
2. Install PyTorch and torchvision using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) for the PC's CUDA and driver configuration. Adjust the torch/torchvision constraints if necessary; keep the CBF-related pins unless you have independently verified another compatible combination.
3. Install the remaining compatible libraries, verify CUDA, TensorRT bindings, NumPy/`cv_bridge` compatibility and the CBF imports as above.
4. Generate a TensorRT engine on the PC rather than reusing a Jetson engine.

The full x86_64 installation recipe is not independently version-locked or revalidated by this Jetson deployment. Follow the appropriate NVIDIA and platform documentation.

## 4. YOLO TensorRT engine preparation

The `.engine` file is deliberately excluded from Git because TensorRT engines are generally specific to the GPU and runtime. Generate a fresh engine on the target machine, or use a known compatible engine.

### 4.1 Export a new FP16 engine

Activate the virtual environment and ensure Section 3 has passed. The first execution downloads the pretrained YOLOv8n-seg weights if they are not already present; an internet connection is required for that download.

```bash
cd ~/ur3_point_cloud_cbf
source .venv/bin/activate
export PIP_CONSTRAINT="$PWD/.venv/constraints.txt"
python -m pip install onnx==1.17.0
python - <<'PYTHON'
from ultralytics import YOLO
model = YOLO('yolov8n-seg.pt')
model.export(
    format='engine',
    imgsz=416,
    half=True,
    device=0,
    batch=1,
    dynamic=False,
    simplify=False
)
PYTHON
```

| Option | Meaning |
| --- | --- |
| `format='engine'` | Export a TensorRT engine |
| `imgsz=416` | 416 × 416 input resolution; matches the launch default |
| `half=True` | Enable FP16 engine optimization |
| `device=0` | Use the first NVIDIA GPU |
| `batch=1` | Single-image batch |
| `dynamic=False` | Fixed input shape |
| `simplify=False` | Skip ONNX graph simplification and its extra runtime dependencies |

On the tested Jetson, Ultralytics' default simplification attempted to install `onnxruntime-gpu`, which was unavailable from the configured default pip index for ARM64. Installing ONNX separately and disabling simplification resolved the export failure. This can change engine optimization and inference performance relative to a differently exported engine.

Engine creation can produce no terminal output for several minutes during TensorRT tactic profiling. In the deployment test, it took approximately seven minutes. Check activity from a separate terminal with `tegrastats --interval 1000` (Jetson only); a quiet log is not itself a failure. Check the final export status and files:

```bash
ls -lh yolov8n-seg.pt yolov8n-seg.onnx yolov8n-seg.engine
```

The tested engine was approximately 9 MiB; actual sizes can vary. A file's existence does not prove that it can be loaded.

### 4.2 Verify TensorRT inference without cameras

```bash
python - <<'PYTHON'
import numpy as np
from ultralytics import YOLO
model = YOLO('yolov8n-seg.engine', task='segment')
img = np.zeros((416, 416, 3), dtype=np.uint8)
results = model.predict(source=img, imgsz=416, device=0, verbose=True)
print('TensorRT inference OK')
print(results[0].speed)
PYTHON
```

`no detections` is expected for a black dummy image. Successful engine loading and inference are the goal; this is not a person-detection accuracy or steady-state FPS benchmark.

### 4.3 Configure the engine path

Recommended: keep the generated engine in the workspace root and set its absolute path in each relevant terminal:

```bash
cd ~/ur3_point_cloud_cbf
export YOLO_ENGINE="$PWD/yolov8n-seg.engine"
test -s "$YOLO_ENGINE" && echo 'Engine file found'
```

Alternatively, set `YOLO_ENGINE` to `YOUR_ENGINE_PATH` (replace with the actual absolute path), pass `yolo_engine:=YOUR_ENGINE_PATH` to the launch file, or copy a compatible engine into `src/ur3_human_cbf/models/yolov8n-seg.engine` before building. An explicit `yolo_engine` launch argument takes precedence over the environment variable. If you place a model in the package after building, rebuild `ur3_human_cbf` if needed to install it into the package share directory. Match `yolo_imgsz` to the engine resolution.

## 5. Hardware configuration

> **Do not run a physical motion test using unverified example parameters.** All installation-specific network, calibration and geometry values must be checked by the operator.

### 5.1 Robot and host network

| Placeholder | Replace with |
| --- | --- |
| `YOUR_UR3_IP` | Actual robot controller IPv4 address |
| `YOUR_HOST_IP` | PC/Jetson Ethernet interface IPv4 address on the robot network |
| `YOUR_GRIPPER_IP` | Actual gripper socket endpoint IPv4 address |
| `YOUR_CAMERA1_SERIAL` | Serial number of the first D435 |
| `YOUR_CAMERA2_SERIAL` | Serial number of the second D435 |
| `YOUR_ENGINE_PATH` | Absolute path to a compatible TensorRT engine |

Connect the robot and host to the appropriate Ethernet network. Set the host interface to a unique, valid address in the robot subnet with the correct subnet mask. Do not assign the robot's IP to the host, and avoid duplicate IPs if replacing a computer. Configure the robot-side External Control URCap/program to use `YOUR_HOST_IP`. Follow the official UR setup and calibration guide linked in Section 2.1.

```bash
ip -br addr
ip route
# Replace YOUR_UR3_IP with the actual numeric IP address before running:
ping -c 4 YOUR_UR3_IP
```

Do **not** prefix a literal IP address with `$`. Bash interprets `$` as variable expansion; for example, a leading `$1` in an address can be stripped or replaced. If using a shell variable, define it first and reference it as `"$ROBOT_IP"`.

### 5.2 Identify and configure both cameras

Connect both RealSense D435 cameras to suitable USB 3 ports. List their serial numbers:

```bash
rs-enumerate-devices -s
```

If the utility is unavailable, use `lsusb` to check device enumeration and consult the installed RealSense SDK or device tools to obtain the actual serial numbers. USB enumeration alone does not establish the serial-number mapping or depth streaming.

```bash
cd ~/ur3_point_cloud_cbf
cp -n src/ur3_human_cbf/config/camera_setup.example.yaml \
  src/ur3_human_cbf/config/camera_setup.local.yaml
nano src/ur3_human_cbf/config/camera_setup.local.yaml
```

In the respective existing camera sections, replace the `serial_no` values with your own camera serial numbers. The placeholder examples below represent separate entries, not a complete YAML file:

```yaml
# Camera 1 entry
serial_no: "YOUR_CAMERA1_SERIAL"
```

```yaml
# Camera 2 entry
serial_no: "YOUR_CAMERA2_SERIAL"
```

Preserve the YAML structure and quoting conventions used by the repository and RealSense launcher. Map each physical camera to its corresponding calibrated pose, rather than relying on the enumeration order.

### 5.3 Camera calibration and TF

The repository's existing `camera_setup.example.yaml` is a laboratory reference, not a universal calibration. In the local copy, update both cameras' `translation_xyz`, `rotation_xyzw` (quaternion in x, y, z, w order), relevant frame names and serial numbers. Use measured numeric extrinsics in meters and valid normalized quaternions, not string placeholders. Check the relationship between the UR `base` / `base_link` frames and the camera optical frames against the actual TF tree.

```bash
export UR3_CAMERA_CONFIG="$PWD/src/ur3_human_cbf/config/camera_setup.local.yaml"
cat "$UR3_CAMERA_CONFIG"
```

The same environment variable is used by the standard point-cloud launch, its FPS variant and the integrated 18-sphere latency launch. `camera1_serial:=YOUR_CAMERA1_SERIAL` and `camera2_serial:=YOUR_CAMERA2_SERIAL` can override serial numbers; extrinsic transforms must still be updated in the YAML. If only the host computer changes and the physical camera mounts and workcell are unchanged, the existing measured calibration may be reused after verification.

### 5.4 Gripper, robot calibration and workcell geometry

Keep the tracked research parameters unchanged for reference and use a local copy for your installation:

```bash
mkdir -p local_config
cp -n src/ur3_cartesian_pick_place/config/pick_place_human_cbf_params.yaml \
  local_config/pick_place_human_cbf_params.yaml
nano local_config/pick_place_human_cbf_params.yaml
```

Replace `gripper_ip` with your own endpoint (the example below is a single field, not a full YAML file):

```yaml
gripper_ip: "YOUR_GRIPPER_IP"
```

Review the following settings using the actual robot, payload and workcell measurements.

| Setting | Required check |
| --- | --- |
| `gripper_ip`, `gripper_port` | Socket endpoint; the existing reference uses port `63352` |
| A/B pick and place targets | Reachable, verified positions, with a clear planned motion path |
| TCP offset and orientation | Actual tool and robot calibration |
| Joint velocity / acceleration limits | Appropriate verified limits for the installation |
| Work-table and base geometry | Measured positions, dimensions, heights and margins |
| Human observation timeout / CBF settings | Correct behavior for the sensing and control configuration |
| Collision spheres | Coverage of the arm, gripper and actual payload |

The tracked `src/ur3_cartesian_pick_place/config/ur3_collision_spheres.yaml` describes 15 normal robot/gripper spheres and 3 conditional payload spheres. The reference object is approximately **145 × 80 × 60 mm**; this is not an automatically fitted object model. If adapting the sphere geometry, create a local copy and use the same `sphere_config:=...` for the human-distance node and the CBF controller. Verify its physical placement, especially the tool axis and grasped object.

### 5.5 Keep local files out of Git

The existing README describes local camera configuration and `local_config/` as untracked. Verify your checkout's ignore rules, including generated model weights and the virtual environment, before committing anything:

```bash
git status --short
git check-ignore .venv/ yolov8n-seg.pt yolov8n-seg.onnx yolov8n-seg.engine \
  src/ur3_human_cbf/config/camera_setup.local.yaml local_config/ || true
```

If a local file is not ignored, add an appropriate local exclusion (for example in `.git/info/exclude`) before using `git add`. Do not commit local addresses, camera serial numbers, measured extrinsics, credentials, generated models, logs or the virtual environment. The placeholder values in this documentation do not automatically remove existing laboratory values from tracked YAML files or Git history.

## 6. Build and offline verification

### 6.1 Build using the virtual environment's Python

```bash
cd ~/ur3_point_cloud_cbf
source /opt/ros/humble/setup.bash
source .venv/bin/activate
touch .venv/COLCON_IGNORE
python "$(command -v colcon)" build --symlink-install \
  --packages-select ur3_human_cbf ur3_cartesian_pick_place
source install/setup.bash
```

The `COLCON_IGNORE` file excludes the virtual environment from package discovery. Invoking colcon with the active environment's Python ensures that generated Python entry points use that interpreter on the tested setup. Expect two packages to finish without build errors.

### 6.2 Verify installed ROS executables and interpreter paths

```bash
ros2 pkg executables ur3_human_cbf
ros2 pkg executables ur3_cartesian_pick_place
```

Expected executables in the tested repository:

```text
ur3_human_cbf align_depth_to_color
ur3_human_cbf human_robot_distance
ur3_human_cbf point_cloud
ur3_human_cbf point_cloud_fps
ur3_cartesian_pick_place final18_bringup_gate
ur3_cartesian_pick_place final18_latency_recorder
ur3_cartesian_pick_place pick_place_original_cbf_controller
ur3_cartesian_pick_place robot_response_latency
```

```bash
find -L install -type f \
  \( -path '*/lib/ur3_human_cbf/*' \
  -o -path '*/lib/ur3_cartesian_pick_place/*' \) \
  -exec head -n 1 {} \;
```

Each generated Python entry point should start with a shebang ending in `ur3_point_cloud_cbf/.venv/bin/python` (or the equivalent Python path inside your virtual environment). If it instead uses `/usr/bin/python3`, simply activating the virtual environment later does not override that shebang. In a fresh terminal, source ROS, activate the intended environment and rebuild. If stale build/install artifacts persist, remove or rename only this workspace's generated `build/`, `install/` and `log/` directories after checking the current path, then repeat Section 6.1.

### 6.3 Offline checks (no robot commands)

Run these from the workspace root:

```bash
python tools/checks/check_payload_config.py
python tools/checks/check_singularity_offline.py
python tests/test_payload_csv_logging_offline.py
python tests/test_singularity_offline.py
python tests/test_portability_config_offline.py
```

The reference configuration produced the following results on the separate Jetson:

- 15 normal + 3 conditional payload spheres; 18 spheres in the carrying configuration.
- 55 CBF constraints with the singularity constraint enabled; 54 when disabled.
- Matching Jacobian, manipulability measure, safety function, JAX gradient and alpha gain in the offline checks.
- Passing payload/table logging, position-error and CSV header checks.
- Passing engine path precedence, camera TF and local configuration override checks.

These tests verify selected formulas and configuration behavior for the reference setup. They do **not** validate actual collision-sphere placement, physical robot safety, the complete CBFpy QP execution or closed-loop motion.

### 6.4 Record the installed environment

```bash
python -m pip freeze --local > .venv/requirements-installed.txt
python -m pip check
git rev-parse HEAD
```

Record the NVIDIA/ROS driver versions separately if exact experimental reproducibility is required. The local pip snapshot does not include all inherited system packages or the vendor wheel source and is not a portable one-command lockfile.

## 7. Run the system

> **Movement warning:** The real driver, velocity controller, pick-and-place launch and integrated latency launch can enable or command physical robot motion. Complete calibration and workcell checks, ensure independent safeguarding and a functioning emergency stop, clear the work area, and supervise initial tests. Never start two velocity-command publishers for the same controller.

### 7.1 Common environment setup for every new terminal

Run this block at the start of each terminal used below:

```bash
cd ~/ur3_point_cloud_cbf
source /opt/ros/humble/setup.bash
source .venv/bin/activate
source install/setup.bash
export YOLO_ENGINE="$PWD/yolov8n-seg.engine"
export UR3_CAMERA_CONFIG="$PWD/src/ur3_human_cbf/config/camera_setup.local.yaml"
```

If you stored the model or calibration elsewhere, substitute the corresponding absolute paths. Check `which python`, `echo "$ROS_DISTRO"` and `echo "$YOLO_ENGINE"` if unsure. Sourcing these files does not itself start robot motion. Do not rebuild or reinstall packages merely because you opened a new terminal.

### 7.2 Terminal 1 — Universal Robots driver

After the common setup, check the network and ensure the robot-side External Control program and extracted robot calibration are configured according to the official driver documentation. Replace `YOUR_UR3_IP` with the actual robot address:

```bash
ping -c 4 YOUR_UR3_IP
ros2 launch ur_robot_driver ur_control.launch.py \
  ur_type:=ur3 robot_ip:=YOUR_UR3_IP
```

Use the robot-specific calibration file/driver options documented upstream when required. The command assumes the driver's remaining options are appropriate for your workcell. Keep this terminal running. Check driver logs and confirm that RViz's robot model matches the physical robot configuration. The driver may display RViz automatically, depending on its launch configuration.

### 7.3 Terminal 2 — Cameras, YOLO and point cloud

After the common setup, start the perception pipeline (the optional image window is useful for the first test):

```bash
ros2 launch ur3_human_cbf point_cloud.launch.py view_img:=true
```

For headless use, omit `view_img:=true`. Confirm that both cameras produce color and aligned-depth data, and that the person mask follows the detected human. In a separate diagnostic terminal with the common setup, inspect the ROS graph and point-cloud output while the robot is stationary:

```bash
ros2 node list
ros2 topic list
ros2 topic list | grep -Ei 'cloud|distance|human|obstacle|mask'
ros2 topic hz /person_point_cloud_voxel_050mm
# Stop the rate measurement with Ctrl+C before running the next command.
ros2 topic echo /person_point_cloud_voxel_050mm --once --field width
```

For a detected person within the configured crop region, expect a nonempty point cloud (for an unorganized cloud, `width` is the point count). A registered topic alone does not establish that messages are being published. The deployment observed roughly 13.5–16.4 Hz in a short topic-rate check; this is not the formal internal processing-FPS benchmark in Section 8.1.

Inspect each camera if needed:

```bash
ros2 topic hz /camera/camera1/color/image_raw
# Ctrl+C, then:
ros2 topic hz /camera/camera2/color/image_raw
```

Verify the actual camera TFs and alignment in RViz before using perception output to control motion.

### 7.4 Terminal 3 — Check robot state and activate velocity control

After the common setup, verify that the UR driver is publishing valid joint positions and that no unintended command publishers are running:

```bash
ros2 control list_controllers
ros2 topic echo /joint_states --once
ros2 topic info /forward_velocity_controller/commands
```

The `joint_state_broadcaster` should be active. Confirm the six joint names and measured positions and check that RViz matches the robot. If the joint states are missing, do not continue to motion.

Run the robot-side External Control program in accordance with the UR driver documentation. With independent safeguards in place and the workcell cleared, choose **only the case matching the actual controller state**. Do not blindly deactivate a controller that is already inactive when using `--strict`.

**Case A — `scaled_joint_trajectory_controller` is active:**

```bash
ros2 control switch_controllers \
  --deactivate scaled_joint_trajectory_controller \
  --activate forward_velocity_controller --strict
```

**Case B — `joint_trajectory_controller` is active instead:**

```bash
ros2 control switch_controllers \
  --deactivate joint_trajectory_controller \
  --activate forward_velocity_controller --strict
```

**Case C — no conflicting motion controller is active, and `forward_velocity_controller` is loaded and inactive:**

```bash
ros2 control switch_controllers --activate forward_velocity_controller --strict
```

If the velocity controller is already active, no switch is necessary. If another conflicting controller is active, follow the UR driver's controller-switching procedure for that controller. If the velocity controller is missing or unconfigured, configure/load it through the UR driver's controller configuration; this workspace does not create it automatically.

```bash
ros2 control list_controllers
ros2 topic info /forward_velocity_controller/commands
```

Verify `forward_velocity_controller` and `joint_state_broadcaster` are active, conflicting trajectory controllers are inactive, the topic type is `std_msgs/msg/Float64MultiArray`, and joint order matches the configured robot. An active controller alone is not proof that motion is safe.

### 7.5 Terminal 4 — Human distance and CBF pick-and-place

**This launch can start robot motion.** Before executing it, verify the local controller YAML, target positions, TCP, camera calibration, gripper, collision geometry, external safeguards and emergency stop. Keep personnel out of the motion area during initial tests. Confirm that the perception and joint-state streams are valid and that the intended velocity controller is active. If any condition is not met, do not proceed.

After the common setup, launch using the verified local configuration:

```bash
ros2 launch ur3_cartesian_pick_place pick_place_human_cbf.launch.py \
  controller_config:="$PWD/local_config/pick_place_human_cbf_params.yaml"
```

The launch starts the human-distance estimator and the CBF pick-and-place controller. The controller can receive the workspace's example parameters if `controller_config` is omitted, but new installations should use a checked local file rather than relying on defaults. `distance_config:=...` and `sphere_config:=...` can override the corresponding YAMLs with absolute paths. If using a local sphere file, ensure both nodes use it.

Monitor distance output, controller initialization, CBF-QP diagnostics and the robot state. Start with an independently safeguarded, supervised low-speed nominal test without a person in the motion area; validate the safety behavior separately under an approved test procedure. Stop the experiment if the perception or joint-state stream is invalid, a QP error occurs, or the motion differs from the verified path. Do not treat successful launch or the CBF software as a safety certification.

### 7.6 Terminal summary

| Terminal | Process / operation | Keep running? |
| --- | --- | --- |
| 1 | UR driver / robot state | Yes |
| 2 | Cameras, segmentation and point cloud | Yes |
| 3 | State checks and velocity controller switching | Commands finish; reusable for monitoring |
| 4 | Human distance and CBF pick-and-place | Yes, during the supervised test |

Do not run the standard controller launch simultaneously with `final18_latency.launch.py`. Stop the command-producing nodes and bring the robot to a verified safe stationary condition according to the workcell procedure before shutting down the driver or changing configurations. `Ctrl+C` is a software shutdown command, not an emergency stop.

## 8. FPS, latency and data analysis

### 8.1 FPS benchmark

Use the common environment setup (Section 7.1). Stop the standard perception launch before using the same cameras for this benchmark. Keep the robot stationary.

```bash
ros2 launch ur3_human_cbf point_cloud_fps.launch.py fps_camera:=1
# or fps_camera:=2
```

### 8.2 Integrated 18-sphere latency experiment

The UR driver and verified velocity controller run separately. Stop the normal perception and CBF launches first. Complete all physical-motion prerequisites in Section 7.

```bash
ros2 launch ur3_cartesian_pick_place final18_latency.launch.py \
  controller_config:="$(pwd)/local_config/pick_place_human_cbf_params.yaml"
# Optional gate: require_human_detection:=true
```

This launch includes camera/TF/YOLO, distance estimation, a readiness gate, the **same pick/place controller**, and a passive latency recorder. **After readiness succeeds, robot motion may start automatically.** Do not also start the normal point-cloud and controller launch files.

### 8.3 Passive latency recorder and log files

To add only the passive recorder to an already running setup:

```bash
ros2 launch ur3_cartesian_pick_place final18_latency_recorder.launch.py
```

Log directory (default): `~/ur3_cbf_logs/`.

| Log file | Contents |
| --- | --- |
| `pick_place_cbf_*.csv` | Controller states, TCP trajectory, distances, CBF/QP, payload and singularity diagnostics |
| `final18_controller_cycles_*.csv` | Per-cycle controller computation and active-sphere metrics |
| `final18_latency_matched_*.csv` | Matched camera-to-command pipeline stages |
| `robot_response_latency_*.csv` | Separate command-to-observed-joint-response benchmark |

### 8.4 Offline data analysis

From the workspace root with the virtual environment active, select the intended run files. The examples below use filename patterns; replace them with specific files if several experiments are present.

For the final **18-active-sphere** measurements, filter to the object's carrying state:

```bash
python3 tools/analysis/analyze_final18_latency.py \
  ~/ur3_cbf_logs/final18_latency_matched_*.csv --carrying-only
python3 tools/analysis/analyze_final18_latency.py \
  ~/ur3_cbf_logs/final18_controller_cycles_*.csv --carrying-only
python3 tools/analysis/plot_final_trajectory.py \
  ~/ur3_cbf_logs/pick_place_cbf_YYYYMMDD_HHMMSS.csv
```

`cbfpy_filter_ms` is the **full CBFpy filter call**, not a measured QP-solver-only duration. `camera_to_command_ms` does **not** include physical robot response time. See [Latency measurement](docs/LATENCY.md).

## 9. Troubleshooting

The following problems were encountered during deployment or are common checks retained from the original README. Diagnose the indicated cause before reinstalling packages or modifying the controller.

| Symptom / error | Likely cause and resolution |
| --- | --- |
| APT `404 Not Found` / `Unable to fetch some archives` | Stale package index or repository mismatch. Refresh apt and retry the requested installation; see 9.1. |
| rosdep `Invalid email` | Leading whitespace in a `package.xml` maintainer email. See 9.2. |
| `No module named torch` / CUDA unavailable | Missing or incompatible PyTorch build. Verify the active Python environment and Jetson CUDA wheel in Section 3.5. |
| `No matching distribution found for onnxruntime-gpu` | Ultralytics' automatic dependency installation failed on the configured ARM64 index. Install ONNX separately and export with `simplify=False` (Section 4.1). |
| `No module named onnx` | The combined automatic install did not complete. Install `onnx==1.17.0` before exporting. |
| TensorRT log stops at `Local timing cache in use` | This can be normal tactic profiling. Check `tegrastats`, process activity and final export status; do not assume a quiet log is a crash. |
| `YOLO TensorRT engine not found` | Create a compatible local engine; check `YOLO_ENGINE`, `yolo_engine:=...` and the installed package `models/` directory. |
| `pynacl ... requires cffi` | Missing inherited Python dependency. Install `cffi` in the virtual environment and rerun `python -m pip check`. |
| `ModuleNotFoundError` during ROS launch, despite successful import | ROS executable may use a different Python interpreter. Check the entry-point shebangs in Section 6.2 and rebuild if needed. |
| NumPy/`cv_bridge` ABI errors | Keep NumPy at the compatible 1.x version; verify the bridge conversion in Section 3.6. |
| `invalid choice: 'control'` | Install `ros-humble-ros2controlcli` and source ROS again. |
| `spawner ... process has died` / service timeout | Inspect earlier UR driver errors, connectivity and hardware initialization. In the observed case the IP was malformed by shell expansion; see 9.3. |
| RViz robot state missing | Check `/joint_states`, `robot_state_publisher`, TF and the RobotModel description topic. |
| `Error switching controllers` | Check actual active/inactive states, External Control status and claimed interfaces; choose the correct case in Section 7.4. |
| `UR3SphereCBFConfig.f() missing 1 required positional argument: 'obstacle_velocity'` | Incompatible CBFpy API. Restore the tested CBFpy/QPax/JAX versions; see 9.4. |
| Camera does not publish | Check both D435 serial numbers, USB bandwidth/power, RealSense wrapper, aligned-depth topics and launch settings. |
| TF or distance output missing | Check `UR3_CAMERA_CONFIG`, optical frames, UR `base` / `base_link`, `/joint_states` and `/person_point_cloud_voxel_050mm`. |
| ROS node list incomplete despite active topics | Check consistent ROS domain and middleware settings, then refresh the ROS CLI daemon if needed; see 9.5. |
| No matched latency rows | Detect a person under the approved test procedure, check `/final18_latency/*_stage` and ensure comparable camera/host timestamps. |
| TCP path stalls | Check reachability, singularity guard, CBF slack/guards, work-table geometry and QP diagnostics. Do not disable constraints merely to force motion. |

### 9.1 APT index refresh

```bash
sudo apt clean
sudo apt update
```

If the same stale-index error persists, check that apt update has no repository errors. On the tested host, rebuilding the package lists resolved the 404:

```bash
sudo rm -rf /var/lib/apt/lists/*
sudo apt update
```

Retry the original `apt install` command. Do not upgrade the entire NVIDIA/ROS stack as a first response.

### 9.2 Invalid email in package.xml

If rosdep fails because a maintainer email begins with a space, inspect the manifests:

```bash
cd ~/ur3_point_cloud_cbf
grep -n 'email=' src/*/package.xml
```

Edit the affected `package.xml` to remove only the leading whitespace within the email attribute, retaining the correct maintainer identity. For the affected file in the tested checkout:

```bash
sed -i 's/email=" */email="/g' src/ur3_human_cbf/package.xml
rosdep install --from-paths src --ignore-src --rosdistro humble -r -y
```

If already corrected in a newer checkout, no edit is needed. This README update does not itself patch the manifest.

### 9.3 UR driver connection and controller diagnostics

Stop the motion-producing launch before debugging. Check the actual connection and the first error in the UR driver logs, not just the final spawner exit message.

```bash
ip -br addr
ip route
ping -c 4 YOUR_UR3_IP  # Replace the placeholder first; no leading dollar sign.
ros2 node list
ros2 service list | grep controller_manager
timeout 10s ros2 control list_controllers
timeout 10s ros2 topic echo /joint_states --once
```

A controller manager can appear in the ROS graph while hardware initialization is blocked. In the observed deployment, a malformed IP caused connection failure on ports 30001 and 30004 and subsequent spawner timeouts. Restarting the driver with the correct literal IP resolved the connection. If the IP is correct but connectivity fails, verify subnet, duplicate addresses, robot power/status, network routing and driver configuration. Also check the External Control host IP on the teach pendant. If joint data are valid but RViz still fails, inspect its Fixed Frame (e.g. the appropriate `base_link`), RobotModel status and `/robot_description` topic.

### 9.4 CBFpy API mismatch

The controller uses an extra `obstacle_velocity` argument. The older CBFpy 0.0.3 initializer did not supply this argument, causing the controller to exit even though offline math tests had passed. Do not remove the argument or change the CBF formulas as a workaround.

Stop the controller, then activate the virtual environment and restore the compatible package set:

```bash
cd ~/ur3_point_cloud_cbf
source .venv/bin/activate
export PIP_CONSTRAINT="$PWD/.venv/constraints.txt"
python -m pip install cbfpy==0.1.0 qpax==0.1.4 \
  jax==0.4.30 jaxlib==0.4.30
python -m pip list | grep -Ei '^(cbfpy|qpax|jax|jaxlib)'
python -m pip check
```

If you have an older locally created constraints file, first remove conflicting CBFpy/QPax pins and update it to the values in Section 3.4. A rebuild is normally unnecessary for this Python dependency-only change when the entry points already use `.venv`. Recheck all motion prerequisites before restarting the controller.

### 9.5 Refresh ROS CLI discovery

If the graph listing is incomplete, verify that all terminals have the same intended `ROS_DOMAIN_ID` and middleware configuration. Then refresh the CLI daemon:

```bash
ros2 daemon stop
ros2 daemon start
ros2 node list
```

This refreshes CLI discovery; it does not restart the robot driver or fix an underlying hardware communication issue.

## 10. Deployment validation and limitations

### 10.1 Separate-Jetson deployment validation

The repository was cloned and configured on a separate Jetson AGX Orin in the existing laboratory workcell. The following checks were completed during that deployment:

| Check | Observed result |
| --- | --- |
| Clone and dependency installation | Successful after resolving setup issues |
| Virtual environment and Python imports | Successful |
| CUDA-enabled PyTorch | GPU tensor operation successful |
| ROS workspace build | Both packages registered; eight entry points used the virtual environment |
| Offline checks | Five scripts completed with passing checks |
| TensorRT export | FP16 engine generated on the target device |
| Dummy-image inference | Successful; approximately 5.13 ms inference for the single test image |
| Dual-camera perception | Camera display and person-mask/point-cloud topics observed |
| Point-cloud output | Nonempty frame (632 points); short topic-rate check approximately 13.5–16.4 Hz |
| UR3 driver connection | Successful after correcting the IP argument |
| CBF controller | Operation reported successful after correcting CBFpy/QPax versions |

The inference time excludes preprocessing and postprocessing and is not an end-to-end response-time or steady-state performance result. This was a deployment and functional check with the existing robot and calibrated workcell, not an independent repeat of the original collision-avoidance experiments. No new quantitative repeated-motion, emergency-stop, hardware-latency or safety-certification results are claimed here. The consolidated instructions have not been rerun from a factory-clean image as one continuous installation procedure.

### 10.2 Technical notes and limitations

- [Latency and CSV measurement](docs/LATENCY.md)
- [Carried-object spheres and work-table CBF](docs/PAYLOAD_CBF.md)
- [Singularity CBF and command guard](docs/SINGULARITY_CBF.md)
- [TensorRT model directory instructions](src/ur3_human_cbf/models/README.md)

This is a **fixed, calibrated pick-and-place research implementation** for a specified UR3 workcell and object. It is not plug-and-play with arbitrary robot geometries, objects, people or camera layouts. GPU inference, ROS communication and sensing delays can affect responsiveness. Soft CBF constraints, collision spheres and command guards do not replace independent safety systems or constitute a collision-free guarantee.

For exact parameters, refer to the active YAML files and Python code, not earlier experiment reports. The listed core versions capture the principal dependencies used during the separate-Jetson deployment; a complete version-locked system image or dependency lockfile is not supplied. Local hardware configuration is still required. This documentation change does not modify the control algorithms or the tracked example YAML files.

## 11. References

- [ROS 2 Humble installation](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html)
- [Universal Robots ROS 2 driver](https://github.com/UniversalRobots/Universal_Robots_ROS2_Driver)
- [UR robot setup and calibration guide](https://docs.universal-robots.com/Universal_Robots_ROS2_Documentation/doc/ur_robot_driver/ur_robot_driver/doc/installation/robot_setup.html)
- [RealSense ROS wrapper](https://github.com/realsenseai/realsense-ros)
- [NVIDIA PyTorch for Jetson installation](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html)
- [Jetson AI Lab wheel index used in this deployment](https://pypi.jetson-ai-lab.io/jp6/cu126)
- [PyTorch installation](https://pytorch.org/get-started/locally/)
- [NVIDIA TensorRT documentation](https://docs.nvidia.com/deeplearning/tensorrt/latest/)
- [Ultralytics YOLO export documentation](https://docs.ultralytics.com/modes/export/)
- [JAX installation and platform compatibility](https://docs.jax.dev/en/latest/installation.html)
- [CBFpy package](https://pypi.org/project/cbfpy/)
- [QPax package](https://pypi.org/project/qpax/)
