# UR3 Point Cloud–CBF Workspace

ROS 2 Humble research workspace for **human–robot collision avoidance during UR3 (CB-series, non-e) pick-and-place tasks**. The system uses two Intel RealSense D435 RGB-D cameras, YOLOv8 segmentation, a point-cloud-based human state estimate, and Control Barrier Functions (CBFs) with a quadratic-programming (QP) safety filter. A Robotiq 2F-85 gripper handles the object.

> **Research prototype — not a certified safety system.** Cloning this repository does **not** make a robot installation safe or ready to move. You must recalibrate the cameras, verify the UR3's kinematics and joint-controller configuration, update the robot/gripper network settings and workcell geometry, inspect the planned motion, and provide appropriate independent safeguarding and an emergency stop. Supervise initial tests.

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

**Implementation detail:** `human_robot_distance.py` evaluates point-cloud proximity for each active robot sphere. The current controller, however, receives **one filtered representative human point** on `/obstacle_position` (plus its estimated velocity); it does **not** receive a separate closest human point for every sphere. That same representative point is used for the controller's individual sphere constraints. Do not describe the current controller as consuming per-sphere nearest-point arrays.

### Repository layout

```text
ur3_point_cloud_cbf_ws/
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

## 2. Requirements and dependencies

The code and its Python imports were checked against the files in this repository. **The installation commands below are a setup guide, not a tested, version-locked environment.** In particular, `jax`/`jaxlib`, `cbfpy`, PyTorch, TensorRT and Jetson builds must be selected for the target machine.

### 2.1 Host system and hardware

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

### 2.2 ROS packages

The packages listed in `package.xml` require the normal ROS 2 interfaces and utilities, including:

`rclpy`, `launch`, `launch_ros`, `ament_index_python`, `sensor_msgs`, `sensor_msgs_py`, `geometry_msgs`, `std_msgs`, `visualization_msgs`, `message_filters`, `tf2_ros`, `tf2_geometry_msgs`, `cv_bridge`, and the RealSense wrapper.

The UR driver, `ros2_control` controller manager, and command-line tools are additional **external runtime requirements**. They are not ROS nodes provided by this workspace.

**For a fresh Ubuntu 22.04 machine:** first install [ROS 2 Humble](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html) and set up its apt repository. Then, with ROS packages available from apt, use:

```bash
sudo apt update
sudo apt install -y \
  git python3-pip python3-venv python3-colcon-common-extensions \
  python3-rosdep python3-vcstool \
  ros-humble-ur ros-humble-realsense2-camera \
  ros-humble-ros2controlcli
```

Package availability varies by architecture and repository configuration. If the UR driver or RealSense wrapper is unavailable as a binary package, follow the respective upstream **source-build** instructions instead: [Universal Robots ROS 2 driver](https://github.com/UniversalRobots/Universal_Robots_ROS2_Driver) and [RealSense ROS wrapper](https://github.com/realsenseai/realsense-ros).

After cloning this repository (Section 3), install the ROS dependency declarations with `rosdep`:

```bash
source /opt/ros/humble/setup.bash
# Run once on a new machine only; skip if rosdep is already initialized:
# sudo rosdep init
rosdep update
rosdep install --from-paths src --ignore-src --rosdistro humble -r -y
```

### 2.3 Additional Python libraries

| Library | Used for | Installation source |
| --- | --- | --- |
| `numpy` | Kinematics, point clouds, controller and CSV math | ROS/system Python or compatible pip wheel |
| `PyYAML` | Configuration parsing | ROS/system Python or pip |
| `cv2` / OpenCV | RGB-D processing and image utilities | Prefer ROS/apt-compatible build alongside `cv_bridge` |
| `open3d` | Point cloud processing | pip/compatible wheel |
| `ultralytics` | YOLOv8 segmentation and TensorRT engine inference/export | pip, subject to PyTorch/TensorRT compatibility |
| `jax`, `jaxlib` | CBF computation and differentiation | Platform-appropriate installation |
| `cbfpy` | CBF-QP safety filter | pip (compatible with your JAX build) |
| `pandas` | Latency summary and trajectory plot tools | pip; **analysis only** |
| `matplotlib` | Trajectory/minimum-distance figures | pip; **analysis only** |

**Example for a compatible x86_64 Ubuntu/ROS installation** (not tested or pinned here):

```bash
cd ~/ur3_point_cloud_cbf_ws
source /opt/ros/humble/setup.bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install open3d ultralytics jax cbfpy pandas matplotlib
```

Use `rosdep`/apt for ROS packages and ROS-integrated OpenCV/PyYAML/NumPy where possible. The virtual environment uses `--system-site-packages` so ROS Python packages remain visible; verify that pip packages do not replace ROS-dependent binary ABI versions unexpectedly. **Do not indiscriminately upgrade NumPy, OpenCV or PyTorch on a working ROS/Jetson system.**

- **JAX:** CPU-only JAX can run the CBF code; a GPU JAX build is not a requirement merely because YOLO uses TensorRT. Refer to the [JAX installation matrix](https://docs.jax.dev/en/latest/installation.html). Do not assume the latest JAX/CBFpy release is API-compatible with this research code.
- **Jetson AGX Orin:** choose JetPack-compatible NVIDIA PyTorch, TensorRT, Open3D and JAX builds. Standard desktop pip wheels may not be suitable on ARM64. Refer to the hardware/vendor installation instructions rather than copying x86_64 wheels.
- **TensorRT:** the NVIDIA driver, CUDA, TensorRT runtime and the Ultralytics/PyTorch stack must support your GPU and the generated engine. Installation differs substantially between PC and Jetson.

Quick import check (run in the environment you will use to launch ROS nodes):

```bash
python3 -c "import rclpy, cv2, yaml, numpy, open3d, ultralytics, jax, cbfpy; print('Python imports OK')"
ros2 pkg prefix ur_robot_driver
ros2 pkg prefix realsense2_camera
```

## 3. Clone, configure and build

### 3.1 Clone

Replace `OWNER/REPOSITORY` with the actual GitHub repository. The directory name below is **an example, not a hard-coded requirement**.

```bash
cd ~
git clone https://github.com/OWNER/REPOSITORY.git ur3_point_cloud_cbf_ws
cd ur3_point_cloud_cbf_ws
source /opt/ros/humble/setup.bash
# If created in Section 2.3:
source .venv/bin/activate
```

### 3.2 Prepare the YOLO TensorRT engine

The `.engine` file is deliberately **excluded from Git** because a TensorRT engine is generally specific to the NVIDIA GPU architecture and installed runtime.

Choose **one** method:

```bash
# A: Keep the engine anywhere and point the launcher to it
export YOLO_ENGINE="/absolute/path/to/yolov8n-seg.engine"

# B: Put it in the package models directory BEFORE colcon build
cp /absolute/path/to/yolov8n-seg.engine \
  src/ur3_human_cbf/models/yolov8n-seg.engine
```

If you need to generate a new engine on a supported NVIDIA machine, the following is an **example export**, not a guarantee that your CUDA/TensorRT installation is ready:

```python
from ultralytics import YOLO
model = YOLO("yolov8n-seg.pt")
model.export(format="engine", imgsz=416, device=0)
```

The point-cloud launch files default to `yolo_imgsz:=416`; match the export size. An explicit launch argument `yolo_engine:=/absolute/path/to/model.engine` takes precedence over the environment variable. If you copy an engine into `src/ur3_human_cbf/models/` **after** building, rebuild `ur3_human_cbf` so the installed package share directory can include it.

### 3.3 Configure both cameras and their TFs

`src/ur3_human_cbf/config/camera_setup.example.yaml` contains **serial numbers and extrinsic transforms from the original laboratory setup**, not universally valid values. Never use it uncalibrated with another robot/workcell.

```bash
cp src/ur3_human_cbf/config/camera_setup.example.yaml \
  src/ur3_human_cbf/config/camera_setup.local.yaml
# Edit both serial_no, translation_xyz, rotation_xyzw, and the relevant frame names.
export UR3_CAMERA_CONFIG="$(pwd)/src/ur3_human_cbf/config/camera_setup.local.yaml"
```

This local YAML is Git-ignored. The same `UR3_CAMERA_CONFIG` setting applies to the standard point-cloud launch, its FPS variant, and the integrated 18-sphere latency launch. A launch argument can override individual camera serial numbers (`camera1_serial:=...`, `camera2_serial:=...`), but change **extrinsic transforms in the YAML**. Check that the configured `base`/`base_link` and RealSense optical frames correspond to the actual TF tree.

### 3.4 Configure the UR3, gripper and workcell

Keep the supplied controller parameters as a research reference and edit an **untracked local copy** for another installation:

```bash
mkdir -p local_config
cp src/ur3_cartesian_pick_place/config/pick_place_human_cbf_params.yaml \
  local_config/pick_place_human_cbf_params.yaml
```

Review at least `gripper_ip`, `gripper_port`, the A/B target coordinates, TCP offset and orientation, speed limits, work-table/base geometry, human observation timeout, and CBF settings. Also inspect `src/ur3_cartesian_pick_place/config/ur3_collision_spheres.yaml`: the modeled grasped object is approximately **145 × 80 × 60 mm**, not an automatically fitted object model. The **same sphere YAML** must be loaded by both the human-distance node and the CBF controller (launch option: `sphere_config:=...`). The sample robot/controller configuration is not a universal safe starting point.

### 3.5 Build

```bash
cd ~/ur3_point_cloud_cbf_ws
source /opt/ros/humble/setup.bash
# If applicable: source .venv/bin/activate
colcon build --symlink-install --packages-select ur3_human_cbf ur3_cartesian_pick_place
source install/setup.bash
```

In each new terminal, source ROS, activate the same compatible Python environment (if used), then source `install/setup.bash`. Set `YOLO_ENGINE` and `UR3_CAMERA_CONFIG` in that terminal or supply the applicable launch arguments. Config/model changes after the build may require a rebuild or use of absolute configuration/model paths.

## 4. Run the system

> **Movement warning:** Sections 4.1, 4.3 and 5 can command a physical robot. Bring up the real driver only after checking its safety hardware and network, robot-side External Control program, TCP, collision model and reachable target poses. Never start two velocity-command publishers on the same controller.

### 4.1 Terminal 1 — Universal Robots driver

```bash
source /opt/ros/humble/setup.bash
ros2 launch ur_robot_driver ur_control.launch.py \
  ur_type:=ur3 robot_ip:=YOUR_UR3_IP
```

Set up the robot's External Control URCap/program and the extracted robot calibration as documented upstream. Inspect the available controllers:

```bash
ros2 control list_controllers
```

If the installed controller manager provides `forward_velocity_controller`, switch to it as appropriate for your setup:

```bash
ros2 control switch_controllers \
  --deactivate scaled_joint_trajectory_controller \
  --activate forward_velocity_controller --strict
```

If the required controller is missing, **configure/load it** in the UR driver's controller configuration rather than assuming this repository creates it. Confirm the expected topic type and joint order before motion.

### 4.2 Terminal 2 — Cameras, YOLO and point cloud

```bash
cd ~/ur3_point_cloud_cbf_ws
source /opt/ros/humble/setup.bash
# If applicable: source .venv/bin/activate
source install/setup.bash
# If needed, set YOLO_ENGINE and UR3_CAMERA_CONFIG in this terminal.
ros2 launch ur3_human_cbf point_cloud.launch.py
```

Optional image window: `ros2 launch ur3_human_cbf point_cloud.launch.py view_img:=true`.

### 4.3 Terminal 3 — Distance estimation and CBF pick-and-place

```bash
cd ~/ur3_point_cloud_cbf_ws
source /opt/ros/humble/setup.bash
# If applicable: source .venv/bin/activate
source install/setup.bash
ros2 launch ur3_cartesian_pick_place pick_place_human_cbf.launch.py \
  controller_config:="$(pwd)/local_config/pick_place_human_cbf_params.yaml"
```

Omit `controller_config:=...` to load the repository's example controller YAML. You may also override `distance_config:=...` and `sphere_config:=...` with absolute paths. **Do not run the standard controller launch and `final18_latency.launch.py` simultaneously.**

## 5. FPS, latency logging and offline analysis

**FPS benchmark only** (not simultaneous with the same cameras in a regular run):

```bash
ros2 launch ur3_human_cbf point_cloud_fps.launch.py fps_camera:=1
# or fps_camera:=2
```

**Integrated 18-sphere latency experiment** (UR driver runs separately):

```bash
ros2 launch ur3_cartesian_pick_place final18_latency.launch.py \
  controller_config:="$(pwd)/local_config/pick_place_human_cbf_params.yaml"
# Optional gate: require_human_detection:=true
```

This launch includes camera/TF/YOLO, distance estimation, a readiness gate, the **same pick/place controller**, and a passive latency recorder. **After readiness succeeds, robot motion may start automatically.** Do not also start the normal point-cloud and controller launch files.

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

**Offline checks (no robot commands):**

```bash
python3 tools/checks/check_payload_config.py
python3 tools/checks/check_singularity_offline.py
python3 tests/test_payload_csv_logging_offline.py
python3 tests/test_singularity_offline.py
python3 tests/test_portability_config_offline.py
```

## 6. Troubleshooting

| Symptom | What to check |
| --- | --- |
| `YOLO TensorRT engine not found` | Create an engine for the local GPU; check `YOLO_ENGINE`, `yolo_engine:=...`, or the installed package's `models/` directory |
| Camera does not publish | Two valid D435 serial numbers, USB bandwidth/power, RealSense wrapper, aligned-depth topics and camera launch arguments |
| TF or distance output missing | `UR3_CAMERA_CONFIG`, camera optical frames, UR `base`/`base_link`, `/joint_states` and `/person_point_cloud_voxel_050mm` |
| `ModuleNotFoundError` | Source ROS and the same Python environment; install the missing ROS/pip dependency; check `python3 -c 'import ...'` |
| Cannot activate `forward_velocity_controller` | Inspect `ros2 control list_controllers`; configure the controller in the UR driver and verify joint interfaces |
| No matched latency rows | Detect a person, confirm `/final18_latency/*_stage` publishes and ensure comparable camera/host timestamps |
| TCP path stalls | Inspect unreachable target poses, singularity guard, CBF slack/guards, work-table geometry and recorded QP diagnostics |

## 7. Technical notes and limitations

- [Latency and CSV measurement](docs/LATENCY.md)
- [Carried-object spheres and work-table CBF](docs/PAYLOAD_CBF.md)
- [Singularity CBF and command guard](docs/SINGULARITY_CBF.md)
- [TensorRT model directory instructions](src/ur3_human_cbf/models/README.md)

This is a **fixed, calibrated pick-and-place research implementation** for a specified UR3 workcell and object. It is not plug-and-play with arbitrary robot geometries, objects, people or camera layouts. GPU inference, ROS communication and sensing delays can affect responsiveness. Soft CBF constraints, collision spheres and command guards do not replace independent safety systems or constitute a collision-free guarantee.

For the exact parameters, refer to the **active YAML files and Python code**, not values in earlier experiment reports. This documentation update did **not** include physical robot, emergency-stop, hardware latency or end-to-end installation validation. No fully pinned dependency lockfile is supplied.

### Upstream references

- [ROS 2 Humble installation](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html)
- [Universal Robots ROS 2 driver](https://github.com/UniversalRobots/Universal_Robots_ROS2_Driver)
- [RealSense ROS wrapper](https://github.com/realsenseai/realsense-ros)
- [Ultralytics YOLO export documentation](https://docs.ultralytics.com/modes/export/)
- [JAX installation and platform compatibility](https://docs.jax.dev/en/latest/installation.html)
- [CBFpy package](https://pypi.org/project/cbfpy/)
