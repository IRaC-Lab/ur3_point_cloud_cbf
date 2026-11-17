# 18-Sphere Latency Measurement and CSV Analysis

This document describes the current `final18_latency.launch.py`, `final18_latency_recorder.py`, and analysis scripts. The integrated experiment uses the **same camera, distance and controller implementations** as the standard workflow. The recorder itself does not publish robot motion commands. See the [main README](../README.md) for installation and workcell configuration.

## 1. What is measured?

- **Point cloud (`point_cloud.py`)**: processing-worker time and timestamps associated with the source camera depth image and published point cloud.
- **Human distance (`human_robot_distance.py`)**: distance callback and nearest-distance computation time.
- **Controller (`pick_place_original_cbf_controller.py`)**: active-sphere forward kinematics, geometric CBF diagnostics, **the entire CBFpy filter invocation**, and control-loop time.
- **Passive recorder (`final18_latency_recorder.py`)**: matches `/final18_latency/cloud_stage`, `/distance_stage`, and `/controller_stage` by the **same source-camera timestamp**. Where multiple commands are associated with one frame, the first command that uses it is selected.

**Measurement boundary:** `camera_to_command_ms` represents the interval between a camera image header timestamp and publication of the ROS joint-velocity command. It **excludes physical robot response and braking**. A valid latency estimate requires comparable clock references; mismatched or unsynchronized clocks undermine the result.

## 2. Integrated launch

**Safety prerequisite:** Have the appropriate UR driver, `forward_velocity_controller`, gripper configuration, calibrated dual-camera TFs and TensorRT engine in place. **A successful readiness gate can automatically start actual pick-and-place motion.**

```bash
cd ~/ur3_point_cloud_cbf_ws
source /opt/ros/humble/setup.bash
# If applicable: source .venv/bin/activate
source install/setup.bash
ros2 launch ur3_cartesian_pick_place final18_latency.launch.py
```

Startup sequence: Camera 1 at approximately 0 s → Camera 2 after 5 s → camera TF after 10 s → point-cloud node after 20 s → distance node after 23 s → readiness gate after 24 s. The default readiness timeout is 120 s; the controller is not started if the gate fails. This gate checks **ROS data readiness**, not the physical safety of the workcell.

Examples:

```bash
# Require a valid human observation before allowing controller startup
ros2 launch ur3_cartesian_pick_place final18_latency.launch.py \
  require_human_detection:=true

# Override model and controller configuration
ros2 launch ur3_cartesian_pick_place final18_latency.launch.py \
  yolo_engine:=/absolute/path/to/yolov8n-seg.engine \
  controller_config:=/absolute/path/to/site_controller.yaml
```

Available overrides also include `distance_config`, `sphere_config`, `camera1_serial`, `camera2_serial`, `yolo_device`, `yolo_imgsz`, `mask_erode`, `point_step`, `voxel_size`, `region_depth_threshold`, `region_max_depth_diff`, and `ready_timeout_sec`. Set **camera extrinsics** via the `UR3_CAMERA_CONFIG` YAML described in the main README. The integrated launch does not open the YOLO image window.

**Avoid duplicate nodes:** do not run `point_cloud.launch.py`, `pick_place_human_cbf.launch.py`, or another joint-velocity publisher alongside the integrated launch. Start the UR driver separately.

## 3. Passive recorder only

With the standard camera and CBF controller already running, start an **additional terminal**:

```bash
ros2 launch ur3_cartesian_pick_place final18_latency_recorder.launch.py
```

The recorder subscribes to data and does not alter the controller. Camera timestamps and ROS host timestamps must be comparable. Where practical, run all components on the same PC/Jetson with `use_sim_time=false`.

## 4. CSV files and interpretation

Default output directory: `~/ur3_cbf_logs/`.

| Filename pattern | Selected fields / meaning |
| --- | --- |
| `final18_controller_cycles_*.csv` | `controller_total_ms`, `sphere_fk_ms`, `geometric_cbf_diagnostic_ms`, `cbfpy_filter_ms`, `controller_active_spheres`, `carrying_object`, `qp_status` |
| `final18_latency_matched_*.csv` | `camera_to_cloud_ms`, `cloud_to_distance_output_ms`, `distance_output_to_command_ms`, `camera_to_command_ms`, `camera_processing_worker_ms`, `distance_callback_ms`, `nearest_distance_only_ms`, `raw_cloud_points_before_voxel` |
| `pick_place_cbf_*.csv` | TCP trajectory, motion state, distances, avoidance status, QP, payload/table and singularity diagnostics |

- **15 vs 18 active spheres:** before grasping, 15 robot spheres are active. While carrying the object, three payload spheres increase the count to 18. For comparisons labeled “18 spheres,” filter on `controller_active_spheres == 18` and `carrying_object == 1`.
- **`cbfpy_filter_ms`** times the whole CBFpy safety-filter call; do not label it pure QP solver time.
- **`geometric_cbf_diagnostic_ms`** is a separate diagnostic computation.
- **No human observation:** a matched CSV may be empty if the distance-estimation stage has no suitable observations.
- **Asynchronous stages:** `controller_total_ms` and the sum of camera-to-command components are not interchangeable; verify the definitions and actual CSV headers.

## 5. Analysis commands

```bash
cd ~/ur3_point_cloud_cbf_ws
python3 tools/analysis/analyze_final18_latency.py \
  ~/ur3_cbf_logs/final18_latency_matched_*.csv --carrying-only
python3 tools/analysis/analyze_final18_latency.py \
  ~/ur3_cbf_logs/final18_controller_cycles_*.csv --carrying-only
python3 tools/analysis/plot_final_trajectory.py \
  ~/ur3_cbf_logs/pick_place_cbf_YYYYMMDD_HHMMSS.csv
# Select a particular pick-and-place cycle if needed:
python3 tools/analysis/plot_final_trajectory.py \
  ~/ur3_cbf_logs/pick_place_cbf_YYYYMMDD_HHMMSS.csv --cycle 1
```

The latency analyzer reports sample count, mean, standard deviation, P95, and maximum for available millisecond columns. The plotter generates 3D/TCP top-view and distance/barrier graphics.

**Separate command-to-observed-robot-response test:** with the UR driver and velocity controller running, and **no other velocity publisher**, use:

```bash
ros2 launch ur3_cartesian_pick_place robot_response_latency.launch.py
```

`robot_response_latency_*.csv` records command-to-motion and command-to-stop response **inferred from joint feedback**. This is not a direct sensor measurement of the first physical motion at the actuator.

## 6. Diagnostic checks

- If readiness fails, inspect both cameras, the TensorRT engine, TF, `/joint_states` and the distance node.
- Inspect stage publication with `ros2 topic hz /final18_latency/cloud_stage`, `ros2 topic hz /final18_latency/distance_stage` and `ros2 topic hz /final18_latency/controller_stage`.
- For zero matched rows, check human detections, distance-stage output and matching source timestamps.
- When comparing PC and Jetson, keep the algorithms, inference input size, sphere configuration, scene conditions and 15/18-sphere selection consistent. Build a compatible TensorRT engine for each target device.

No physical UR3 motion, braking, clock accuracy, or end-to-end latency performance was validated as part of this documentation-only update.
