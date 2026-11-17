# Carried-Object Collision Spheres and Work-Table CBF

The current collision geometry in `src/ur3_cartesian_pick_place/config/ur3_collision_spheres.yaml` contains **15 spheres representing the UR3/gripper** and **3 additional spheres representing the carried object**. Both `human_robot_distance.py` and `pick_place_original_cbf_controller.py` must reference the same sphere configuration.

## 1. Collision-sphere model

- **Before picking up / after releasing**: 15 robot/gripper spheres are active.
- **During carrying**: 3 spheres with `group: carried_object` are added, giving 18 active spheres.
- The payload model was fitted approximately to a **145 × 80 × 60 mm** box in a specific grasp configuration. It is **not** a generic automatically generated collision model.
- In the current YAML, `payload_01`–`payload_03` all use `link_index: 6`, radius **0.056 m**, and centers at **0.206667 / 0.255000 / 0.303333 m** on the local +Z axis of link 6. The offsets are **link-frame coordinates**, not positions to add directly to the TCP or `base_link` frame.

Previous research iterations used other sphere center positions; **the included YAML is authoritative for this version**. Verify the gripper/payload pose, box dimensions, tool orientation, link coordinates and modeled surfaces in RViz and on the real robot before motion. A sphere approximation does not exactly represent object surfaces.

## 2. State-dependent activation

| Pick-and-place state | Payload spheres in human CBF | Payload/work-table protection |
| --- | --- | --- |
| `PRE_PICK`, `PICK`, `CLOSE` | Off (15 active spheres) | Off |
| `LIFT`, `PRE_PLACE` | On (18 active spheres) | On |
| `PLACE` | On (18 active spheres) | Generally on; the logic can permit intentional placement contact near the goal XY when human avoidance is inactive |
| `OPEN` | On (18 active spheres) | Off (object release) |
| `RETREAT` | Off (15 active spheres) | Off |

`/carried_object_active` (`std_msgs/Bool`) reports a **state-machine assumption**, not a sensor-confirmed physical grasp or verification that the object remains attached.

## 3. Scope of protection

- During transport, the configured CBF/guard logic covers the carried-object sphere model in relation to the person, mounting plate and work-table geometry.
- The modeled table is a finite rectangle representing the tabletop; it does not automatically include legs, edges of other equipment, or all obstacles in the cell.
- `object_table_command_guard_enabled` applies an additional post-QP check: under its configured lookahead, a command predicted to worsen a modeled table-clearance violation may be replaced with zero velocity. **This is not a validated braking-distance or network-latency safety guarantee.**
- Inactive sphere constraints are handled within the fixed-size computation structure rather than changing the QP dimension on every control step.

Relevant configuration keys include `object_place_contact_xy_tolerance`, `object_table_command_guard_enabled`, `object_table_guard_lookahead_s`, `work_table_*`, `base_plate_*`, and `collision_sphere_config`. Check the **active** controller YAML for numeric settings.

## 4. How to read the payload CSV columns

The controller writes `~/ur3_cbf_logs/pick_place_cbf_*.csv`.

| Column | Meaning |
| --- | --- |
| `carried_object_active` | Carrying flag inferred from the state machine (1/0) |
| `payload_table_h_m` | Payload-to-table **barrier clearance including safety margin** |
| `payload_table_collision_clearance_m` | Modeled **surface gap excluding the safety margin** |
| `payload_table_collision` | 1 when modeled clearance is non-positive; **not direct observation of a physical collision** |
| `payload_table_safety_violation` | 1 when the protection condition is active and `payload_table_h_m <= 0` |
| `payload_table_contact_allowed` | Identifies states where intentional placement contact can be permitted |
| `payload_table_command_blocked` | 1 if the predictive command guard blocks the requested command |
| `human_observation_valid` | Whether a human observation is within the configured validity timeout |
| `tcp_xy_error_m`, `tcp_z_error_m` | TCP XY error and signed Z error relative to the active state target |

**Interpretation caveat:** a recorded modeled collision does not prove physical impact. Conversely, conservative collision spheres can overlap a model surface even when the physical object remains clear.

## 5. LIFT/PRE_PLACE checks

The supplied YAML uses `lift_xy_tolerance` and `pre_place_xy_tolerance` of **0.003 m**. Its asymmetric Z tolerances are **0.002 m below** and **0.010 m above** the target. `PICK`/`PLACE` use the separate `contact_position_tolerance`. These are **values from the included YAML**, not universal tolerances.

If the trajectory stalls, inspect `tcp_xy_error_m`, `tcp_z_error_m`, `payload_table_h_m`, avoidance state, `qdot_bounded_*`, `qdot_qp_raw_*`, `qp_filter_delta_norm`, and `post_qp_guard_delta_norm` together. Geometric diagnostic residuals are not the full KKT residuals of the CBFpy optimizer and do not themselves cover all singularity constraints.

```bash
python3 tools/checks/check_payload_config.py
python3 tests/test_payload_csv_logging_offline.py
ros2 topic echo /carried_object_active
ros2 topic echo /cbf_min_h
```

Offline checks verify selected configuration and program logic. They do **not** demonstrate real collision avoidance or validated 18-sphere real-time performance.
