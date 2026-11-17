# UR3 Singularity CBF and Command Guard

`pick_place_original_cbf_controller.py` contains a singularity-related constraint based on the manipulability of the UR3's **full 6×6 TCP Jacobian**. The default parameters are in `src/ur3_cartesian_pick_place/config/pick_place_human_cbf_params.yaml`.

## 1. Manipulability barrier

Let `q` denote six joint angles and `qdot` their commanded velocities. With the TCP geometric Jacobian `J(q) = [J_v; J_ω]` (6×6), the code uses:

- Manipulability index: `μ(q) = |det(J(q))|` (for a square Jacobian, equal to the product of its singular values).
- Regularized barrier: `h_sing(q) = sqrt(det(J(q))² + (1e-8)²) / μ_min - 1`.
- Velocity constraint: `∇h_sing(q)^T qdot + γ_sing h_sing(q) >= 0`.

This constraint is incorporated into the CBFpy safety filter alongside the geometric CBF constraints. It is an **additional research safeguard** against approaching selected near-singular configurations, not a certified bound for all postures or platforms.

## 2. Active YAML example

These are the actual settings provided in this ZIP. They should not be confused with parameters from another experiment or earlier source revision.

```yaml
singularity_cbf_enabled: true
singularity_manipulability_min: 0.0005
singularity_cbf_gamma: 2.0
singularity_command_guard_enabled: true
singularity_command_lookahead_s: 0.10
dls_lambda: 0.02
```

- `singularity_cbf_enabled`: enables the manipulability-based CBF condition.
- `singularity_manipulability_min`: configuration-specific manipulability threshold; its numerical scale is **not a universal standard**, because translational and rotational Jacobian units are mixed.
- `singularity_command_guard_enabled`: additional post-QP check that can issue a zero-velocity command if the prediction would worsen a threshold crossing even when the soft CBF-QP uses slack.
- `dls_lambda`: damping used in the nominal Cartesian-to-joint velocity conversion.

**Important:** if the initial pose has `μ(q) < μ_min`, the guard may hold the robot or prevent convergence. Adjusting the threshold is not a substitute for examining the initial configuration, task goals and available path.

## 3. Recorded fields and offline checks

Selected columns in `~/ur3_cbf_logs/pick_place_cbf_*.csv`:

- `singularity_mu`, `singularity_sigma_min`, `singularity_h`
- `singularity_cbf_enabled`, `singularity_command_blocked`
- `qdot_bounded_*`, `qdot_qp_raw_*`, `qp_filter_delta_norm`, `post_qp_guard_delta_norm`, and related diagnostics

```bash
cd ~/ur3_point_cloud_cbf_ws
python3 tools/checks/check_singularity_offline.py
python3 tests/test_singularity_offline.py
```

These offline checks exercise formulas or numerical/code paths. They do **not** verify 50 Hz execution with actual UR3 hardware, QP convergence, braking distance, or fail-safe behavior. Measure the actual initial manipulability, minimum value along the A/B task, and QP computation time in the deployment environment.

## 4. Implementation notes

- Although the controller's filename contains `original`, it is the **current controller** launched by both standard pick-and-place and integrated latency workflows.
- A manipulability CBF is **not a singularity-free motion planner**. Reachable goals and intermediate configurations still need attention.
- The index and threshold depend on UR3 kinematics and the configured TCP offset. They must not be assumed transferable to another manipulator or tool calibration.
- The relaxed/soft QP and prediction-based stop check cannot replace certified equipment safeguards or an independent emergency-stop system.
