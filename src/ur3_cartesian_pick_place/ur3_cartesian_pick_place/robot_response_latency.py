#!/usr/bin/env python3
"""Standalone UR3 command-to-motion latency experiment.

This node intentionally does NOT run the camera, point-cloud, CBF, or pick/place
pipeline.  It repeatedly sends a small joint-velocity step through the same
/forward_velocity_controller/commands topic used by the controller and detects
when the corresponding actual joint velocity appears in /joint_states.

The experiment alternates +step and -step commands to limit net joint drift and
records both:
  1) first step command -> observed motion onset
  2) first zero command -> observed stop

The primary latency uses the local /joint_states callback receive time, so it
includes ROS 2/controller/network/robot response and the feedback return path.
When JointState.header.stamp is usable, a second timestamp-based value is also
logged for reference.
"""

import csv
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray


JOINTS = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
]


class RobotResponseLatency(Node):
    def __init__(self):
        super().__init__('ur3_robot_response_latency')

        defaults = {
            'velocity_command_topic': '/forward_velocity_controller/commands',
            'joint_state_topic': '/joint_states',
            'command_rate_hz': 50.0,
            'target_joint': 'shoulder_lift_joint',
            'step_speed_rad_s': 0.02,
            'trials': 50,
            'initial_settle_s': 2.0,
            'baseline_s': 0.50,
            'step_hold_s': 0.60,
            'post_stop_settle_s': 0.50,
            'motion_timeout_s': 0.50,
            'stop_timeout_s': 0.50,
            'motion_threshold_rad_s': 0.003,
            'motion_fraction_of_step': 0.10,
            'stop_threshold_rad_s': 0.003,
            'noise_sigma_multiplier': 5.0,
            'consecutive_samples': 3,
            'max_position_drift_rad': 0.08,
            'max_abs_actual_velocity_rad_s': 0.15,
            'log_directory': '~/ur3_cbf_logs',
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

        gp = lambda n: self.get_parameter(n).value
        self.command_topic = str(gp('velocity_command_topic'))
        self.joint_state_topic = str(gp('joint_state_topic'))
        self.rate_hz = float(gp('command_rate_hz'))
        self.dt = 1.0 / max(self.rate_hz, 1.0)
        self.target_joint = str(gp('target_joint'))
        self.step_speed = abs(float(gp('step_speed_rad_s')))
        self.trials = max(1, int(gp('trials')))
        self.initial_settle_s = max(0.0, float(gp('initial_settle_s')))
        self.baseline_s = max(0.1, float(gp('baseline_s')))
        self.step_hold_s = max(0.1, float(gp('step_hold_s')))
        self.post_stop_settle_s = max(0.1, float(gp('post_stop_settle_s')))
        self.motion_timeout_s = max(0.05, float(gp('motion_timeout_s')))
        self.stop_timeout_s = max(0.05, float(gp('stop_timeout_s')))
        self.motion_threshold = abs(float(gp('motion_threshold_rad_s')))
        self.motion_fraction = max(0.0, float(gp('motion_fraction_of_step')))
        self.stop_threshold = abs(float(gp('stop_threshold_rad_s')))
        self.noise_sigma_multiplier = max(0.0, float(gp('noise_sigma_multiplier')))
        self.consecutive_samples_required = max(1, int(gp('consecutive_samples')))
        self.max_position_drift = abs(float(gp('max_position_drift_rad')))
        self.max_abs_actual_velocity = abs(float(gp('max_abs_actual_velocity_rad_s')))
        self.log_dir = Path(os.path.expanduser(str(gp('log_directory'))))

        if self.target_joint not in JOINTS:
            raise ValueError(f'target_joint must be one of {JOINTS}, got {self.target_joint!r}')
        self.target_index = JOINTS.index(self.target_joint)

        self.command_pub = self.create_publisher(Float64MultiArray, self.command_topic, 10)
        self.create_subscription(JointState, self.joint_state_topic, self.joint_state_callback, 50)

        self.latest_q: Optional[np.ndarray] = None
        self.latest_qdot: Optional[np.ndarray] = None
        self.latest_joint_state_receive_ns: Optional[int] = None
        self.latest_joint_state_stamp_ns: Optional[int] = None
        self.previous_q: Optional[np.ndarray] = None
        self.previous_receive_ns: Optional[int] = None

        self.state = 'WAIT_FEEDBACK'
        self.state_enter_ns = self.now_ns()
        self.experiment_start_ns: Optional[int] = None
        self.initial_target_position: Optional[float] = None

        self.trial_index = 0
        self.direction = 1.0
        self.baseline_samples = []
        self.baseline_mean = 0.0
        self.baseline_std = 0.0
        self.effective_motion_threshold = self.motion_threshold

        self.step_command_ns: Optional[int] = None
        self.motion_detect_receive_ns: Optional[int] = None
        self.motion_detect_stamp_ns: Optional[int] = None
        self.motion_detect_velocity: Optional[float] = None
        self.motion_consecutive = 0
        self.motion_latched = False

        self.stop_command_ns: Optional[int] = None
        self.stop_detect_receive_ns: Optional[int] = None
        self.stop_detect_stamp_ns: Optional[int] = None
        self.stop_detect_velocity: Optional[float] = None
        self.stop_consecutive = 0
        self.stop_latched = False

        self.step_phase_start_ns: Optional[int] = None
        self.stop_phase_start_ns: Optional[int] = None
        self.current_trial_status = 'pending'
        self.safety_aborted = False
        self.finished = False

        self.rows = []
        self.csv_file = None
        self.csv_writer = None
        self.csv_path = None
        self.init_csv()

        self.timer = self.create_timer(self.dt, self.timer_callback)

        self.get_logger().warning(
            'ROBOT RESPONSE LATENCY TEST: this node commands real joint velocity. '
            'Keep the robot workspace clear and use the robot emergency stop if needed.'
        )
        self.get_logger().info(
            f'target_joint={self.target_joint}, step=±{self.step_speed:.4f} rad/s, '
            f'trials={self.trials}, rate={self.rate_hz:.1f} Hz'
        )
        self.get_logger().info(f'CSV: {self.csv_path}')

    def now_ns(self) -> int:
        return int(self.get_clock().now().nanoseconds)

    @staticmethod
    def stamp_to_ns(msg: JointState) -> Optional[int]:
        sec = int(msg.header.stamp.sec)
        nsec = int(msg.header.stamp.nanosec)
        if sec == 0 and nsec == 0:
            return None
        return sec * 1_000_000_000 + nsec

    @staticmethod
    def ms(delta_ns: Optional[int]) -> float:
        if delta_ns is None:
            return math.nan
        return float(delta_ns) / 1.0e6

    def init_csv(self):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.csv_path = self.log_dir / f'robot_response_latency_{timestamp}.csv'
        self.csv_file = open(self.csv_path, 'w', newline='', buffering=1)
        fieldnames = [
            'trial', 'direction', 'target_joint', 'step_speed_rad_s',
            'status', 'baseline_mean_rad_s', 'baseline_std_rad_s',
            'effective_motion_threshold_rad_s',
            'step_command_ns', 'motion_detect_receive_ns', 'motion_detect_stamp_ns',
            'command_to_motion_feedback_ms', 'command_to_motion_jointstamp_ms',
            'motion_detect_velocity_rad_s',
            'stop_command_ns', 'stop_detect_receive_ns', 'stop_detect_stamp_ns',
            'command_to_stop_feedback_ms', 'command_to_stop_jointstamp_ms',
            'stop_detect_velocity_rad_s',
            'target_position_rad', 'position_drift_from_start_rad',
        ]
        self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=fieldnames)
        self.csv_writer.writeheader()

    def publish_velocity(self, target_velocity: float):
        data = [0.0] * 6
        data[self.target_index] = float(target_velocity)
        msg = Float64MultiArray()
        msg.data = data
        self.command_pub.publish(msg)

    def publish_zero(self):
        self.publish_velocity(0.0)

    def joint_state_callback(self, msg: JointState):
        receive_ns = self.now_ns()
        position_lookup = dict(zip(msg.name, msg.position))
        try:
            q = np.asarray([position_lookup[name] for name in JOINTS], dtype=float)
        except KeyError:
            return

        qdot = None
        if len(msg.velocity) == len(msg.name):
            velocity_lookup = dict(zip(msg.name, msg.velocity))
            try:
                qdot = np.asarray([velocity_lookup[name] for name in JOINTS], dtype=float)
            except KeyError:
                qdot = None

        # Fallback if the driver does not populate JointState.velocity.
        if qdot is None and self.previous_q is not None and self.previous_receive_ns is not None:
            dt = (receive_ns - self.previous_receive_ns) * 1.0e-9
            if dt > 1.0e-6:
                qdot = (q - self.previous_q) / dt

        self.previous_q = q.copy()
        self.previous_receive_ns = receive_ns
        self.latest_q = q
        self.latest_joint_state_receive_ns = receive_ns
        self.latest_joint_state_stamp_ns = self.stamp_to_ns(msg)

        if qdot is None or not np.all(np.isfinite(qdot)):
            return
        self.latest_qdot = qdot

        target_v = float(qdot[self.target_index])
        if abs(target_v) > self.max_abs_actual_velocity:
            self.abort_safely(
                f'actual {self.target_joint} velocity {target_v:.4f} rad/s exceeded '
                f'limit {self.max_abs_actual_velocity:.4f} rad/s'
            )
            return

        if self.state == 'BASELINE':
            self.baseline_samples.append(target_v)

        elif self.state == 'STEP' and not self.motion_latched:
            delta = self.direction * (target_v - self.baseline_mean)
            if delta >= self.effective_motion_threshold:
                self.motion_consecutive += 1
                if self.motion_consecutive == 1:
                    self.motion_detect_receive_ns = receive_ns
                    self.motion_detect_stamp_ns = self.latest_joint_state_stamp_ns
                    self.motion_detect_velocity = target_v
                if self.motion_consecutive >= self.consecutive_samples_required:
                    # Latch the event, but keep the timestamp of the FIRST sample
                    # in the confirmed run so the 3-sample validation itself does
                    # not artificially add latency to the reported onset.
                    self.motion_latched = True
            else:
                self.motion_consecutive = 0
                self.motion_detect_receive_ns = None
                self.motion_detect_stamp_ns = None
                self.motion_detect_velocity = None

        elif self.state == 'STOP' and not self.stop_latched:
            if abs(target_v - self.baseline_mean) <= self.stop_threshold:
                self.stop_consecutive += 1
                if self.stop_consecutive == 1:
                    self.stop_detect_receive_ns = receive_ns
                    self.stop_detect_stamp_ns = self.latest_joint_state_stamp_ns
                    self.stop_detect_velocity = target_v
                if self.stop_consecutive >= self.consecutive_samples_required:
                    self.stop_latched = True
            else:
                self.stop_consecutive = 0
                self.stop_detect_receive_ns = None
                self.stop_detect_stamp_ns = None
                self.stop_detect_velocity = None

    def enter_state(self, state: str, now_ns: Optional[int] = None):
        self.state = state
        self.state_enter_ns = self.now_ns() if now_ns is None else int(now_ns)

    def elapsed_state_s(self, now_ns: int) -> float:
        return (now_ns - self.state_enter_ns) * 1.0e-9

    def begin_baseline(self, now_ns: int):
        self.baseline_samples = []
        self.motion_consecutive = 0
        self.motion_latched = False
        self.stop_consecutive = 0
        self.stop_latched = False
        self.motion_detect_receive_ns = None
        self.motion_detect_stamp_ns = None
        self.motion_detect_velocity = None
        self.stop_detect_receive_ns = None
        self.stop_detect_stamp_ns = None
        self.stop_detect_velocity = None
        self.step_command_ns = None
        self.stop_command_ns = None
        self.current_trial_status = 'pending'
        self.enter_state('BASELINE', now_ns)

    def finalize_baseline(self):
        if not self.baseline_samples:
            self.baseline_mean = 0.0
            self.baseline_std = 0.0
        else:
            arr = np.asarray(self.baseline_samples, dtype=float)
            self.baseline_mean = float(np.mean(arr))
            self.baseline_std = float(np.std(arr))
        self.effective_motion_threshold = max(
            self.motion_threshold,
            self.motion_fraction * self.step_speed,
            self.noise_sigma_multiplier * self.baseline_std,
        )

    def start_step(self, now_ns: int):
        self.finalize_baseline()
        self.motion_consecutive = 0
        self.motion_latched = False
        self.motion_detect_receive_ns = None
        self.motion_detect_stamp_ns = None
        self.motion_detect_velocity = None
        self.step_command_ns = now_ns
        self.step_phase_start_ns = now_ns
        self.publish_velocity(self.direction * self.step_speed)
        self.enter_state('STEP', now_ns)
        self.get_logger().info(
            f'[Trial {self.trial_index + 1:02d}/{self.trials}] '
            f'STEP {self.direction * self.step_speed:+.4f} rad/s, '
            f'baseline={self.baseline_mean:+.5f}, '
            f'threshold={self.effective_motion_threshold:.5f}'
        )

    def start_stop(self, now_ns: int, status: str):
        self.current_trial_status = status
        self.stop_consecutive = 0
        self.stop_latched = False
        self.stop_detect_receive_ns = None
        self.stop_detect_stamp_ns = None
        self.stop_detect_velocity = None
        self.stop_command_ns = now_ns
        self.stop_phase_start_ns = now_ns
        self.publish_zero()
        self.enter_state('STOP', now_ns)

    def motion_confirmed(self) -> bool:
        return self.motion_latched

    def stop_confirmed(self) -> bool:
        return self.stop_latched

    def check_position_safety(self):
        if self.latest_q is None or self.initial_target_position is None:
            return True
        drift = float(self.latest_q[self.target_index] - self.initial_target_position)
        if abs(drift) > self.max_position_drift:
            self.abort_safely(
                f'{self.target_joint} drift {drift:+.4f} rad exceeded '
                f'limit ±{self.max_position_drift:.4f} rad'
            )
            return False
        return True

    def timer_callback(self):
        if self.finished or self.safety_aborted:
            self.publish_zero()
            return

        now_ns = self.now_ns()

        if self.state == 'WAIT_FEEDBACK':
            self.publish_zero()
            if self.latest_q is not None and self.latest_qdot is not None:
                self.initial_target_position = float(self.latest_q[self.target_index])
                self.experiment_start_ns = now_ns
                self.enter_state('INITIAL_SETTLE', now_ns)
                self.get_logger().info(
                    f'Joint feedback received. Initial {self.target_joint} position = '
                    f'{self.initial_target_position:.5f} rad. Settling...'
                )
            return

        if not self.check_position_safety():
            return

        if self.state == 'INITIAL_SETTLE':
            self.publish_zero()
            if self.elapsed_state_s(now_ns) >= self.initial_settle_s:
                self.begin_baseline(now_ns)
            return

        if self.state == 'BASELINE':
            self.publish_zero()
            if self.elapsed_state_s(now_ns) >= self.baseline_s:
                self.start_step(now_ns)
            return

        if self.state == 'STEP':
            self.publish_velocity(self.direction * self.step_speed)
            elapsed = (now_ns - self.step_phase_start_ns) * 1.0e-9

            # Keep the step active for a fixed hold time. If motion never appears,
            # stop earlier only when the response timeout is exceeded.
            if self.motion_confirmed() and elapsed >= self.step_hold_s:
                self.start_stop(now_ns, 'ok')
            elif not self.motion_confirmed() and elapsed >= self.motion_timeout_s:
                self.get_logger().warning(
                    f'[Trial {self.trial_index + 1:02d}] motion timeout '
                    f'after {elapsed * 1000.0:.1f} ms'
                )
                self.start_stop(now_ns, 'motion_timeout')
            return

        if self.state == 'STOP':
            self.publish_zero()
            elapsed = (now_ns - self.stop_phase_start_ns) * 1.0e-9
            if self.stop_confirmed():
                self.finish_trial(now_ns)
                self.enter_state('POST_STOP', now_ns)
            elif elapsed >= self.stop_timeout_s:
                if self.current_trial_status == 'ok':
                    self.current_trial_status = 'stop_timeout'
                else:
                    self.current_trial_status += '+stop_timeout'
                self.get_logger().warning(
                    f'[Trial {self.trial_index + 1:02d}] stop timeout '
                    f'after {elapsed * 1000.0:.1f} ms'
                )
                self.finish_trial(now_ns)
                self.enter_state('POST_STOP', now_ns)
            return

        if self.state == 'POST_STOP':
            self.publish_zero()
            if self.elapsed_state_s(now_ns) >= self.post_stop_settle_s:
                self.trial_index += 1
                if self.trial_index >= self.trials:
                    self.finish_experiment()
                else:
                    self.direction *= -1.0
                    self.begin_baseline(now_ns)
            return

    def finish_trial(self, now_ns: int):
        motion_receive_delta = None
        motion_stamp_delta = None
        if self.step_command_ns is not None and self.motion_detect_receive_ns is not None:
            motion_receive_delta = self.motion_detect_receive_ns - self.step_command_ns
        if self.step_command_ns is not None and self.motion_detect_stamp_ns is not None:
            motion_stamp_delta = self.motion_detect_stamp_ns - self.step_command_ns

        stop_receive_delta = None
        stop_stamp_delta = None
        if self.stop_command_ns is not None and self.stop_detect_receive_ns is not None:
            stop_receive_delta = self.stop_detect_receive_ns - self.stop_command_ns
        if self.stop_command_ns is not None and self.stop_detect_stamp_ns is not None:
            stop_stamp_delta = self.stop_detect_stamp_ns - self.stop_command_ns

        q_target = math.nan
        drift = math.nan
        if self.latest_q is not None:
            q_target = float(self.latest_q[self.target_index])
            if self.initial_target_position is not None:
                drift = q_target - self.initial_target_position

        row = {
            'trial': self.trial_index + 1,
            'direction': int(self.direction),
            'target_joint': self.target_joint,
            'step_speed_rad_s': self.direction * self.step_speed,
            'status': self.current_trial_status,
            'baseline_mean_rad_s': self.baseline_mean,
            'baseline_std_rad_s': self.baseline_std,
            'effective_motion_threshold_rad_s': self.effective_motion_threshold,
            'step_command_ns': self.step_command_ns or '',
            'motion_detect_receive_ns': self.motion_detect_receive_ns or '',
            'motion_detect_stamp_ns': self.motion_detect_stamp_ns or '',
            'command_to_motion_feedback_ms': self.ms(motion_receive_delta),
            'command_to_motion_jointstamp_ms': self.ms(motion_stamp_delta),
            'motion_detect_velocity_rad_s': (
                self.motion_detect_velocity if self.motion_detect_velocity is not None else math.nan
            ),
            'stop_command_ns': self.stop_command_ns or '',
            'stop_detect_receive_ns': self.stop_detect_receive_ns or '',
            'stop_detect_stamp_ns': self.stop_detect_stamp_ns or '',
            'command_to_stop_feedback_ms': self.ms(stop_receive_delta),
            'command_to_stop_jointstamp_ms': self.ms(stop_stamp_delta),
            'stop_detect_velocity_rad_s': (
                self.stop_detect_velocity if self.stop_detect_velocity is not None else math.nan
            ),
            'target_position_rad': q_target,
            'position_drift_from_start_rad': drift,
        }
        self.rows.append(row)
        self.csv_writer.writerow(row)

        move_ms = row['command_to_motion_feedback_ms']
        stop_ms = row['command_to_stop_feedback_ms']
        self.get_logger().info(
            f'[Trial {self.trial_index + 1:02d}] status={self.current_trial_status}, '
            f'motion={move_ms:.2f} ms, stop={stop_ms:.2f} ms, drift={drift:+.5f} rad'
        )

    def finish_experiment(self):
        self.finished = True
        self.enter_state('FINISHED')
        for _ in range(5):
            self.publish_zero()

        self.print_summary()
        if self.csv_file is not None:
            self.csv_file.flush()
        self.get_logger().info(f'Experiment complete. CSV saved to: {self.csv_path}')
        self.get_logger().info('Robot is being held at zero velocity. Ctrl+C to exit.')

    def print_summary(self):
        if not self.rows:
            self.get_logger().warning('No completed trials to summarize.')
            return

        def values(key):
            vals = []
            for row in self.rows:
                value = row[key]
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value) and value >= 0.0:
                    vals.append(value)
            return np.asarray(vals, dtype=float)

        for label, key in [
            ('COMMAND -> MOTION (feedback receive)', 'command_to_motion_feedback_ms'),
            ('STOP COMMAND -> STOP (feedback receive)', 'command_to_stop_feedback_ms'),
        ]:
            arr = values(key)
            if arr.size == 0:
                self.get_logger().warning(f'{label}: no valid samples')
                continue
            self.get_logger().info(
                f'{label}: n={arr.size}, mean={np.mean(arr):.2f} ms, '
                f'median={np.median(arr):.2f} ms, std={np.std(arr):.2f} ms, '
                f'P95={np.percentile(arr, 95):.2f} ms, max={np.max(arr):.2f} ms'
            )

    def abort_safely(self, reason: str):
        if self.safety_aborted:
            return
        self.safety_aborted = True
        self.finished = True
        self.get_logger().error(f'SAFETY ABORT: {reason}')
        for _ in range(10):
            self.publish_zero()
        if self.csv_file is not None:
            self.csv_file.flush()
        self.get_logger().error('Zero velocity commanded. Use Ctrl+C after verifying robot stop.')

    def destroy_node(self):
        try:
            for _ in range(5):
                self.publish_zero()
            if self.csv_file is not None:
                self.csv_file.flush()
                self.csv_file.close()
                self.csv_file = None
        finally:
            super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = RobotResponseLatency()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
