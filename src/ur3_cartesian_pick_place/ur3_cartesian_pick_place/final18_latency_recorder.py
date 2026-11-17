#!/usr/bin/env python3
"""Passive, source-stamp-matched latency CSV recorder for final 18-sphere WS.

Listen only. Never publishes a robot command or changes the CBF. Run this with
both the original point_cloud and pick_place_human_cbf launches.

All ROS stamps must use the same system clock (single machine, use_sim_time=false).
Stage ordering on separate ROS topics is not guaranteed; join by source stamp.
The first command using each source camera stamp is used for camera-to-command
latency. Actual robot response is not measured by this passive recorder.
"""
import csv
from datetime import datetime
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int64MultiArray


CYCLE_COLUMNS = [
    'source_camera_stamp_ns', 'command_stamp_ns', 'controller_total_ms',
    'sphere_fk_ms', 'geometric_cbf_diagnostic_ms', 'cbfpy_filter_ms',
    'controller_active_spheres', 'carrying_object', 'qp_status',
]
MATCH_COLUMNS = [
    'source_camera_stamp_ns', 'camera_to_cloud_ms',
    'cloud_to_distance_output_ms', 'distance_output_to_command_ms',
    'camera_to_command_ms', 'camera_processing_worker_ms',
    'distance_callback_ms', 'nearest_distance_only_ms',
    'controller_total_ms', 'sphere_fk_ms',
    'geometric_cbf_diagnostic_ms', 'cbfpy_filter_ms',
    'distance_active_spheres', 'controller_active_spheres',
    'carrying_object', 'qp_status', 'raw_cloud_points_before_voxel',
]


def ms(ns):
    return round(int(ns) * 1.0e-6, 6)


class Final18LatencyRecorder(Node):
    def __init__(self):
        super().__init__('final18_latency_recorder')
        self.declare_parameter('log_directory', '~/ur3_cbf_logs')
        self.declare_parameter('max_pending_frames', 1500)
        self.log_directory = Path(self.get_parameter('log_directory').value).expanduser()
        self.log_directory.mkdir(parents=True, exist_ok=True)
        name_stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.cycles_path = self.log_directory / f'final18_controller_cycles_{name_stamp}.csv'
        self.matched_path = self.log_directory / f'final18_latency_matched_{name_stamp}.csv'
        self.cycles_file = open(self.cycles_path, 'w', newline='', buffering=1)
        self.matched_file = open(self.matched_path, 'w', newline='', buffering=1)
        self.cycles_writer = csv.DictWriter(self.cycles_file, fieldnames=CYCLE_COLUMNS)
        self.matched_writer = csv.DictWriter(self.matched_file, fieldnames=MATCH_COLUMNS)
        self.cycles_writer.writeheader()
        self.matched_writer.writeheader()
        self.cloud = {}
        self.distance = {}
        self.controller_first = {}
        self.emitted = set()
        self.counts = {'cloud': 0, 'distance': 0, 'controller': 0, 'matched': 0, 'invalid_clock': 0}
        self.max_pending = max(100, int(self.get_parameter('max_pending_frames').value))
        self.create_subscription(Int64MultiArray, '/final18_latency/cloud_stage',
                                 self.on_cloud, 100)
        self.create_subscription(Int64MultiArray, '/final18_latency/distance_stage',
                                 self.on_distance, 100)
        self.create_subscription(Int64MultiArray, '/final18_latency/controller_stage',
                                 self.on_controller, 200)
        self.create_timer(10.0, self.report)
        self.get_logger().info(f'Controller timing CSV: {self.cycles_path}')
        self.get_logger().info(f'Matched camera-to-command CSV: {self.matched_path}')

    def on_cloud(self, msg):
        data = list(msg.data)
        if len(data) != 4 or data[0] <= 0:
            return
        stamp = int(data[0])
        self.counts['cloud'] += 1
        self.cloud[stamp] = data
        self.try_match(stamp)
        self.prune()

    def on_distance(self, msg):
        data = list(msg.data)
        if len(data) != 5 or data[0] <= 0:
            return
        stamp = int(data[0])
        self.counts['distance'] += 1
        self.distance[stamp] = data
        self.try_match(stamp)
        self.prune()

    def on_controller(self, msg):
        data = list(msg.data)
        if len(data) != 9:
            return
        stamp, command_ns, total_ns, fk_ns, diag_ns, filter_ns, active, carrying, status = map(int, data)
        self.counts['controller'] += 1
        self.cycles_writer.writerow(dict(zip(CYCLE_COLUMNS, [
            stamp, command_ns, ms(total_ns), ms(fk_ns), ms(diag_ns),
            ms(filter_ns) if filter_ns >= 0 else '', active, carrying, status,
        ])))
        if stamp <= 0 or stamp in self.emitted:
            return
        if stamp not in self.controller_first:
            self.controller_first[stamp] = data
        self.try_match(stamp)
        self.prune()

    def try_match(self, stamp):
        if (stamp in self.emitted or stamp not in self.cloud
                or stamp not in self.distance or stamp not in self.controller_first):
            return
        c = self.cloud[stamp]
        d = self.distance[stamp]
        k = self.controller_first[stamp]
        t0, t_cloud, t_distance, t_command = int(stamp), int(c[1]), int(d[1]), int(k[1])
        # This catches misconfigured clocks/device timestamps (ROS stamp
        # cannot be compared to a different device's unsynchronized clock).
        if not (0 <= t_cloud - t0 <= 10_000_000_000
                and 0 <= t_distance - t_cloud <= 10_000_000_000
                and 0 <= t_command - t_distance <= 10_000_000_000):
            self.counts['invalid_clock'] += 1
            self.get_logger().warning(
                f'Unusable stage stamps for source {stamp}: '
                f'cloud={t_cloud-t0} ns, distance={t_distance-t_cloud} ns, '
                f'command={t_command-t_distance} ns'
            )
            self.emitted.add(stamp)
            return
        row = dict(zip(MATCH_COLUMNS, [
            stamp, ms(t_cloud-t0), ms(t_distance-t_cloud),
            ms(t_command-t_distance), ms(t_command-t0),
            ms(c[2]), ms(d[3]), ms(d[2]),
            ms(k[2]), ms(k[3]), ms(k[4]),
            ms(k[5]) if k[5] >= 0 else '',
            int(d[4]), int(k[6]), int(k[7]), int(k[8]), int(c[3]),
        ]))
        self.matched_writer.writerow(row)
        self.counts['matched'] += 1
        self.emitted.add(stamp)
        self.cloud.pop(stamp, None)
        self.distance.pop(stamp, None)
        self.controller_first.pop(stamp, None)

    def prune(self):
        # Only for a long-running experiment; telemetry must not grow forever.
        if max(len(self.cloud), len(self.distance), len(self.controller_first)) < self.max_pending:
            return
        # Match order may differ, keep the newest source times.
        all_stamps = sorted(set(self.cloud) | set(self.distance) | set(self.controller_first))
        expired = all_stamps[:max(1, len(all_stamps) - self.max_pending // 2)]
        for stamp in expired:
            self.cloud.pop(stamp, None)
            self.distance.pop(stamp, None)
            self.controller_first.pop(stamp, None)
        if len(self.emitted) > self.max_pending * 5:
            self.emitted = set(sorted(self.emitted)[-self.max_pending * 2:])

    def report(self):
        self.cycles_file.flush()
        self.matched_file.flush()
        self.get_logger().info(
            'Final18 timing samples: '
            + ', '.join(f'{k}={v}' for k, v in self.counts.items())
        )

    def close(self):
        for handle in (self.cycles_file, self.matched_file):
            if not handle.closed:
                handle.flush()
                handle.close()


def main(args=None):
    rclpy.init(args=args)
    node = Final18LatencyRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
