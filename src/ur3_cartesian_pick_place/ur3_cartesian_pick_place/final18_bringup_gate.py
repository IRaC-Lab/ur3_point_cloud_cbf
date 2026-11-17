#!/usr/bin/env python3
"""One-shot readiness check before starting the ORIGINAL 18-sphere robot controller.

Wait for a *processed* two-camera frame from the existing point-cloud node,
recent /joint_states, and the original minimum-distance node's presence.
Optionally require a valid human distance calculation as well.

Exit 0: ready -> launch event starts original CBF controller.
Exit 2: timeout -> do NOT start robot controller.
This node never publishes velocity commands or interacts with the gripper.
"""
import sys
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Int64MultiArray


class Final18BringupGate(Node):
    def __init__(self):
        super().__init__('final18_bringup_gate')
        self.declare_parameter('timeout_sec', 120.0)
        self.declare_parameter('max_data_age_sec', 3.0)
        self.declare_parameter('require_human_detection', False)

        self.timeout_sec = max(1.0, float(self.get_parameter('timeout_sec').value))
        self.max_age = max(0.25, float(self.get_parameter('max_data_age_sec').value))
        self.require_human = bool(self.get_parameter('require_human_detection').value)
        self.last_cloud_time = None
        self.last_joint_time = None
        self.last_distance_time = None
        self.cloud_points = 0
        self.create_subscription(Int64MultiArray, '/final18_latency/cloud_stage',
                                 self.cloud_callback, 10)
        self.create_subscription(JointState, '/joint_states', self.joints_callback, 10)
        self.create_subscription(Int64MultiArray, '/final18_latency/distance_stage',
                                 self.distance_callback, 10)
        self.get_logger().info(
            'Waiting for dual-camera processing + /joint_states + '
            'human_robot_distance node. '
            f'require_human_detection={self.require_human}'
        )

    def cloud_callback(self, msg):
        # Only emitted after the existing worker has processed both cameras.
        if len(msg.data) == 4 and msg.data[0] > 0 and msg.data[1] > 0:
            self.last_cloud_time = time.monotonic()
            self.cloud_points = int(msg.data[3])

    def joints_callback(self, msg):
        if len(msg.name) >= 6 and len(msg.position) >= 6:
            self.last_joint_time = time.monotonic()

    def distance_callback(self, msg):
        # Only emitted when a sufficiently populated human cloud has been
        # accepted and a closest-point calculation has completed.
        if len(msg.data) == 5 and msg.data[0] > 0 and msg.data[1] > 0:
            self.last_distance_time = time.monotonic()

    def status(self):
        now = time.monotonic()
        missing = []
        if self.last_cloud_time is None or now - self.last_cloud_time > self.max_age:
            missing.append('processed dual-camera cloud')
        if self.last_joint_time is None or now - self.last_joint_time > self.max_age:
            missing.append('/joint_states (6 joints)')
        if not any(name == 'human_robot_distance'
                   for name, _namespace in self.get_node_names_and_namespaces()):
            missing.append('human_robot_distance node')
        if self.require_human and (
                self.last_distance_time is None
                or now - self.last_distance_time > self.max_age):
            missing.append('valid human distance calculation')
        return missing


def main(args=None):
    rclpy.init(args=args)
    node = Final18BringupGate()
    began = time.monotonic()
    last_report = began - 10.0
    exit_code = 2
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
            now = time.monotonic()
            missing = node.status()
            if not missing:
                node.get_logger().info(
                    'READY: dual-camera processing, robot joint feedback and '
                    'distance node available. Releasing original 18-sphere controller.'
                )
                exit_code = 0
                break
            if now - began >= node.timeout_sec:
                node.get_logger().error(
                    'TIMEOUT: robot controller was NOT started. Missing: '
                    + ', '.join(missing)
                )
                break
            if now - last_report >= 5.0:
                node.get_logger().info('Waiting: ' + ', '.join(missing))
                last_report = now
    except KeyboardInterrupt:
        exit_code = 2
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    sys.exit(exit_code)


if __name__ == '__main__':
    main()
