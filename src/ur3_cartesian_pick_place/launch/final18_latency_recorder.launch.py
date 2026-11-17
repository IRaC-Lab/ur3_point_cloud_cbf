#!/usr/bin/env python3
"""ONLY launch the passive telemetry recorder (not the robot controller)."""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='ur3_cartesian_pick_place',
            executable='final18_latency_recorder',
            name='final18_latency_recorder',
            output='screen',
        ),
    ])
