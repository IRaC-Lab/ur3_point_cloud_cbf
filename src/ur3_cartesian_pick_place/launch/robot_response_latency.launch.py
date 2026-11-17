#!/usr/bin/env python3
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    args = [
        DeclareLaunchArgument('target_joint', default_value='shoulder_lift_joint'),
        DeclareLaunchArgument('step_speed_rad_s', default_value='0.02'),
        DeclareLaunchArgument('trials', default_value='50'),
        DeclareLaunchArgument('command_rate_hz', default_value='50.0'),
        DeclareLaunchArgument('initial_settle_s', default_value='2.0'),
        DeclareLaunchArgument('baseline_s', default_value='0.50'),
        DeclareLaunchArgument('step_hold_s', default_value='0.60'),
        DeclareLaunchArgument('post_stop_settle_s', default_value='0.50'),
        DeclareLaunchArgument('motion_timeout_s', default_value='0.50'),
        DeclareLaunchArgument('stop_timeout_s', default_value='0.50'),
        DeclareLaunchArgument('motion_threshold_rad_s', default_value='0.003'),
        DeclareLaunchArgument('stop_threshold_rad_s', default_value='0.003'),
        DeclareLaunchArgument('consecutive_samples', default_value='3'),
        DeclareLaunchArgument('max_position_drift_rad', default_value='0.08'),
        DeclareLaunchArgument('max_abs_actual_velocity_rad_s', default_value='0.15'),
    ]

    node = Node(
        package='ur3_cartesian_pick_place',
        executable='robot_response_latency',
        name='ur3_robot_response_latency',
        output='screen',
        parameters=[{
            'target_joint': LaunchConfiguration('target_joint'),
            'step_speed_rad_s': ParameterValue(LaunchConfiguration('step_speed_rad_s'), value_type=float),
            'trials': ParameterValue(LaunchConfiguration('trials'), value_type=int),
            'command_rate_hz': ParameterValue(LaunchConfiguration('command_rate_hz'), value_type=float),
            'initial_settle_s': ParameterValue(LaunchConfiguration('initial_settle_s'), value_type=float),
            'baseline_s': ParameterValue(LaunchConfiguration('baseline_s'), value_type=float),
            'step_hold_s': ParameterValue(LaunchConfiguration('step_hold_s'), value_type=float),
            'post_stop_settle_s': ParameterValue(LaunchConfiguration('post_stop_settle_s'), value_type=float),
            'motion_timeout_s': ParameterValue(LaunchConfiguration('motion_timeout_s'), value_type=float),
            'stop_timeout_s': ParameterValue(LaunchConfiguration('stop_timeout_s'), value_type=float),
            'motion_threshold_rad_s': ParameterValue(LaunchConfiguration('motion_threshold_rad_s'), value_type=float),
            'stop_threshold_rad_s': ParameterValue(LaunchConfiguration('stop_threshold_rad_s'), value_type=float),
            'consecutive_samples': ParameterValue(LaunchConfiguration('consecutive_samples'), value_type=int),
            'max_position_drift_rad': ParameterValue(LaunchConfiguration('max_position_drift_rad'), value_type=float),
            'max_abs_actual_velocity_rad_s': ParameterValue(LaunchConfiguration('max_abs_actual_velocity_rad_s'), value_type=float),
        }],
    )

    return LaunchDescription(args + [node])
