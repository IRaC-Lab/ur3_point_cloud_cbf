#!/usr/bin/env python3

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():

    # Package paths
    pp_share = get_package_share_directory('ur3_cartesian_pick_place')

    human_share = get_package_share_directory('ur3_human_cbf')

    # Parameter files
    pp_params = LaunchConfiguration('controller_config')

    distance_params = LaunchConfiguration('distance_config')

    # Both nodes use exactly the same installed YAML; edits to sphere names,
    # link indices, offsets, radii or groups cannot silently diverge.
    sphere_config = LaunchConfiguration('sphere_config')

    # Nodes
    return LaunchDescription([

        # Site-specific YAML overrides (no need to modify checked-in YAML).
        DeclareLaunchArgument('controller_config',
                              default_value=os.path.join(pp_share, 'config', 'pick_place_human_cbf_params.yaml')),
        DeclareLaunchArgument('distance_config',
                              default_value=os.path.join(human_share, 'config', 'human_robot_distance.yaml')),
        DeclareLaunchArgument('sphere_config',
                              default_value=os.path.join(pp_share, 'config', 'ur3_collision_spheres.yaml')),

        # Human Point Cloud -> nearest human point / velocity
        #
        # Input:
        #   /person_point_cloud_voxel_050mm
        #   /joint_states
        #
        # Output:
        #   /distance
        #   /obstacle_position
        #   /obstacle_velocity
        Node(
            package='ur3_human_cbf',
            executable='human_robot_distance',
            name='human_robot_distance',
            output='screen',
            parameters=[distance_params, { 'collision_sphere_config': sphere_config, }],
        ),

        # UR3 Pick & Place + CBF controller
        #
        # Input:
        #   /joint_states
        #   /obstacle_position
        #   /obstacle_velocity
        #
        # Output:
        #   /forward_velocity_controller/commands
        Node(
            package='ur3_cartesian_pick_place',
            executable='pick_place_original_cbf_controller',
            name='ur3_pick_place_old_avoidance_cbf_controller',
            output='screen',
            parameters=[pp_params, { 'collision_sphere_config': sphere_config, }],
        ),
    ])
