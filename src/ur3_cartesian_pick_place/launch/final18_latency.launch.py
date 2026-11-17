#!/usr/bin/env python3
"""One-command headless dual-camera + FINAL 18-sphere controller latency test.

Starts the ORIGINAL point_cloud.launch.py (camera1 -> camera2 -> TF -> YOLO),
passive final18 latency recorder, final human_robot_distance, and only after
pipeline readiness the ORIGINAL pick_place_original_cbf_controller.

DO NOT run simultaneously with point_cloud.launch.py, pick_place_human_cbf,
or another velocity-command controller: duplicate controllers are dangerous.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription,
    LogError, LogInfo, RegisterEventHandler, TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ur3_human_cbf.deployment import (
    default_engine, load_camera_setup, camera_serial_argument,
)



def generate_launch_description():
    camera_setup = load_camera_setup()
    human_share = get_package_share_directory('ur3_human_cbf')
    pp_share = get_package_share_directory('ur3_cartesian_pick_place')
    sphere_config = LaunchConfiguration('sphere_config')
    distance_config = LaunchConfiguration('distance_config')
    controller_config = LaunchConfiguration('controller_config')

    # Reuse the original, camera-calibrated multi-camera launch rather than
    # duplicating any RealSense/TF/YOLO nodes or changing their parameters.
    point_cloud = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(human_share, 'launch', 'point_cloud.launch.py')),
        launch_arguments={
            'camera1_serial': LaunchConfiguration('camera1_serial'),
            'camera2_serial': LaunchConfiguration('camera2_serial'),
            'yolo_engine': LaunchConfiguration('yolo_engine'),
            'yolo_device': LaunchConfiguration('yolo_device'),
            'yolo_imgsz': LaunchConfiguration('yolo_imgsz'),
            'mask_erode': LaunchConfiguration('mask_erode'),
            'point_step': LaunchConfiguration('point_step'),
            'voxel_size': LaunchConfiguration('voxel_size'),
            'region_depth_threshold': LaunchConfiguration('region_depth_threshold'),
            'region_max_depth_diff': LaunchConfiguration('region_max_depth_diff'),
            'view_img': 'false',  # NEVER display camera GUI in this launch.
        }.items(),
    )

    recorder = Node(
        package='ur3_cartesian_pick_place',
        executable='final18_latency_recorder',
        name='final18_latency_recorder',
        output='screen',
    )

    distance = Node(
        package='ur3_human_cbf',
        executable='human_robot_distance',
        name='human_robot_distance',
        output='screen',
        parameters=[distance_config, {'collision_sphere_config': sphere_config}],
    )

    readiness = Node(
        package='ur3_cartesian_pick_place',
        executable='final18_bringup_gate',
        name='final18_bringup_gate',
        output='screen',
        parameters=[{
            'timeout_sec': ParameterValue(LaunchConfiguration('ready_timeout_sec'), value_type=float),
            'require_human_detection': ParameterValue(
                LaunchConfiguration('require_human_detection'), value_type=bool
            ),
        }],
    )

    # EXACT original controller, params, and 15+3 sphere YAML from
    # pick_place_human_cbf.launch.py. No independent latency controller.
    controller = Node(
        package='ur3_cartesian_pick_place',
        executable='pick_place_original_cbf_controller',
        name='ur3_pick_place_old_avoidance_cbf_controller',
        output='screen',
        parameters=[controller_config, {'collision_sphere_config': sphere_config}],
    )

    def start_controller_after_readiness(event, context):
        if event.returncode == 0:
            return [
                LogInfo(msg='FINAL18 READY: starting original pick/place CBF controller.'),
                controller,
            ]
        return [
            LogError(msg='FINAL18 NOT READY: controller will not be started. '
                         'Inspect camera, TensorRT engine, joint states, and distance node.'),
            EmitEvent(event=Shutdown(reason='Final18 startup readiness check failed')),
        ]

    return LaunchDescription([
        DeclareLaunchArgument('controller_config',
                              default_value=os.path.join(pp_share, 'config', 'pick_place_human_cbf_params.yaml'),
                              description='Controller YAML (gripper IP, A/B targets, safety parameters).'),
        DeclareLaunchArgument('distance_config',
                              default_value=os.path.join(human_share, 'config', 'human_robot_distance.yaml')),
        DeclareLaunchArgument('sphere_config',
                              default_value=os.path.join(pp_share, 'config', 'ur3_collision_spheres.yaml')),
        DeclareLaunchArgument('camera1_serial', default_value=camera_serial_argument(camera_setup, "camera1")),
        DeclareLaunchArgument('camera2_serial', default_value=camera_serial_argument(camera_setup, "camera2")),
        DeclareLaunchArgument('yolo_engine', default_value=default_engine()),
        DeclareLaunchArgument('yolo_device', default_value='0'),
        DeclareLaunchArgument('yolo_imgsz', default_value='416'),
        DeclareLaunchArgument('mask_erode', default_value='3'),
        DeclareLaunchArgument('point_step', default_value='3'),
        DeclareLaunchArgument('voxel_size', default_value='0.05'),
        DeclareLaunchArgument('region_depth_threshold', default_value='0.08'),
        DeclareLaunchArgument('region_max_depth_diff', default_value='0.55'),
        DeclareLaunchArgument('ready_timeout_sec', default_value='120.0',
                              description='Max seconds to wait for camera/joint/cloud readiness.'),
        DeclareLaunchArgument('require_human_detection', default_value='false',
                              description='If true, wait for a real human distance calculation before motion.'),
        LogInfo(msg='FINAL18: headless camera bringup + original 18-sphere pick/place '
                    'and passive CSV latency recorder.'),
        recorder,
        point_cloud,  # Camera 1 t=0; Camera 2 t=5; TF t=10; YOLO t=20.
        TimerAction(period=23.0, actions=[distance]),
        TimerAction(period=24.0, actions=[readiness]),
        RegisterEventHandler(OnProcessExit(target_action=readiness,
                                           on_exit=start_controller_after_readiness)),
    ])
