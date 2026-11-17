#!/usr/bin/env python3

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, TimerAction,)
from launch.substitutions import (LaunchConfiguration, PythonExpression,)
from launch.launch_description_sources import (PythonLaunchDescriptionSource,)
from launch_ros.actions import Node


from ur3_human_cbf.deployment import (
    default_engine, load_camera_setup, camera_serial_argument, camera_tf_arguments,
)


# Launch

def generate_launch_description():

    # Use one central, calibrated camera configuration for all launch modes.
    camera_setup = load_camera_setup()

    # Launch Configurations

    camera1_serial = LaunchConfiguration('camera1_serial')

    camera2_serial = LaunchConfiguration('camera2_serial')

    # YOLO

    yolo_engine = LaunchConfiguration('yolo_engine')

    yolo_device = LaunchConfiguration('yolo_device')

    yolo_imgsz = LaunchConfiguration('yolo_imgsz')

    # Mask

    mask_erode = LaunchConfiguration('mask_erode')

    # Point Cloud

    point_step = LaunchConfiguration('point_step')

    voxel_size = LaunchConfiguration('voxel_size')

    # SRG

    region_depth_threshold = LaunchConfiguration('region_depth_threshold')

    region_max_depth_diff = LaunchConfiguration('region_max_depth_diff')

    # FPS

    fps_camera = LaunchConfiguration('fps_camera')

    fps_warmup_frames = LaunchConfiguration('fps_warmup_frames')

    fps_measure_frames = LaunchConfiguration('fps_measure_frames')

    # Visualization

    view_img = LaunchConfiguration('view_img')

    # RealSense launch path

    realsense_launch_path = os.path.join(
        get_package_share_directory('realsense2_camera'),
        'launch',
        'rs_launch.py',
    )

    # RealSense Camera 1

    camera1 = IncludeLaunchDescription(

        PythonLaunchDescriptionSource(realsense_launch_path),

        launch_arguments={

            'camera_name':
                'camera1',

            'serial_no':
                camera1_serial,

            'align_depth.enable':
                'true',

            # Static TF를 직접 사용
            'publish_tf':
                'false',

        }.items(),
    )

    # RealSense Camera 2

    camera2 = IncludeLaunchDescription(

        PythonLaunchDescriptionSource(realsense_launch_path),

        launch_arguments={

            'camera_name':
                'camera2',

            'serial_no':
                camera2_serial,

            'align_depth.enable':
                'true',

            # Static TF를 직접 사용
            'publish_tf':
                'false',

        }.items(),
    )

    # Camera 1 Static TF

    camera1_static_tf = Node(

        package='tf2_ros',

        executable='static_transform_publisher',

        name='camera1_static_tf_publisher',

        arguments=camera_tf_arguments(camera_setup, "camera1"),

        output='screen',
    )

    # Camera 2 Static TF

    camera2_static_tf = Node(

        package='tf2_ros',

        executable='static_transform_publisher',

        name='camera2_static_tf_publisher',

        arguments=camera_tf_arguments(camera_setup, "camera2"),

        output='screen',
    )

    # view_img

    view_img_option = PythonExpression(
        ["'--view-img' if '", view_img, "'.lower() == 'true' " "else '--no-view-img'"]
    )

    # Person Point Cloud FPS Node

    person_cloud_fps = Node(

        package='ur3_human_cbf',

        # 기존:
        # executable='point_cloud'
        #
        # 변경:
        # FPS 측정용 point_cloud_fps.py 실행

        executable='point_cloud_fps',

        name='person_point_cloud_fps',

        output='screen',

        arguments=[

            # YOLO TensorRT

            '--engine',
            yolo_engine,

            '--device',
            yolo_device,

            '--imgsz',
            yolo_imgsz,

            # Coordinate frame

            '--output-frame',
            'base',

            # YOLO

            '--conf',
            '0.7',

            # Mask erosion

            '--mask-erode',
            mask_erode,

            # Depth

            '--max-depth',
            '4.0',

            # RGB + Depth synchronization

            '--sync-slop',
            '0.02',

            # Point sampling

            '--point-step',
            point_step,

            # Voxel downsampling

            '--voxel-size',
            voxel_size,

            # Depth Region Growing

            '--region-depth-threshold',
            region_depth_threshold,

            '--region-max-depth-diff',
            region_max_depth_diff,

            # FPS measurement

            '--fps-camera',
            fps_camera,

            '--fps-warmup-frames',
            fps_warmup_frames,

            '--fps-measure-frames',
            fps_measure_frames,

            # Image visualization

            view_img_option,
        ],

        emulate_tty=True,
    )

    # Launch Description

    return LaunchDescription(
        [

            # Camera serial

            DeclareLaunchArgument(

                'camera1_serial',

                default_value=camera_serial_argument(camera_setup, "camera1"),

                description=('RealSense camera1 ' 'serial number'),
            ),

            DeclareLaunchArgument(

                'camera2_serial',

                default_value=camera_serial_argument(camera_setup, "camera2"),

                description=('RealSense camera2 ' 'serial number'),
            ),

            # YOLO TensorRT engine

            DeclareLaunchArgument(

                'yolo_engine',

                default_value=(default_engine()),

                description=('YOLOv8 segmentation ' 'TensorRT engine path'),
            ),

            DeclareLaunchArgument(

                'yolo_device',

                default_value='0',

                description=('Ultralytics device: ' '0 = Jetson CUDA, ' 'cpu = CPU'),
            ),

            DeclareLaunchArgument(

                'yolo_imgsz',

                default_value='416',

                description=('YOLO TensorRT ' 'inference image size'),
            ),

            # Mask erosion

            DeclareLaunchArgument(

                'mask_erode',

                default_value='3',

                description=(
                    'YOLO segmentation mask '
                    'erosion radius. '
                    'Use 0 to disable erosion.'
                ),
            ),

            # Point Step

            DeclareLaunchArgument(

                'point_step',

                default_value='3',

                description=('Point cloud sampling step. ' 'Larger value reduces ' 'point count.'),
            ),

            # Voxel Size

            DeclareLaunchArgument(

                'voxel_size',

                default_value='0.05',

                description=('Voxel grid size in meters. ' 'Example: 0.05 = 50 mm'),
            ),

            # SRG: local depth threshold

            DeclareLaunchArgument(

                'region_depth_threshold',

                default_value='0.08',

                description=(
                    'SRG local depth difference threshold '
                    'in meters. '
                    'Smaller value makes region growing '
                    'more restrictive.'
                ),
            ),

            # SRG: max seed depth difference

            DeclareLaunchArgument(

                'region_max_depth_diff',

                default_value='0.55',

                description=(
                    'Maximum allowed depth difference '
                    'from the seed depth in meters. '
                    'Smaller value suppresses '
                    'farther points.'
                ),
            ),

            # FPS Reference Camera

            DeclareLaunchArgument(

                'fps_camera',

                default_value='1',

                description=('Camera used for FPS measurement. ' '1 = Camera 1, ' '2 = Camera 2'),
            ),

            # FPS Warmup Frames

            DeclareLaunchArgument(

                'fps_warmup_frames',

                default_value='30',

                description=(
                    'Number of reference-camera callbacks '
                    'discarded before FPS measurement'
                ),
            ),

            # FPS Measure Frames

            DeclareLaunchArgument(

                'fps_measure_frames',

                default_value='500',

                description=('Number of reference-camera callbacks ' 'used for FPS measurement'),
            ),

            # View Image

            DeclareLaunchArgument(

                'view_img',

                default_value='false',

                description=('Show YOLO visualization ' 'windows: true or false'),
            ),

            # Start Camera 1 immediately

            camera1,

            # Start Camera 2 after 5 sec

            TimerAction(period=5.0,  actions=[ camera2 ],),

            # Static TF after cameras start

            TimerAction(period=10.0,  actions=[ camera1_static_tf, camera2_static_tf, ],),

            # Point Cloud FPS processing

            TimerAction(period=20.0,  actions=[ person_cloud_fps ],),
        ]
    )
