#!/usr/bin/env python3

"""
Human-only voxel PointCloud2 + detailed Processing FPS profiling.

Jetson / real-robot version.

Processing:
    Camera1/2 RGB + aligned depth
        -> YOLOv8 TensorRT segmentation
        -> depth region growing
        -> 3D XYZ
        -> TF transform
        -> workspace crop
        -> merge
        -> Open3D voxel downsampling
        -> PointCloud2 publish

FPS profiling:
    - Select Camera 1 or Camera 2 as the reference camera.
    - Ignore warm-up callbacks.
    - Measure total processing FPS.
    - Measure per-stage processing time.
    - OpenCV visualization is excluded from FPS timing.

The point-cloud output is the final voxel PointCloud2. Mask images and a
workspace marker are published separately.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import open3d as o3d
import rclpy

from cv_bridge import CvBridge
from geometry_msgs.msg import Point
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy,)
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from ultralytics import YOLO
from visualization_msgs.msg import Marker

import tf2_ros


# TensorRT engine path resolution (package-relative or YOLO_ENGINE).
from .deployment import default_engine


# Node

class PersonPointCloudNode(Node):

    def __init__(self, options: argparse.Namespace,) -> None:

        super().__init__("person_point_cloud_fps")

        self.options = options
        self.bridge = CvBridge()

        # TensorRT YOLO

        engine_path = Path(options.engine).expanduser()

        if engine_path.suffix.lower() != ".engine":

            raise ValueError(f"TensorRT engine required, " f"but received: {engine_path}")

        if not engine_path.is_file():

            raise FileNotFoundError(f"YOLO TensorRT engine not found: " f"{engine_path}")

        self.engine_path = str(engine_path.resolve())

        self.model = YOLO(self.engine_path, task="segment",)

        # Camera states

        self.camera_info: list[Optional[CameraInfo]] = [None, None,]

        self.camera_clouds = [self.empty_xyz(), self.empty_xyz(),]

        self.camera_cloud_times: list[Optional[float]] = [None, None,]

        self.latest_overlays = [None, None,]

        self.last_warning: dict[str, float,] = {}

        # FPS statistics

        self.processing_callback_count = 0

        self.processing_measured_frames = 0

        self.processing_total_time = 0.0

        self.processing_measurement_complete = False

        # Stage timing

        self.stage_names = [
            "cv_bridge",

            "yolo_wall",
            "yolo_preprocess",
            "yolo_inference",
            "yolo_postprocess",

            "mask_region",
            "mask_publish",

            "xyz",
            "tf",
            "workspace",

            "merge",
            "voxel",

            "pc2_convert",
            "ros_publish",
        ]

        self.stage_total = {name: 0.0 for name in self.stage_names}

        # QoS

        camera_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=options.queue_size,
        )

        cloud_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        marker_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Publishers

        self.voxel_pub = self.create_publisher(PointCloud2, options.voxel_cloud_topic, cloud_qos,)

        self.raw_mask_pubs = [
            self.create_publisher(Image, topic, 1,)
            for topic in options.raw_mask_topics
        ]

        self.mask_pubs = [self.create_publisher(Image, topic, 1,) for topic in options.mask_topics]

        # Workspace marker

        self.workspace_marker_pub = (
            self.create_publisher(Marker, options.workspace_marker_topic, marker_qos,)
        )

        self.workspace_marker_timer = (self.create_timer( 1.0, self.publish_workspace_marker, ))

        # TF2

        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration( seconds=5.0 ))

        self.tf_listener = (tf2_ros.TransformListener( self.tf_buffer, self, ))

        # Subscribers

        self.camera_info_subs = []
        self.color_subs = []
        self.depth_subs = []
        self.synchronizers = []

        for index in range(2):

            self.camera_info_subs.append(
                self.create_subscription(
                    CameraInfo,
                    options.camera_info_topics[index],
                    lambda msg, i=index:
                    self.camera_info_callback(i, msg,),
                    camera_qos,
                )
            )

            color_sub = Subscriber(
                self,
                Image,
                options.image_topics[index],
                qos_profile=camera_qos,
            )

            depth_sub = Subscriber(
                self,
                Image,
                options.depth_topics[index],
                qos_profile=camera_qos,
            )

            synchronizer = (
                ApproximateTimeSynchronizer(
                    [color_sub, depth_sub,],
                    queue_size=options.queue_size,
                    slop=options.sync_slop,
                )
            )

            synchronizer.registerCallback(
                lambda color, depth, i=index:
                self.image_callback(i, color, depth,)
            )

            self.color_subs.append(color_sub)

            self.depth_subs.append(depth_sub)

            self.synchronizers.append(synchronizer)

        # Start messages

        self.get_logger().info(f"TensorRT engine: " f"{self.engine_path}")

        self.get_logger().info(f"FPS reference camera: " f"Camera {options.fps_camera}")

        self.get_logger().info(
            f"Warmup: "
            f"{options.fps_warmup_frames}, "
            f"Measure: "
            f"{options.fps_measure_frames}"
        )

        self.get_logger().info(f"Point step: " f"{options.point_step}")

        self.get_logger().info(
            f"Voxel size: "
            f"{options.voxel_size:.3f} m "
            f"("
            f"{options.voxel_size * 1000.0:.0f} mm"
            f")"
        )

        self.get_logger().info("Voxel backend: Open3D " "(geometry.PointCloud.voxel_down_sample)")

        self.get_logger().info(
            f"Workspace: "
            f"x={options.workspace_min[0]}~"
            f"{options.workspace_max[0]}, "
            f"y={options.workspace_min[1]}~"
            f"{options.workspace_max[1]}, "
            f"z={options.workspace_min[2]}~"
            f"{options.workspace_max[2]}"
        )

    # Basic utility

    @staticmethod
    def empty_xyz() -> np.ndarray:

        return np.empty((0, 3), dtype=np.float32,)

    def warn_throttled(self, key: str, message: str, period: float = 2.0,) -> None:

        now = time.monotonic()

        if (now - self.last_warning.get( key, -1.0e9, ) >= period):

            self.get_logger().warning(message)

            self.last_warning[key] = now

    # CameraInfo

    def camera_info_callback(self, camera_index: int, msg: CameraInfo,) -> None:

        self.camera_info[camera_index] = msg

    # Depth conversion

    def depth_in_meters(self, image: np.ndarray,) -> np.ndarray:

        if image.ndim == 3:

            image = image[:, :, 0,]

        if np.issubdtype(image.dtype, np.integer,):

            return (image.astype( np.float32 ) * self.options.depth_scale)

        return image.astype(np.float32, copy=False,)

    # YOLO masks

    @staticmethod
    def instance_masks(result, shape, confidence: float,):

        height, width = shape[:2]

        if (result.boxes is None or result.masks is None or len(result.boxes) == 0):

            return []

        classes = (result.boxes.cls .detach() .cpu() .numpy() .astype( np.int32 ))

        confidences = (result.boxes.conf .detach() .cpu() .numpy())

        boxes = (result.boxes.xyxy .detach() .cpu() .numpy())

        selected = np.flatnonzero((classes == 0) & ( confidences >= confidence ))

        instances = []

        for item in selected:

            item = int(item)

            mask = (result.masks.data[item] .detach() .cpu() .numpy() > 0.5).astype(np.uint8)

            if mask.shape != (height, width,):

                mask = cv2.resize(mask, ( width, height, ), interpolation=cv2.INTER_NEAREST,)

            instances.append(( mask, boxes[item].astype( np.float32 ), ))

        return instances

    # Depth region growing

    def grow_depth_region(
        self,
        mask: np.ndarray,
        depth: np.ndarray,
        bbox: np.ndarray,
    ) -> np.ndarray:

        height, width = depth.shape

        mask_height, mask_width = mask.shape

        box = bbox.copy()

        if (mask_height, mask_width,) != (height, width,):

            box[[0, 2]] *= (width / float(mask_width))

            box[[1, 3]] *= (height / float(mask_height))

            mask = cv2.resize(mask, ( width, height, ), interpolation=cv2.INTER_NEAREST,)

        # Erosion

        if self.options.mask_erode > 0:

            size = (2 * self.options.mask_erode + 1)

            mask = cv2.erode(mask, np.ones( ( size, size, ), np.uint8, ), iterations=1,)

        # Valid depth

        valid = (
            (mask != 0)
            &
            np.isfinite(depth)
            &
            (depth >= self.options.min_depth)
            &
            (depth <= self.options.max_depth)
        )

        if not np.any(valid):

            return np.zeros_like(mask)

        # Torso seed

        x1, y1, x2, y2 = box

        bw = max(float( x2 - x1 ), 1.0,)

        bh = max(float( y2 - y1 ), 1.0,)

        sx1 = int(np.clip( x1 + self.options.seed_x_min * bw, 0, width - 1, ))

        sx2 = int(np.clip( x1 + self.options.seed_x_max * bw, sx1 + 1, width, ))

        sy1 = int(np.clip( y1 + self.options.seed_y_min * bh, 0, height - 1, ))

        sy2 = int(np.clip( y1 + self.options.seed_y_max * bh, sy1 + 1, height, ))

        torso_valid = valid[sy1:sy2, sx1:sx2,]

        torso_y, torso_x = (np.nonzero( torso_valid ))

        if torso_x.size == 0:

            candidate_y, candidate_x = (np.nonzero( valid ))

        else:

            candidate_x = (torso_x + sx1)

            candidate_y = (torso_y + sy1)

        candidate_depths = depth[candidate_y, candidate_x,]

        seed_depth = float(np.median( candidate_depths ))

        seed_index = int(np.argmin( np.abs( candidate_depths - seed_depth ) ))

        seed = (int( candidate_x[ seed_index ] ), int( candidate_y[ seed_index ] ),)

        # Flood fill

        flood_mask = np.ones(( height + 2, width + 2, ), dtype=np.uint8,)

        flood_mask[1:-1, 1:-1,] = (~valid).astype(np.uint8)

        fill_value = 2

        flags = (4 | cv2.FLOODFILL_MASK_ONLY | ( fill_value << 8 ))

        try:

            cv2.floodFill(
                depth.copy(),
                flood_mask,
                seed,
                0.0,
                loDiff=self.options.region_depth_threshold,
                upDiff=self.options.region_depth_threshold,
                flags=flags,
            )

            grown = (flood_mask[ 1:-1, 1:-1, ] == fill_value)

            grown &= (np.abs( depth - seed_depth ) <= self.options.region_max_depth_diff)

        except cv2.error:

            grown = (valid & ( np.abs( depth - seed_depth ) <= self.options.region_max_depth_diff ))

        if (np.count_nonzero( grown ) < self.options.min_region_pixels):

            grown = (valid & ( np.abs( depth - seed_depth ) <= self.options.region_max_depth_diff ))

        return grown.astype(np.uint8)

    # Build masks

    def build_masks(self, result, color_shape, depth: np.ndarray,):

        raw = np.zeros(color_shape[:2], dtype=np.uint8,)

        filtered = np.zeros(depth.shape, dtype=np.uint8,)

        instances = (self.instance_masks( result, color_shape, self.options.conf_thres, ))

        for mask, box in instances:

            raw[mask != 0] = 1

            grown = (self.grow_depth_region( mask, depth, box, ))

            filtered[grown != 0] = 1

        return (raw, filtered, len(instances),)

    # Intrinsics

    def scaled_intrinsics(self, camera_index: int, width: int, height: int,):

        info = self.camera_info[camera_index]

        if (info is None or info.k[0] <= 0.0 or info.k[4] <= 0.0):

            return None

        info_width = (int(info.width) or width)

        info_height = (int(info.height) or height)

        scale_x = (width / float(info_width))

        scale_y = (height / float(info_height))

        return (
            float(info.k[0])
            * scale_x,

            float(info.k[4])
            * scale_y,

            float(info.k[2])
            * scale_x,

            float(info.k[5])
            * scale_y,
        )

    # Mask -> XYZ

    def mask_to_xyz(self, camera_index: int, mask: np.ndarray, depth: np.ndarray,) -> np.ndarray:

        height, width = (depth.shape)

        intrinsics = (self.scaled_intrinsics( camera_index, width, height, ))

        if intrinsics is None:

            self.warn_throttled(
                f"info{camera_index}",
                (f"Waiting for camera" f"{camera_index + 1} " "aligned-depth CameraInfo"),
            )

            return (self.empty_xyz())

        step = (self.options.point_step)

        sampled_v, sampled_u = (np.nonzero( mask[ ::step, ::step, ] != 0 ))

        u = (sampled_u * step)

        v = (sampled_v * step)

        if u.size == 0:

            return (self.empty_xyz())

        z = depth[v, u,]

        valid = (np.isfinite(z) & (z >= self.options.min_depth) & (z <= self.options.max_depth))

        u = (u[ valid ] .astype( np.float32 ))

        v = (v[ valid ] .astype( np.float32 ))

        z = (z[ valid ] .astype( np.float32 ))

        if z.size == 0:

            return (self.empty_xyz())

        fx, fy, cx, cy = (intrinsics)

        x = ((u - cx) * z / fx)

        y = ((v - cy) * z / fy)

        return np.column_stack(( x, y, z, )).astype(np.float32, copy=False,)

    # Quaternion -> rotation matrix

    @staticmethod
    def quaternion_matrix(x: float, y: float, z: float, w: float,) -> np.ndarray:

        norm = (x * x + y * y + z * z + w * w)

        if norm < 1.0e-12:

            return np.eye(3, dtype=np.float32,)

        scale = (2.0 / norm)

        return np.asarray(
            [
                [
                    1.0
                    - scale
                    * (y * y + z * z),

                    scale
                    * (x * y - z * w),

                    scale
                    * (x * z + y * w),
                ],

                [
                    scale
                    * (x * y + z * w),

                    1.0
                    - scale
                    * (x * x + z * z),

                    scale
                    * (y * z - x * w),
                ],

                [
                    scale
                    * (x * z - y * w),

                    scale
                    * (y * z + x * w),

                    1.0
                    - scale
                    * (x * x + y * y),
                ],
            ],
            dtype=np.float32,
        )

    # TF transform

    def transform_to_output(
        self,
        xyz: np.ndarray,
        source_frame: str,
        stamp,
    ) -> Optional[np.ndarray]:

        if xyz.size == 0:

            return xyz

        if not source_frame:

            self.warn_throttled("empty_frame", "Depth image has an empty frame_id",)

            return None

        if (source_frame == self.options.output_frame):

            return xyz

        try:

            transform = (
                self.tf_buffer
                .lookup_transform(
                    self.options.output_frame,
                    source_frame,
                    Time.from_msg(stamp),
                    timeout=Duration(seconds=self.options.tf_timeout),
                )
            )

        except tf2_ros.TransformException as exc:

            self.warn_throttled(
                f"tf{source_frame}",
                (
                    f"TF unavailable "
                    f"({source_frame} -> "
                    f"{self.options.output_frame}): "
                    f"{exc}"
                ),
            )

            return None

        q = (transform .transform .rotation)

        rotation = (self.quaternion_matrix( q.x, q.y, q.z, q.w, ))

        t = (transform .transform .translation)

        translation = np.asarray([ t.x, t.y, t.z, ], dtype=np.float32,)

        return (xyz @ rotation.T + translation).astype(np.float32, copy=False,)

    # Workspace crop

    def crop_workspace(self, xyz: np.ndarray,) -> np.ndarray:

        if (xyz.size == 0 or not self.options.workspace_crop):

            return xyz

        lower = np.asarray(self.options.workspace_min, dtype=np.float32,)

        upper = np.asarray(self.options.workspace_max, dtype=np.float32,)

        keep = np.all(( (xyz >= lower) & (xyz <= upper) ), axis=1,)

        return xyz[keep]

    # Workspace marker

    def publish_workspace_marker(self,) -> None:

        marker = Marker()

        marker.header.frame_id = (self.options.output_frame)

        marker.header.stamp = (self.get_clock() .now() .to_msg())

        marker.ns = ("workspace_crop")

        marker.id = 0

        if not self.options.workspace_crop:

            marker.action = (Marker.DELETE)

            self.workspace_marker_pub.publish(marker)

            return

        lower = np.asarray(self.options.workspace_min, dtype=np.float32,)

        upper = np.asarray(self.options.workspace_max, dtype=np.float32,)

        corners = [
            (lower[0], lower[1], lower[2]),
            (upper[0], lower[1], lower[2]),
            (upper[0], upper[1], lower[2]),
            (lower[0], upper[1], lower[2]),

            (lower[0], lower[1], upper[2]),
            (upper[0], lower[1], upper[2]),
            (upper[0], upper[1], upper[2]),
            (lower[0], upper[1], upper[2]),
        ]

        edges = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),

            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),

            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ]

        marker.type = (Marker.LINE_LIST)

        marker.action = (Marker.ADD)

        marker.pose.orientation.w = 1.0

        marker.scale.x = 0.01

        marker.color.r = 0.1
        marker.color.g = 1.0
        marker.color.b = 0.1
        marker.color.a = 1.0

        for start, end in edges:

            marker.points.append(
                Point(
                    x=float(corners[start][0]),
                    y=float(corners[start][1]),
                    z=float(corners[start][2]),
                )
            )

            marker.points.append(
                Point(x=float(corners[end][0]), y=float(corners[end][1]), z=float(corners[end][2]),)
            )

        self.workspace_marker_pub.publish(marker)

    # Open3D voxel downsampling

    @staticmethod
    def voxel_downsample(xyz: np.ndarray, voxel_size: float,) -> np.ndarray:

        if xyz.size == 0:

            return xyz

        # NumPy -> Open3D
        cloud = (o3d.geometry.PointCloud())

        cloud.points = (o3d.utility.Vector3dVector( np.asarray( xyz, dtype=np.float64, ) ))

        # Open3D voxel downsampling
        voxel_cloud = (cloud.voxel_down_sample( voxel_size=float( voxel_size ) ))

        # Open3D -> NumPy
        result = np.asarray(voxel_cloud.points)

        if result.size == 0:

            return np.empty((0, 3), dtype=np.float32,)

        return result.astype(np.float32, copy=False,)

    # PointCloud2

    @staticmethod
    def make_cloud(stamp, frame_id: str, xyz: np.ndarray,) -> PointCloud2:

        header = Header(stamp=stamp, frame_id=frame_id,)

        return (point_cloud2 .create_cloud_xyz32( header, xyz.tolist(), ))

    # Mask publish

    def publish_mask(self, publisher, mask: np.ndarray, header,) -> None:

        message = (self.bridge .cv2_to_imgmsg( ( mask * 255 ).astype( np.uint8 ), "mono8", ))

        message.header = (header)

        publisher.publish(message)

    # Merge -> Open3D Voxel -> PointCloud2 -> Publish

    def publish_clouds(self, stamp,):

        timing = {"merge": 0.0, "voxel": 0.0, "pc2_convert": 0.0, "ros_publish": 0.0,}

        # Merge

        t = time.perf_counter()

        now = time.monotonic()

        parts = [
            cloud
            for cloud, updated
            in zip(self.camera_clouds, self.camera_cloud_times,)
            if (updated is not None and now - updated <= self.options.cloud_hold_time)
        ]

        if parts:

            combined = (np.vstack( parts ) .astype( np.float32, copy=False, ))

        else:

            combined = (self.empty_xyz())

        timing["merge"] = (time.perf_counter() - t)

        # Open3D voxel downsampling

        t = time.perf_counter()

        voxel = (self.voxel_downsample( combined, self.options.voxel_size, ))

        timing["voxel"] = (time.perf_counter() - t)

        # PointCloud2 conversion

        t = time.perf_counter()

        voxel_msg = (self.make_cloud( stamp, self.options.output_frame, voxel, ))

        timing["pc2_convert"] = (time.perf_counter() - t)

        # ROS publish

        t = time.perf_counter()

        self.voxel_pub.publish(voxel_msg)

        timing["ros_publish"] = (time.perf_counter() - t)

        return timing

    # Combined camera view

    def update_combined_view(
        self,
        camera_index: int,
        color: np.ndarray,
        filtered_mask: np.ndarray,
        person_count: int,
    ) -> None:

        overlay = (color.copy())

        display_mask = (filtered_mask)

        if (display_mask.shape != color.shape[:2]):

            display_mask = cv2.resize(
                display_mask,
                (color.shape[1], color.shape[0],),
                interpolation=cv2.INTER_NEAREST,
            )

        human_pixels = (display_mask != 0)

        overlay[human_pixels] = (0.45 * overlay[ human_pixels ] + np.asarray( [ 0, 255, 0, ] ) * 0.55).astype(np.uint8)

        cv2.putText(
            overlay,
            (
                f"Camera {camera_index + 1} "
                f"people={person_count} "
                f"points="
                f"{len(self.camera_clouds[camera_index])}"
            ),
            (12, 28,),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0,),
            2,
        )

        self.latest_overlays[camera_index] = overlay

        if (self.latest_overlays[0] is None or self.latest_overlays[1] is None):

            return

        cam1 = self.latest_overlays[0]
        cam2 = self.latest_overlays[1]

        target_height = min(cam1.shape[0], cam2.shape[0],)

        if cam1.shape[0] != target_height:

            scale = (target_height / float( cam1.shape[0] ))

            new_width = int(cam1.shape[1] * scale)

            cam1 = cv2.resize(cam1, ( new_width, target_height, ), interpolation=cv2.INTER_LINEAR,)

        if cam2.shape[0] != target_height:

            scale = (target_height / float( cam2.shape[0] ))

            new_width = int(cam2.shape[1] * scale)

            cam2 = cv2.resize(cam2, ( new_width, target_height, ), interpolation=cv2.INTER_LINEAR,)

        combined_view = np.hstack(( cam1, cam2, ))

        cv2.imshow("Camera 1 | Camera 2", combined_view,)

        cv2.waitKey(1)

    # Main callback

    def image_callback(self, camera_index: int, color_msg: Image, depth_msg: Image,) -> None:

        fps_camera_index = (self.options.fps_camera - 1)

        measure_this_callback = (camera_index == fps_camera_index)

        stage = {name: 0.0 for name in self.stage_names}

        if measure_this_callback:

            total_start = (time.perf_counter())

        try:

            # 1. cv_bridge

            t = time.perf_counter()

            color = (self.bridge .imgmsg_to_cv2( color_msg, desired_encoding="bgr8", ))

            depth = (
                self.depth_in_meters(
                    np.asarray(
                        self.bridge
                        .imgmsg_to_cv2(depth_msg, desired_encoding="passthrough",)
                    )
                )
            )

            if measure_this_callback:

                stage["cv_bridge"] = (time.perf_counter() - t)

            # 2. YOLO

            t = time.perf_counter()

            result = (
                self.model.predict(
                    source=color,
                    imgsz=self.options.imgsz,
                    conf=self.options.conf_thres,
                    iou=self.options.iou_thres,
                    max_det=self.options.max_det,
                    classes=[0],
                    device=self.options.device,
                    retina_masks=True,
                    verbose=False,
                )[0]
            )

            if measure_this_callback:

                stage["yolo_wall"] = (time.perf_counter() - t)

                speed = (result.speed if result.speed is not None else {})

                stage["yolo_preprocess"] = (float( speed.get( "preprocess", 0.0, ) ) / 1000.0)

                stage["yolo_inference"] = (float( speed.get( "inference", 0.0, ) ) / 1000.0)

                stage["yolo_postprocess"] = (float( speed.get( "postprocess", 0.0, ) ) / 1000.0)

            # 3. Mask + Region Growing

            t = time.perf_counter()

            (raw_mask, filtered_mask, person_count,) = (self.build_masks( result, color.shape, depth, ))

            if measure_this_callback:

                stage["mask_region"] = (time.perf_counter() - t)

            # 4. Mask publish

            t = time.perf_counter()

            self.publish_mask(self.raw_mask_pubs[ camera_index ], raw_mask, color_msg.header,)

            self.publish_mask(self.mask_pubs[ camera_index ], filtered_mask, depth_msg.header,)

            if measure_this_callback:

                stage["mask_publish"] = (time.perf_counter() - t)

            # 5. Depth -> XYZ

            t = time.perf_counter()

            xyz_camera = (self.mask_to_xyz( camera_index, filtered_mask, depth, ))

            if measure_this_callback:

                stage["xyz"] = (time.perf_counter() - t)

            # 6. TF transform

            t = time.perf_counter()

            xyz_output = (
                self.transform_to_output(
                    xyz_camera,
                    depth_msg.header.frame_id,
                    depth_msg.header.stamp,
                )
            )

            if measure_this_callback:

                stage["tf"] = (time.perf_counter() - t)

            if xyz_output is None:

                return

            # 7. Workspace crop

            t = time.perf_counter()

            self.camera_clouds[camera_index] = (self.crop_workspace( xyz_output ))

            self.camera_cloud_times[camera_index] = (time.monotonic())

            if measure_this_callback:

                stage["workspace"] = (time.perf_counter() - t)

            # 8. Merge
            # 9. Open3D voxel
            # 10. PointCloud2
            # 11. ROS publish

            cloud_timing = (self.publish_clouds( depth_msg.header.stamp ))

            if measure_this_callback:

                stage["merge"] = (cloud_timing[ "merge" ])

                stage["voxel"] = (cloud_timing[ "voxel" ])

                stage["pc2_convert"] = (cloud_timing[ "pc2_convert" ])

                stage["ros_publish"] = (cloud_timing[ "ros_publish" ])

                # Total Processing Time

                processing_elapsed = (time.perf_counter() - total_start)

                self.processing_callback_count += 1

                # Warmup 이후 측정

                if (
                    self.processing_callback_count
                    >
                    self.options.fps_warmup_frames
                    and
                    not self.processing_measurement_complete
                ):

                    self.processing_measured_frames += 1

                    self.processing_total_time += (processing_elapsed)

                    for name in self.stage_names:

                        self.stage_total[name] += (stage[ name ])

                    # Progress

                    if (self.processing_measured_frames % 50 == 0):

                        current_fps = (self.processing_measured_frames / self.processing_total_time)

                        self.get_logger().info(
                            f"Camera "
                            f"{self.options.fps_camera}: "
                            f"{self.processing_measured_frames}/"
                            f"{self.options.fps_measure_frames} "
                            f"| Processing FPS="
                            f"{current_fps:.2f}"
                        )

                    # Complete

                    if (self.processing_measured_frames >= self.options.fps_measure_frames):

                        self.processing_measurement_complete = (True)

                        self.get_logger().info("FPS profiling complete.")

                        rclpy.shutdown()

                        return

            # Preview
            #
            # FPS 측정에서 제외

            if self.options.view_img:

                self.update_combined_view(camera_index, color, filtered_mask, person_count,)

        except Exception as exc:

            self.get_logger().error(
                f"camera"
                f"{camera_index + 1} "
                f"processing failed: "
                f"{exc}"
            )

    # Final summary

    def print_processing_summary(self,) -> None:

        print("\n" + "=" * 76)

        print(
            f"[Camera "
            f"{self.options.fps_camera} "
            f"Processing FPS + "
            f"Stage Timing Summary]"
        )

        print("=" * 76)

        print(f"Point Step       : " f"{self.options.point_step}")

        print(
            f"Voxel Size       : "
            f"{self.options.voxel_size:.3f} m "
            f"("
            f"{self.options.voxel_size * 1000.0:.0f} mm"
            f")"
        )

        print("Voxel Backend    : " "Open3D")

        print(f"Warmup callbacks : " f"{self.options.fps_warmup_frames}")

        print(f"Measured frames  : " f"{self.processing_measured_frames}")

        if (self.processing_measured_frames == 0):

            print("No measured frames.")

            print("=" * 76)

            return

        frames = (self.processing_measured_frames)

        average_total = (self.processing_total_time / frames)

        processing_fps = (frames / self.processing_total_time)

        print()

        print(f"Average Total Processing : " f"{average_total * 1000.0:.2f} ms")

        print(f"Processing FPS           : " f"{processing_fps:.2f}")

        print()

        print("[Stage Average]")

        print("-" * 76)

        def avg_ms(name,):

            return (self.stage_total[ name ] / frames * 1000.0)

        print(f"cv_bridge               : " f"{avg_ms('cv_bridge'):8.2f} ms")

        print(f"YOLO total (wall)       : " f"{avg_ms('yolo_wall'):8.2f} ms")

        print(f"  - preprocess          : " f"{avg_ms('yolo_preprocess'):8.2f} ms")

        print(f"  - inference           : " f"{avg_ms('yolo_inference'):8.2f} ms")

        print(f"  - postprocess         : " f"{avg_ms('yolo_postprocess'):8.2f} ms")

        print(f"Mask + Region Growing   : " f"{avg_ms('mask_region'):8.2f} ms")

        print(f"Mask ROS Publish        : " f"{avg_ms('mask_publish'):8.2f} ms")

        print(f"Depth -> XYZ            : " f"{avg_ms('xyz'):8.2f} ms")

        print(f"TF Transform            : " f"{avg_ms('tf'):8.2f} ms")

        print(f"Workspace Crop          : " f"{avg_ms('workspace'):8.2f} ms")

        print(f"Cloud Merge             : " f"{avg_ms('merge'):8.2f} ms")

        print(
            f"Voxel Downsampling      : "
            f"{avg_ms('voxel'):8.2f} ms "
            f"(Open3D, conversion included)"
        )

        print()

        print("[PointCloud2 Detail]")

        print(f"PointCloud2 Convert     : " f"{avg_ms('pc2_convert'):8.2f} ms")

        print(f"ROS publish() call      : " f"{avg_ms('ros_publish'):8.2f} ms")

        print("-" * 76)

        print(
            "NOTE 1: YOLO preprocess/inference/postprocess are "
            "internal components of YOLO total."
        )

        print("Do NOT add YOLO total and its internal times together.")

        print(
            "NOTE 2: Open3D Voxel Downsampling includes "
            "NumPy -> Open3D conversion, "
            "voxel_down_sample(), and "
            "Open3D -> NumPy conversion."
        )

        print("NOTE 3: PointCloud2 Convert includes " "xyz.tolist() and create_cloud_xyz32().")

        print(
            "NOTE 4: ROS publish() measures the rclpy publish call, "
            "not DDS/network delivery latency."
        )

        print("NOTE 5: OpenCV preview is excluded " "from Processing FPS.")

        print("=" * 76)


# Arguments

def parse_options(args=None,):

    parser = argparse.ArgumentParser(
        description=("Jetson dual-RealSense human voxel " "point cloud + Open3D FPS profiler")
    )

    # TensorRT

    parser.add_argument("--engine", default=default_engine(),)

    # RGB topics

    parser.add_argument("--image-topic1", default="/camera/camera1/color/image_raw",)

    parser.add_argument("--image-topic2", default="/camera/camera2/color/image_raw",)

    # Depth topics

    parser.add_argument(
        "--depth-topic1",
        default=("/camera/camera1/" "aligned_depth_to_color/" "image_raw"),
    )

    parser.add_argument(
        "--depth-topic2",
        default=("/camera/camera2/" "aligned_depth_to_color/" "image_raw"),
    )

    # CameraInfo

    parser.add_argument(
        "--camera-info-topic1",
        default=("/camera/camera1/" "aligned_depth_to_color/" "camera_info"),
    )

    parser.add_argument(
        "--camera-info-topic2",
        default=("/camera/camera2/" "aligned_depth_to_color/" "camera_info"),
    )

    # PointCloud

    parser.add_argument("--voxel-cloud-topic", default="/person_point_cloud_voxel_050mm",)

    parser.add_argument(
        "--voxel-size",
        "--voxel-sizes",
        dest="voxel_size",
        type=float,
        default=0.05,
    )

    parser.add_argument("--workspace-marker-topic", default="/workspace_crop_marker",)

    parser.add_argument("--output-frame", default="base_link",)

    # YOLO

    parser.add_argument("--imgsz", type=int, default=640,)

    parser.add_argument("--conf", "--conf-thres", dest="conf_thres", type=float, default=0.70,)

    parser.add_argument("--iou-thres", type=float, default=0.45,)

    parser.add_argument("--max-det", type=int, default=20,)

    parser.add_argument("--device", default="0",)

    # Depth

    parser.add_argument("--depth-scale", type=float, default=0.001,)

    parser.add_argument("--min-depth", type=float, default=0.20,)

    parser.add_argument("--max-depth", type=float, default=4.0,)

    parser.add_argument("--point-step", type=int, default=3,)

    # Mask / Region Growing

    parser.add_argument("--mask-erode", type=int, default=3,)

    parser.add_argument("--region-depth-threshold", type=float, default=0.13,)

    parser.add_argument("--region-max-depth-diff", type=float, default=1.0,)

    parser.add_argument("--min-region-pixels", type=int, default=30,)

    parser.add_argument("--seed-x-min", type=float, default=0.30,)

    parser.add_argument("--seed-x-max", type=float, default=0.70,)

    parser.add_argument("--seed-y-min", type=float, default=0.25,)

    parser.add_argument("--seed-y-max", type=float, default=0.60,)

    # Workspace

    parser.add_argument("--workspace-crop", action="store_true", default=True,)

    parser.add_argument("--no-workspace-crop", action="store_false", dest="workspace_crop",)

    parser.add_argument("--workspace-min", nargs=3, type=float, default=[ -1.2, -2.0, -0.2, ],)

    parser.add_argument("--workspace-max", nargs=3, type=float, default=[ 1.2, 0.2, 1.5, ],)

    # ROS

    parser.add_argument("--queue-size", type=int, default=10,)

    parser.add_argument("--sync-slop", type=float, default=0.02,)

    parser.add_argument("--tf-timeout", type=float, default=0.08,)

    parser.add_argument("--cloud-hold-time", type=float, default=0.25,)

    # FPS

    parser.add_argument("--fps-camera", type=int, choices=[ 1, 2, ], default=1,)

    parser.add_argument("--fps-warmup-frames", type=int, default=30,)

    parser.add_argument("--fps-measure-frames", type=int, default=500,)

    # View

    parser.add_argument("--view-img", action="store_true", dest="view_img",)

    parser.add_argument("--no-view-img", action="store_false", dest="view_img",)

    parser.set_defaults(view_img=False)

    # Parse

    options, ros_args = (parser.parse_known_args( args ))

    options.image_topics = [options.image_topic1, options.image_topic2,]

    options.depth_topics = [options.depth_topic1, options.depth_topic2,]

    options.camera_info_topics = [options.camera_info_topic1, options.camera_info_topic2,]

    options.raw_mask_topics = ["/person_mask_raw/camera1", "/person_mask_raw/camera2",]

    options.mask_topics = ["/person_mask/camera1", "/person_mask/camera2",]

    # Validation

    if options.point_step < 1:

        parser.error("--point-step must be >= 1")

    if options.voxel_size <= 0.0:

        parser.error("--voxel-size must be positive")

    if options.mask_erode < 0:

        parser.error("--mask-erode must be >= 0")

    if options.sync_slop < 0.0:

        parser.error("--sync-slop must be >= 0")

    if (options.region_depth_threshold < 0.0 or options.region_max_depth_diff < 0.0):

        parser.error("region depth thresholds must be >= 0")

    if (options.min_depth < 0.0 or options.max_depth <= options.min_depth):

        parser.error("depth limits must satisfy " "0 <= min-depth < max-depth")

    if options.fps_warmup_frames < 0:

        parser.error("--fps-warmup-frames must be >= 0")

    if options.fps_measure_frames < 1:

        parser.error("--fps-measure-frames must be >= 1")

    if np.any(np.asarray( options.workspace_min ) >= np.asarray( options.workspace_max )):

        parser.error("every workspace-min value " "must be smaller than workspace-max")

    return (options, ros_args,)


# Main

def main(args=None,) -> None:

    options, ros_args = (parse_options( args ))

    rclpy.init(args=ros_args)

    node = (PersonPointCloudNode( options ))

    try:

        rclpy.spin(node)

    except (KeyboardInterrupt, ExternalShutdownException,):

        pass

    finally:

        node.print_processing_summary()

        node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()

        cv2.destroyAllWindows()


if __name__ == "__main__":

    main(sys.argv[1:])
