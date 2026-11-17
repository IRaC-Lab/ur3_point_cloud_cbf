#!/usr/bin/env python3
"""Republish already aligned RealSense depth images at 640x480.

Important:
- This node does NOT perform depth-to-color alignment.
- Alignment is already performed by realsense2_camera because the input topic is
  /aligned_depth_to_color/image_raw.
- INTER_NEAREST is used so depth values are not averaged during resize.
"""

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


class DepthResizeNode(Node):
    def __init__(self) -> None:
        super().__init__('depth_resize_node')
        self.bridge = CvBridge()

        self.images = {1: None, 2: None}
        self.headers = {1: None, 2: None}

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        for camera_id in (1, 2):
            self.create_subscription(
                Image,
                f'/camera/camera{camera_id}/aligned_depth_to_color/image_raw',
                lambda msg, cid=camera_id: self.depth_callback(cid, msg),
                qos,
            )

        self.pub1 = self.create_publisher(Image, '/resize_depth_image1', 10)
        self.pub2 = self.create_publisher(Image, '/resize_depth_image2', 10)
        self.pub_combined = self.create_publisher(Image, '/resize_multi_depth_image', 10)

        self.timer = self.create_timer(0.1, self.publish_images)
        self.get_logger().info('Republishing already-aligned depth images at 640x480')

    def depth_callback(self, camera_id: int, msg: Image) -> None:
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            if image.shape[:2] != (480, 640):
                image = cv2.resize(image, (640, 480), interpolation=cv2.INTER_NEAREST,)
            self.images[camera_id] = image
            self.headers[camera_id] = msg.header
        except Exception as exc:
            self.get_logger().error(f'camera{camera_id} depth conversion failed: {exc}')

    def publish_one(self, camera_id: int, publisher) -> None:
        image = self.images[camera_id]
        header = self.headers[camera_id]
        if image is None or header is None:
            return
        msg = self.bridge.cv2_to_imgmsg(image, encoding='passthrough')
        msg.header = header
        publisher.publish(msg)

    def publish_images(self) -> None:
        self.publish_one(1, self.pub1)
        self.publish_one(2, self.pub2)

        image1 = self.images[1]
        image2 = self.images[2]
        if image1 is None or image2 is None:
            return

        combined = cv2.hconcat([image1, image2])
        msg = self.bridge.cv2_to_imgmsg(combined, encoding='passthrough')
        if self.headers[1] is not None:
            msg.header.stamp = self.headers[1].stamp
        msg.header.frame_id = 'multi_depth_frame'
        self.pub_combined.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DepthResizeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
