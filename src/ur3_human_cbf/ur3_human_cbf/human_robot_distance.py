#!/usr/bin/env python3
"""Measure human-cloud distance to YAML-configured robot and payload spheres.

Sphere geometry is loaded from the same YAML used by the live CBF controller.

The nearest human surface point is still computed for minimum-distance
diagnostics.  For the CBF obstacle interface, a local human-cloud region around
that closest point is selected and converted to a softmin-weighted representative
position.  The same local region is also published as PointCloud2 so a controller
can later consume all local points directly.

The nearest-distance timer measures only the following algorithm; separate
telemetry also records the whole accepted-cloud callback:
    nearest_distance(points, spheres)

The nearest-distance timer excludes:
    - PointCloud2 -> NumPy conversion
    - TF transformation
    - robot sphere position calculation
    - EE distance calculation
    - human velocity calculation
    - ROS publishing
    - RViz marker generation
    - logging
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import time
import yaml
from ament_index_python.packages import get_package_share_directory
from typing import Optional

import numpy as np
import rclpy

from geometry_msgs.msg import PointStamped, Vector3Stamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import JointState, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Bool, Float32, Float32MultiArray, Header, Int64MultiArray
from visualization_msgs.msg import Marker, MarkerArray

import tf2_ros


# One Euro Filter

class LowPassFilter:
    """Simple first-order low-pass filter used by the One Euro Filter."""

    def __init__(self) -> None:
        self.initialized = False
        self.value = 0.0

    def reset(self) -> None:
        self.initialized = False
        self.value = 0.0

    def filter(self, value: float, alpha: float,) -> float:
        value = float(value)
        alpha = float(np.clip(alpha, 0.0, 1.0))

        if not self.initialized:
            self.value = value
            self.initialized = True
            return value

        self.value = (alpha * value + (1.0 - alpha) * self.value)
        return self.value


class OneEuroFilter:
    """Adaptive low-pass filter for one scalar signal.

    min_cutoff:
        Baseline cutoff frequency [Hz]. Lower -> smoother but more lag.

    beta:
        Increases cutoff when the signal moves quickly.
        Higher -> faster response during fast motion.

    d_cutoff:
        Cutoff frequency [Hz] for the derivative estimate.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.5, d_cutoff: float = 1.0,) -> None:
        self.min_cutoff = max(float(min_cutoff), 1.0e-6)
        self.beta = max(float(beta), 0.0)
        self.d_cutoff = max(float(d_cutoff), 1.0e-6)

        self.signal_filter = LowPassFilter()
        self.derivative_filter = LowPassFilter()

        self.previous_raw: Optional[float] = None
        self.previous_time_s: Optional[float] = None

    @staticmethod
    def alpha(cutoff_hz: float, dt: float,) -> float:
        cutoff_hz = max(float(cutoff_hz), 1.0e-6)
        dt = max(float(dt), 1.0e-6)

        tau = 1.0 / (2.0 * np.pi * cutoff_hz)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self.signal_filter.reset()
        self.derivative_filter.reset()
        self.previous_raw = None
        self.previous_time_s = None

    def filter(self, value: float, time_s: float,) -> float:
        value = float(value)
        time_s = float(time_s)

        if (self.previous_raw is None or self.previous_time_s is None):
            self.previous_raw = value
            self.previous_time_s = time_s

            # Initialize both filters without introducing startup lag.
            self.derivative_filter.filter(0.0, 1.0)
            return self.signal_filter.filter(value, 1.0)

        dt = time_s - self.previous_time_s

        # Invalid or non-increasing timestamps can occur if a camera message
        # is replayed or timestamped unexpectedly.  Do not create an
        # artificial derivative spike in that case.
        if dt <= 1.0e-6:
            self.previous_raw = value
            self.previous_time_s = time_s
            return self.signal_filter.value

        raw_derivative = (value - self.previous_raw) / dt

        derivative_alpha = self.alpha(self.d_cutoff, dt,)

        filtered_derivative = (self.derivative_filter.filter( raw_derivative, derivative_alpha, ))

        adaptive_cutoff = (self.min_cutoff + self.beta * abs(filtered_derivative))

        signal_alpha = self.alpha(adaptive_cutoff, dt,)

        filtered_value = (self.signal_filter.filter( value, signal_alpha, ))

        self.previous_raw = value
        self.previous_time_s = time_s

        return filtered_value


# UR3 joint names

UR_JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)


# Data classes

@dataclass(frozen=True)
class SphereSpec:
    name: str
    link_index: int
    radius: float
    group: str = 'robot'
    fraction: float = 1.0
    local_offset: Optional[tuple[float, float, float]] = None


@dataclass
class RobotSphere:
    name: str
    center: np.ndarray
    radius: float


@dataclass
class DistanceResult:
    sphere_index: int
    sphere_name: str
    signed_distance: float
    human_point: np.ndarray
    robot_point: np.ndarray


# UR3 kinematics

class UR3Kinematics:
    """Lightweight UR3 forward kinematics matching the CBF controller model."""

    def __init__(self, sphere_specs: list[SphereSpec]) -> None:
        self.sphere_specs = tuple(sphere_specs)

        self.a = np.asarray([ 0.0, -0.24365, -0.21325, 0.0, 0.0, 0.0, ])

        self.d = np.asarray([ 0.1519, 0.0, 0.0, 0.11235, 0.08535, 0.0819, ])

        self.alpha = np.asarray([ np.pi / 2.0, 0.0, 0.0, np.pi / 2.0, -np.pi / 2.0, 0.0, ])

        # ROS URDF base_link has its x/y axes reversed
        # from this standard-DH model.
        self.base_from_dh = np.diag([ -1.0, -1.0, 1.0, ])

    @staticmethod
    def dh(a: float, alpha: float, d: float, theta: float,) -> np.ndarray:

        c = np.cos(theta)
        s = np.sin(theta)

        ca = np.cos(alpha)
        sa = np.sin(alpha)

        return np.asarray(
            [
                [c, -s * ca, s * sa, a * c,],
                [s, c * ca, -c * sa, a * s,],
                [0.0, sa, ca, d,],
                [0.0, 0.0, 0.0, 1.0,],
            ]
        )

    def robot_spheres(
        self,
        q: np.ndarray,
        carrying_object: bool = False,
    ) -> tuple[list[RobotSphere], np.ndarray]:

        transform = np.eye(4)

        frames = [transform.copy()]

        for index in range(6):

            transform = (
                transform
                @ self.dh(self.a[index], self.alpha[index], self.d[index], q[index],)
            )

            frames.append(transform.copy())

        # Local link-frame point -> ROS base_link coordinates
        #
        # link_index follows the same indexing used by the CBF sphere
        # configuration: 1..6 correspond to frames[1]..frames[6].
        # local_offset is expressed in the corresponding link/DH frame.

        def local_point(link_index: int, local_offset: tuple[float, float, float],) -> np.ndarray:

            if not 0 <= link_index < len(frames):
                raise ValueError(
                    f"Invalid link_index={link_index}; "
                    f"expected 0..{len(frames) - 1}"
                )

            local_homogeneous = np.asarray(
                [local_offset[0], local_offset[1], local_offset[2], 1.0,],
                dtype=float,
            )

            point_dh = (frames[link_index] @ local_homogeneous)[:3]

            return (self.base_from_dh @ point_dh)

        # YAML is shared with the controller; no hardcoded sphere names,
        # link offsets, radii, or sphere count are maintained here.
        spheres = []
        for spec in self.sphere_specs:
            if spec.group == 'carried_object' and not carrying_object:
                continue
            if spec.local_offset is not None:
                point = local_point(spec.link_index, spec.local_offset)
            else:
                p0 = frames[spec.link_index - 1][:3, 3]
                p1 = frames[spec.link_index][:3, 3]
                point = self.base_from_dh @ (p0 + spec.fraction * (p1 - p0))
            spheres.append(RobotSphere( name=spec.name, center=point, radius=spec.radius, ))

        # Keep the previous EE diagnostic reference point at +85 mm along
        # link-6 local z.  This point is used only for /distance_ee and does
        # not affect the YAML-configured minimum-distance calculation.
        tool_point = local_point(6, (0.0, 0.0, 0.085),)

        return (spheres, tool_point,)


# Human - robot minimum distance node

class HumanRobotDistanceNode(Node):

    def __init__(self) -> None:

        super().__init__("human_robot_distance")

        # Parameters

        self.declare_parameter("cloud_topic", "/person_point_cloud_voxel_050mm",)

        self.declare_parameter("joint_topic", "/joint_states",)

        self.declare_parameter("base_frame", "base_link",)
        self.declare_parameter('collision_sphere_config', 'ur3_collision_spheres.yaml')
        self.declare_parameter('carried_object_topic', '/carried_object_active')

        self.declare_parameter("minimum_cloud_points", 10,)

        self.declare_parameter("max_cloud_age", 0.50,)

        self.declare_parameter("max_human_speed", 2.0,)

        self.declare_parameter("velocity_alpha", 0.25,)

        # Radius of the local human-cloud region used to estimate
        # obstacle velocity around the current closest human point.
        self.declare_parameter("local_velocity_radius", 0.10,)

        # If the radius search contains too few points, use the nearest
        # N human-cloud points around the current closest point.
        self.declare_parameter("minimum_local_velocity_points", 7,)

        # Local region used for the CBF obstacle position.  With the current
        # voxel_size=0.05 m and point_step=3.  The current default is
        # 0.07 m; tune this parameter experimentally for the final setup.
        self.declare_parameter("local_cbf_radius", 0.07,)

        # If the configured local radius contains too few sparse voxel points, fall back to
        # the nearest N points so the local representation does not collapse
        # back to a single point.
        self.declare_parameter("minimum_local_cbf_points", 1,)

        # Bound computation / message size when the local region is dense.
        self.declare_parameter("maximum_local_cbf_points", 10,)

        # Softmin-style weighting strength [1/m].  Larger values place more
        # weight on points closer to the active robot collision sphere.
        self.declare_parameter("local_cbf_softmin_beta", 20.0,)

        self.declare_parameter("local_cbf_cloud_topic", "/obstacle_local_cloud",)

        # Filtered speeds smaller than this value are treated as noise.
        self.declare_parameter("velocity_deadband", 0.02,)

        # One Euro Filter applied independently to the x/y/z coordinates
        # of the local CBF representative before publishing /obstacle_position.
        self.declare_parameter("position_filter_min_cutoff", 1.0,)

        self.declare_parameter("position_filter_beta", 0.5,)

        self.declare_parameter("position_filter_d_cutoff", 1.0,)

        self.declare_parameter("enable_distance_scaling", False,)

        self.declare_parameter("stop_distance", 0.30,)

        self.declare_parameter("slow_distance", 1.00,)

        self.declare_parameter("move_when_no_detection", True,)

        self.declare_parameter("marker_topic", "/human_robot_distance_markers",)

        # Read parameters

        self.cloud_topic = str(self.get_parameter( "cloud_topic" ).value)

        self.base_frame = str(self.get_parameter( "base_frame" ).value)

        self.minimum_cloud_points = int(self.get_parameter( "minimum_cloud_points" ).value)

        self.max_cloud_age = float(self.get_parameter( "max_cloud_age" ).value)

        self.max_human_speed = float(self.get_parameter( "max_human_speed" ).value)

        self.velocity_alpha = float(self.get_parameter( "velocity_alpha" ).value)

        self.local_velocity_radius = float(self.get_parameter( "local_velocity_radius" ).value)

        self.minimum_local_velocity_points = max(
            1,
            int(self.get_parameter( "minimum_local_velocity_points" ).value),
        )

        self.local_cbf_radius = max(1.0e-6, float(self.get_parameter( "local_cbf_radius" ).value),)

        self.minimum_local_cbf_points = max(
            1,
            int(self.get_parameter( "minimum_local_cbf_points" ).value),
        )

        self.maximum_local_cbf_points = max(
            self.minimum_local_cbf_points,
            int(self.get_parameter( "maximum_local_cbf_points" ).value),
        )

        self.local_cbf_softmin_beta = max(
            1.0e-6,
            float(self.get_parameter( "local_cbf_softmin_beta" ).value),
        )

        self.local_cbf_cloud_topic = str(self.get_parameter( "local_cbf_cloud_topic" ).value)

        self.velocity_deadband = max(0.0, float( self.get_parameter( "velocity_deadband" ).value ),)

        self.position_filter_min_cutoff = max(
            1.0e-6,
            float(self.get_parameter( "position_filter_min_cutoff" ).value),
        )

        self.position_filter_beta = max(
            0.0,
            float(self.get_parameter( "position_filter_beta" ).value),
        )

        self.position_filter_d_cutoff = max(
            1.0e-6,
            float(self.get_parameter( "position_filter_d_cutoff" ).value),
        )

        self.enable_distance_scaling = bool(self.get_parameter( "enable_distance_scaling" ).value)

        self.stop_distance = float(self.get_parameter( "stop_distance" ).value)

        self.slow_distance = float(self.get_parameter( "slow_distance" ).value)

        self.move_when_no_detection = bool(self.get_parameter( "move_when_no_detection" ).value)

        # Kinematics

        self.sphere_specs = self.load_sphere_specs(
            str(self.get_parameter('collision_sphere_config').value)
        )
        self.kinematics = UR3Kinematics(self.sphere_specs)
        self.carrying_object = False
        carrying_qos = QoSProfile(depth=1)
        carrying_qos.reliability = ReliabilityPolicy.RELIABLE
        carrying_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.create_subscription(
            Bool,
            str(self.get_parameter('carried_object_topic').value),
            self.carrying_callback,
            carrying_qos,
        )

        # Runtime states

        self.q: Optional[np.ndarray] = None

        self.last_cloud_arrival: Optional[Time] = None

        self.previous_local_position: Optional[np.ndarray] = None

        self.previous_local_stamp: Optional[Time] = None

        self.filtered_velocity = np.zeros(3, dtype=float,)

        # Independent One Euro filters for local CBF representative x/y/z.
        self.position_filters = [
            OneEuroFilter(
                min_cutoff=self.position_filter_min_cutoff,
                beta=self.position_filter_beta,
                d_cutoff=self.position_filter_d_cutoff,
            )
            for _ in range(3)
        ]

        self.last_log_time = 0.0

        self.last_warning: dict[str, float,] = {}

        # Minimum-distance algorithm timing
        #
        # ONLY nearest_distance(points, spheres) is measured.

        self.min_distance_time_sum_ns = 0
        self.min_distance_time_count = 0
        self.min_distance_time_max_ns = 0

        self.current_min_distance_time_ms = 0.0
        self.average_min_distance_time_ms = 0.0

        # QoS

        cloud_qos = QoSProfile(
            reliability=
            ReliabilityPolicy.RELIABLE,
            history=
            HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Subscribers

        self.create_subscription(PointCloud2, self.cloud_topic, self.cloud_callback, cloud_qos,)

        self.create_subscription(
            JointState,
            str(self.get_parameter( "joint_topic" ).value),
            self.joint_callback,
            20,
        )

        # Distance publishers

        self.distance_pub = (self.create_publisher( Float32, "/distance", 10, ))

        self.distance_base_pub = (self.create_publisher( Float32, "/distance_base", 10, ))

        self.distance_ee_pub = (self.create_publisher( Float32, "/distance_ee", 10, ))

        self.signed_distance_pub = (
            self.create_publisher(Float32, "/human_robot_signed_distance", 10,)
        )

        self.scaling_pub = (self.create_publisher( Float32, "/scaling_factor", 10, ))

        # Closest-point publishers

        self.closest_human_pub = (self.create_publisher(PointStamped, "/closest_human_point", 10,))

        self.closest_robot_pub = (self.create_publisher(PointStamped, "/closest_robot_point", 10,))

        self.obstacle_position_pub = (
            self.create_publisher(PointStamped, "/obstacle_position", 10,)
        )

        # Local human points around the current closest point.  This topic is
        # provided for a true multi-point / softmin CBF controller.
        self.local_cbf_cloud_pub = (
            self.create_publisher(PointCloud2, self.local_cbf_cloud_topic, cloud_qos,)
        )

        self.obstacle_velocity_pub = (
            self.create_publisher(Vector3Stamped, "/obstacle_velocity", 10,)
        )

        self.closest_human_base_pub = (
            self.create_publisher(Float32MultiArray, "/human_position_base_closest", 10,)
        )

        self.closest_human_ee_pub = (
            self.create_publisher(Float32MultiArray, "/human_position_ee_closest", 10,)
        )

        # Timing publishers

        self.min_distance_time_pub = (
            self.create_publisher(Float32, "/minimum_distance_processing_time_ms", 10,)
        )
        # Passive timing: [cloud_source_stamp_ns, publish_ros_ns,
        #                  nearest_distance_perf_ns, total_callback_perf_ns,
        #                  active_sphere_count].
        self.final_latency_distance_pub = self.create_publisher(
            Int64MultiArray, '/final18_latency/distance_stage', 10
        )

        self.min_distance_average_time_pub = (
            self.create_publisher(Float32, "/minimum_distance_average_processing_time_ms", 10,)
        )

        # Marker publisher

        self.marker_pub = (
            self.create_publisher(MarkerArray, str(self.get_parameter( "marker_topic" ).value), 10,)
        )

        # TF2

        self.tf_buffer = (tf2_ros.Buffer( cache_time=Duration( seconds=5.0 ) ))

        self.tf_listener = (tf2_ros.TransformListener( self.tf_buffer, self, ))

        # Watchdog

        self.watchdog = (self.create_timer( 0.1, self.watchdog_callback, ))

        # Start log

        self.get_logger().info(
            f"Point-cloud minimum-distance node started: "
            f"{self.cloud_topic}; "
            f"robot model={len(self.sphere_specs)} YAML CBF spheres "
            f"(carried object conditional), "
            f"frame={self.base_frame}"
        )

        self.get_logger().info(
            "Minimum-distance processing-time measurement enabled: "
            "ONLY nearest_distance(points, spheres) is timed."
        )

        self.get_logger().info(
            "Obstacle velocity mode: closest-point local region; "
            f"radius={self.local_velocity_radius:.3f} m, "
            f"minimum_points={self.minimum_local_velocity_points}, "
            f"alpha={self.velocity_alpha:.3f}, "
            f"deadband={self.velocity_deadband:.3f} m/s"
        )

        self.get_logger().info(
            "CBF local-region mode: "
            f"radius={self.local_cbf_radius:.3f} m, "
            f"minimum_points={self.minimum_local_cbf_points}, "
            f"maximum_points={self.maximum_local_cbf_points}, "
            f"softmin_beta={self.local_cbf_softmin_beta:.1f} 1/m, "
            f"cloud_topic={self.local_cbf_cloud_topic}"
        )

        self.get_logger().info(
            "Obstacle position One Euro Filter: "
            f"min_cutoff={self.position_filter_min_cutoff:.3f} Hz, "
            f"beta={self.position_filter_beta:.3f}, "
            f"d_cutoff={self.position_filter_d_cutoff:.3f} Hz"
        )

    @staticmethod
    def load_sphere_specs(config_file: str) -> list[SphereSpec]:
        path = str(config_file).strip()
        if not os.path.isabs(path):
            path = os.path.join(
                get_package_share_directory('ur3_cartesian_pick_place'),
                'config', path,
            )
        with open(path, 'r', encoding='utf-8') as stream:
            data = yaml.safe_load(stream) or {}
        entries = data.get('collision_spheres')
        if not isinstance(entries, list) or not entries:
            raise ValueError(f'No collision_spheres in {path}')
        result = []
        names = set()
        for idx, item in enumerate(entries):
            if not isinstance(item, dict):
                raise ValueError(f'collision_spheres[{idx}] must be a mapping')
            if not bool(item.get('enabled', True)):
                continue
            name = str(item.get('name', f'sphere_{idx:02d}'))
            if name in names:
                raise ValueError(f'duplicate sphere: {name}')
            names.add(name)
            link_index = int(item['link_index'])
            radius = float(item['radius'])
            group = str(item.get('group', 'robot'))
            if not 1 <= link_index <= 6 or radius <= 0:
                raise ValueError(f'{name}: invalid link index / radius')
            if group not in ('robot', 'carried_object'):
                raise ValueError(f'{name}: invalid group {group}')
            raw_offset = item.get('local_offset')
            if raw_offset is None:
                local_offset = None
            else:
                if len(raw_offset) != 3:
                    raise ValueError(f'{name}: local_offset must have length 3')
                local_offset = tuple(float(x) for x in raw_offset)
            fraction = float(item.get('fraction', 1.0))
            if not 0 <= fraction <= 1:
                raise ValueError(f'{name}: fraction must be in [0,1]')
            result.append(SphereSpec(name=name, link_index=link_index,
                        radius=radius, group=group, fraction=fraction,
                        local_offset=local_offset))
        if not result:
            raise ValueError(f'All collision spheres disabled in {path}')
        return result

    def carrying_callback(self, msg: Bool) -> None:
        # Transient-local status is republished every 20 ms by controller.
        self.carrying_object = bool(msg.data)

    # Warning

    def warn_throttled(self, key: str, message: str, period: float = 2.0,) -> None:

        now = time.monotonic()

        if (now - self.last_warning.get( key, -1.0e9, ) >= period):

            self.get_logger().warning(message)

            self.last_warning[key] = now

    # Joint states

    def joint_callback(self, msg: JointState,) -> None:

        positions = dict(zip( msg.name, msg.position, ))

        if not all(name in positions for name in UR_JOINT_NAMES):

            self.warn_throttled(
                "joint_names",
                ("JointState does not contain " "all six UR joint names"),
            )

            return

        self.q = np.asarray([ positions[name] for name in UR_JOINT_NAMES ], dtype=float,)

    # PointCloud2 -> NumPy

    @staticmethod
    def cloud_to_numpy(msg: PointCloud2,) -> np.ndarray:

        values = (point_cloud2.read_points( msg, field_names=( "x", "y", "z", ), skip_nans=True, ))

        if isinstance(values, np.ndarray,):

            if values.dtype.names:

                xyz = np.column_stack([ values[name] for name in ( "x", "y", "z", ) ])

            else:

                xyz = np.asarray(values)

        else:

            xyz = np.asarray(list(values), dtype=np.float32,)

        if xyz.size == 0:

            return np.empty((0, 3), dtype=np.float32,)

        xyz = np.asarray(xyz, dtype=np.float32,).reshape(-1, 3,)

        return xyz[np.all( np.isfinite(xyz), axis=1, )]

    # Quaternion -> rotation matrix

    @staticmethod
    def quaternion_matrix(x: float, y: float, z: float, w: float,) -> np.ndarray:

        norm = (x * x + y * y + z * z + w * w)

        if norm < 1.0e-12:

            return np.eye(3)

        scale = 2.0 / norm

        return np.asarray(
            [
                [1.0 - scale * (y * y + z * z), scale * (x * y - z * w), scale * (x * z + y * w),],
                [scale * (x * y + z * w), 1.0 - scale * (x * x + z * z), scale * (y * z - x * w),],
                [scale * (x * z - y * w), scale * (y * z + x * w), 1.0 - scale * (x * x + y * y),],
            ]
        )

    # Cloud TF transform

    def transform_cloud(self, xyz: np.ndarray, msg: PointCloud2,) -> Optional[np.ndarray]:

        source_frame = (msg.header.frame_id)

        if not source_frame:

            self.warn_throttled("cloud_frame", ( "Person cloud has " "an empty frame_id" ),)

            return None

        if (source_frame == self.base_frame):

            return xyz

        try:

            transform = (
                self.tf_buffer
                .lookup_transform(
                    self.base_frame,
                    source_frame,
                    Time.from_msg(msg.header.stamp),
                    timeout=Duration(seconds=0.05),
                )
            )

        except tf2_ros.TransformException as exc:

            self.warn_throttled(
                "cloud_tf",
                (f"Cannot transform person cloud " f"to {self.base_frame}: {exc}"),
            )

            return None

        q = (transform .transform .rotation)

        rotation = (self.quaternion_matrix( q.x, q.y, q.z, q.w, ))

        t = (transform .transform .translation)

        return (xyz @ rotation.T + np.asarray( [ t.x, t.y, t.z, ] ))

    # Minimum-distance algorithm

    @staticmethod
    def nearest_distance(points: np.ndarray, spheres: list[RobotSphere],) -> DistanceResult:
        """Return the global minimum signed point-to-sphere surface distance.

        Search each active sphere against all supplied human points, then select
        one minimum pair. This diagnostic is distinct from the filtered local
        representative subsequently sent to the controller.
        """

        best: Optional[DistanceResult] = None

        # Compare ALL human points with ALL configured active robot spheres

        for index, sphere in enumerate(spheres):

            # Human point - sphere center vectors

            delta = (points - sphere.center)

            # Distance from every human point to sphere center

            center_distance = (np.linalg.norm( delta, axis=1, ))

            # Signed surface distance
            #
            # > 0 : separated
            # = 0 : touching
            # < 0 : penetration

            signed = (center_distance - sphere.radius)

            # Closest point for this sphere

            point_index = int(np.argmin( signed ))

            direction = (delta[ point_index ])

            norm = float(center_distance[ point_index ])

            # Closest point on robot sphere surface

            if norm > 1.0e-9:

                robot_point = (sphere.center + direction * ( sphere.radius / norm ))

            else:

                robot_point = (sphere.center.copy())

            # Result for current sphere

            result = DistanceResult(
                sphere_index=index,
                sphere_name=sphere.name,
                signed_distance=float(signed[ point_index ]),
                human_point=(points[ point_index ].astype( float )),
                robot_point=(robot_point.astype( float )),
            )

            # Select the minimum among all active spheres

            if (best is None or result.signed_distance < best.signed_distance):

                best = result

        if best is None:

            raise ValueError("No robot spheres were provided")

        return best

    # Local CBF region around the closest human point

    def select_local_cbf_points(self, points: np.ndarray, closest_point: np.ndarray,) -> np.ndarray:
        """Select a sparse local human surface around the closest point.

        Primary rule:
            ||p_i - p_closest|| <= local_cbf_radius

        Because the upstream cloud is already sparse (point_step + 5 cm voxel),
        a radius search can occasionally return only one or two points.  In that
        case the nearest minimum_local_cbf_points are used.  The result is also
        capped at maximum_local_cbf_points for deterministic CBF cost.
        """

        if points.size == 0:
            return np.empty((0, 3), dtype=np.float32,)

        delta = (points - np.asarray( closest_point, dtype=float, ).reshape(1, 3))

        distances = np.linalg.norm(delta, axis=1,)

        local_indices = np.flatnonzero(distances <= self.local_cbf_radius)

        # Sparse-cloud fallback: keep the region local, but avoid collapsing to
        # a single point when the configured local sphere contains too few voxel points.
        if (local_indices.size < self.minimum_local_cbf_points):

            count = min(self.minimum_local_cbf_points, points.shape[0],)

            local_indices = np.argpartition(distances, count - 1,)[:count]

        # Cap the number of points by retaining those nearest to the original
        # closest point.  This keeps the selected region spatially coherent.
        if (local_indices.size > self.maximum_local_cbf_points):

            selected_distances = (distances[ local_indices ])

            keep_count = (self.maximum_local_cbf_points)

            nearest_in_local = np.argpartition(selected_distances, keep_count - 1,)[:keep_count]

            local_indices = (local_indices[ nearest_in_local ])

        return np.asarray(points[ local_indices ], dtype=np.float32,)

    def local_cbf_representative(
        self,
        local_points: np.ndarray,
        sphere: RobotSphere,
    ) -> np.ndarray:
        """Return a softmin-weighted representative of the local human region.

        The current CBF controller interface accepts one PointStamped obstacle
        position.  To make the neighboring points influence that existing
        interface, points closer to the active robot sphere receive larger
        exponential weights:

            w_i = exp(-beta * (d_i - d_min))
            p_rep = sum_i w_i p_i / sum_i w_i

        This is a compatibility approximation.  The local point cloud is also
        published separately so the controller can later implement a true
        all-point/local-point softmin CBF directly.
        """

        if local_points.shape[0] == 0:
            raise ValueError("local_points must not be empty")

        center_distances = np.linalg.norm(local_points - sphere.center.reshape(1, 3), axis=1,)

        signed_distances = (center_distances - sphere.radius)

        minimum_signed = float(np.min( signed_distances ))

        relative = (signed_distances - minimum_signed)

        weights = np.exp(-self.local_cbf_softmin_beta * relative)

        weight_sum = float(np.sum( weights ))

        if (not np.isfinite(weight_sum) or weight_sum <= 1.0e-12):
            # Numerically safe fallback.  This should be extremely rare because
            # relative >= 0 makes the largest exponent exactly exp(0) = 1.
            return np.asarray(local_points[ int( np.argmin( signed_distances ) ) ], dtype=float,)

        representative = np.sum(local_points * weights[:, None], axis=0,) / weight_sum

        return representative.astype(float, copy=False,)

    def publish_local_cbf_cloud(self, local_points: np.ndarray, stamp_msg,) -> None:
        """Publish the selected local CBF region in base_frame."""

        header = Header()
        header.frame_id = self.base_frame
        header.stamp = stamp_msg

        cloud_msg = (
            point_cloud2.create_cloud_xyz32(
                header,
                np.asarray(local_points, dtype=np.float32,).tolist(),
            )
        )

        self.local_cbf_cloud_pub.publish(cloud_msg)

    # Human local-region velocity

    def update_velocity(self, points: np.ndarray, closest_point: np.ndarray, stamp: Time,) -> None:
        """Estimate obstacle velocity from the cloud near the closest point.

        The obstacle position sent to the CBF remains the exact closest human
        surface point.  Velocity, however, is not obtained by differentiating
        that single argmin point because the identity of the closest cloud
        point can change from frame to frame.

        Instead:
          1. select human-cloud points within local_velocity_radius of the
             current closest point,
          2. if too few are available, use the nearest
             minimum_local_velocity_points points,
          3. use the coordinate-wise median as the local representative point,
          4. differentiate that representative point,
          5. clamp and low-pass-filter the resulting velocity.
        """

        # Distance from every human point to the current closest point.

        local_delta = (points - closest_point)

        local_distances = np.linalg.norm(local_delta, axis=1,)

        # Select the local region around the closest point.

        local_mask = (local_distances <= self.local_velocity_radius)

        local_points = (points[ local_mask ])

        # If the radius contains too few points, use the nearest N
        # points instead.  Do not fall back to the whole-cloud median,
        # because the goal is to represent the locally approaching body
        # region (for example, an arm reaching toward the robot).

        if (local_points.shape[0] < self.minimum_local_velocity_points):

            count = min(self.minimum_local_velocity_points, points.shape[0],)

            if count <= 0:
                self.filtered_velocity[:] = 0.0
                self.previous_local_position = None
                self.previous_local_stamp = None
                return

            nearest_indices = np.argpartition(local_distances, count - 1,)[:count]

            local_points = (points[ nearest_indices ])

        # Robust representative position of the local human surface.

        local_position = np.median(local_points, axis=0,)

        # Differentiate the local representative position.

        if (self.previous_local_position is not None and self.previous_local_stamp is not None):

            dt = (( stamp - self.previous_local_stamp ).nanoseconds * 1.0e-9)

            if (1.0e-3 < dt <= self.max_cloud_age):

                measured_velocity = (local_position - self.previous_local_position) / dt

                # Limit physically implausible velocity spikes.

                measured_speed = float(np.linalg.norm( measured_velocity ))

                if (measured_speed > self.max_human_speed and measured_speed > 1.0e-9):

                    measured_velocity *= (self.max_human_speed / measured_speed)

                # First-order low-pass filtering.

                self.filtered_velocity = (
                    self.velocity_alpha
                    * measured_velocity
                    +
                    (1.0 - self.velocity_alpha)
                    * self.filtered_velocity
                )

                # Remove very small residual velocity caused by depth /
                # point-cloud noise.

                if (float( np.linalg.norm( self.filtered_velocity ) ) < self.velocity_deadband):

                    self.filtered_velocity[:] = 0.0

            else:

                self.filtered_velocity[:] = 0.0

        else:

            # No finite difference is available on the first valid frame.
            self.filtered_velocity[:] = 0.0

        # Save this local representative for the next cloud frame.

        self.previous_local_position = (local_position.copy())

        self.previous_local_stamp = (stamp)

    # Closest-point position filtering

    def filter_obstacle_position(self, raw_point: np.ndarray, stamp: Time,) -> np.ndarray:
        """Apply independent One Euro Filters to x/y/z.

        Important:
        - Raw point cloud data is still used for minimum-distance calculation.
        - The input here is the local CBF representative, not the raw argmin.
        - Only the /obstacle_position coordinate sent to the CBF is filtered.
        """

        time_s = (stamp.nanoseconds * 1.0e-9)

        raw_point = np.asarray(raw_point, dtype=float,).reshape(3)

        return np.asarray(
            [self.position_filters[index].filter(raw_point[index], time_s,) for index in range(3)],
            dtype=float,
        )

    # Distance scaling

    def scaling_factor(self, distance: float,) -> float:

        if not self.enable_distance_scaling:

            return 1.0

        if (distance <= self.stop_distance):

            return 0.0

        if (distance >= self.slow_distance):

            return 1.0

        span = max(self.slow_distance - self.stop_distance, 1.0e-6,)

        return float(( distance - self.stop_distance ) / span)

    # PointStamped utility

    @staticmethod
    def point_message(point: np.ndarray, frame: str, stamp_msg,) -> PointStamped:

        message = (PointStamped())

        message.header.frame_id = (frame)

        message.header.stamp = (stamp_msg)

        (message.point.x, message.point.y, message.point.z,) = map(float, point,)

        return message

    # RViz markers

    def publish_markers(self, result: DistanceResult, stamp_msg,) -> None:

        markers = (MarkerArray())

        line = Marker()

        line.header.frame_id = (self.base_frame)

        line.header.stamp = (stamp_msg)

        line.ns = ("human_robot_minimum_distance")

        line.id = 0

        line.type = (Marker.LINE_LIST)

        line.action = (Marker.ADD)

        line.pose.orientation.w = (1.0)

        line.scale.x = (0.012)

        line.color.r = (1.0)

        line.color.g = (0.15)

        line.color.a = (1.0)

        line.points = [
            self.point_message(result.robot_point, self.base_frame, stamp_msg,).point,

            self.point_message(result.human_point, self.base_frame, stamp_msg,).point,
        ]

        markers.markers.append(line)

        for marker_id, (point, red, green,) in enumerate(
            (( result.robot_point, 0.1, 0.4, ), ( result.human_point, 1.0, 0.1, ),),
            start=1,
        ):

            marker = (Marker())

            marker.header = (line.header)

            marker.ns = (line.ns)

            marker.id = (marker_id)

            marker.type = (Marker.SPHERE)

            marker.action = (Marker.ADD)

            marker.pose.position = (self.point_message( point, self.base_frame, stamp_msg, ).point)

            marker.pose.orientation.w = (1.0)

            marker.scale.x = 0.045
            marker.scale.y = 0.045
            marker.scale.z = 0.045

            marker.color.r = (red)

            marker.color.g = (green)

            marker.color.b = (0.1)

            marker.color.a = (1.0)

            markers.markers.append(marker)

        self.marker_pub.publish(markers)

    # No detection

    def publish_no_detection(self,) -> None:

        factor = (1.0 if self.move_when_no_detection else 0.0)

        self.scaling_pub.publish(Float32( data=factor ))

    # Point cloud callback

    def cloud_callback(self, msg: PointCloud2,) -> None:

        final_distance_start_perf_ns = time.perf_counter_ns()
        self.last_cloud_arrival = (self.get_clock() .now())

        # Joint state check

        if self.q is None:

            self.warn_throttled("no_joint", "Waiting for /joint_states",)

            self.publish_no_detection()

            return

        # PointCloud2 -> NumPy + TF transform
        #
        # NOT included in minimum-distance timing.

        points = (self.transform_cloud( self.cloud_to_numpy( msg ), msg, ))

        if (points is None or points.shape[0] < self.minimum_cloud_points):

            self.publish_no_detection()

            return

        # Calculate positions of the YAML-defined active collision spheres
        #
        # NOT included in minimum-distance timing.

        spheres, tool_point = (
            self.kinematics
            .robot_spheres(self.q, carrying_object=self.carrying_object,)
        )

        # MINIMUM-DISTANCE ALGORITHM TIMING START
        #
        # Included:
        #   1. point-to-sphere-center vector calculation
        #   2. Euclidean norm calculation
        #   3. sphere radius subtraction
        #   4. nearest point search for each sphere
        #   5. closest robot surface point calculation
        #   6. selection of minimum among active spheres
        #
        # Excluded:
        #   - PointCloud conversion
        #   - TF
        #   - robot_spheres()
        #   - EE distance
        #   - velocity
        #   - ROS publishing
        #   - RViz markers

        start_ns = (time.perf_counter_ns())

        result = (self.nearest_distance( points, spheres, ))

        end_ns = (time.perf_counter_ns())

        elapsed_ns = (end_ns - start_ns)

        # Timing statistics

        self.min_distance_time_count += 1

        self.min_distance_time_sum_ns += (elapsed_ns)

        self.min_distance_time_max_ns = max(self.min_distance_time_max_ns, elapsed_ns,)

        self.current_min_distance_time_ms = (elapsed_ns / 1.0e6)

        self.average_min_distance_time_ms = (
            (self.min_distance_time_sum_ns / self.min_distance_time_count)
            / 1.0e6
        )

        # Publish processing-time results

        self.min_distance_time_pub.publish(Float32(data=float( self.current_min_distance_time_ms )))

        self.min_distance_average_time_pub.publish(
            Float32(data=float( self.average_min_distance_time_ms ))
        )

        # Minimum distance

        clearance = max(0.0, result.signed_distance,)

        # EE distance
        #
        # NOT included in timing.

        ee_distances = (np.linalg.norm( points - tool_point, axis=1, ))

        ee_index = int(np.argmin( ee_distances ))

        ee_distance = float(ee_distances[ ee_index ])

        ee_human = (points[ ee_index ])

        # Timestamp

        stamp = Time.from_msg(msg.header.stamp)

        if (stamp.nanoseconds == 0):

            stamp = (self.get_clock() .now())

        stamp_msg = (stamp.to_msg())

        # Local CBF region around the raw closest point

        local_cbf_points = (self.select_local_cbf_points( points, result.human_point, ))

        active_sphere = (spheres[ result.sphere_index ])

        local_representative = (self.local_cbf_representative( local_cbf_points, active_sphere, ))

        self.publish_local_cbf_cloud(local_cbf_points, stamp_msg,)

        # Human velocity
        #
        # NOT included in timing.

        self.update_velocity(points, result.human_point, stamp,)

        # Publish distances

        self.distance_pub.publish(Float32( data=clearance ))

        self.distance_base_pub.publish(Float32( data=clearance ))

        self.distance_ee_pub.publish(Float32( data=ee_distance ))

        self.signed_distance_pub.publish(Float32( data=result.signed_distance ))

        self.scaling_pub.publish(Float32( data=self.scaling_factor( clearance ) ))

        # Closest points

        # Raw closest human point is kept for diagnostics and visualization.
        raw_human_msg = (self.point_message( result.human_point, self.base_frame, stamp_msg, ))

        robot_msg = (self.point_message( result.robot_point, self.base_frame, stamp_msg, ))

        self.closest_human_pub.publish(raw_human_msg)

        self.closest_robot_pub.publish(robot_msg)

        # Local-region obstacle position used by the existing CBF interface.
        #
        # Minimum-distance diagnostics still use the exact raw argmin point.
        # /obstacle_position, however, is built from the configured local region so
        # neighboring human-surface points influence the avoidance direction.
        # The local representative is then smoothed with the One Euro Filter.

        filtered_human_point = (self.filter_obstacle_position( local_representative, stamp, ))

        obstacle_msg = (self.point_message( filtered_human_point, self.base_frame, stamp_msg, ))

        self.obstacle_position_pub.publish(obstacle_msg)

        # Human velocity

        velocity_msg = (Vector3Stamped())

        velocity_msg.header = (obstacle_msg.header)

        (velocity_msg.vector.x, velocity_msg.vector.y, velocity_msg.vector.z,) = map(float, self.filtered_velocity,)

        self.obstacle_velocity_pub.publish(velocity_msg)
        final_distance_event = Int64MultiArray()
        final_distance_event.data = [
            int(stamp.nanoseconds),
            int(self.get_clock().now().nanoseconds),
            int(elapsed_ns),
            int(time.perf_counter_ns() - final_distance_start_perf_ns),
            int(len(spheres)),
        ]
        self.final_latency_distance_pub.publish(final_distance_event)

        # Base closest-point information

        self.closest_human_base_pub.publish(
            Float32MultiArray(
                data=[
                    float(result.human_point[0]),
                    float(result.human_point[1]),
                    float(result.human_point[2]),
                    clearance,
                ]
            )
        )

        # EE closest-point information

        self.closest_human_ee_pub.publish(
            Float32MultiArray(
                data=[
                    float(ee_human[0] - tool_point[0]),
                    float(ee_human[1] - tool_point[1]),
                    float(ee_human[2] - tool_point[2]),
                    ee_distance,
                ]
            )
        )

        # RViz markers

        self.publish_markers(result, stamp_msg,)

        # Log once per second

        now = time.monotonic()

        if (now - self.last_log_time >= 1.0):

            max_time_ms = (self.min_distance_time_max_ns / 1.0e6)

            self.get_logger().info(
                f"minimum={clearance:.3f} m "
                f"(signed={result.signed_distance:.3f}, "
                f"sphere={result.sphere_name}, "
                f"cloud={len(points)} points) | "
                f"raw_point={np.round(result.human_point, 3).tolist()} | "
                f"local_points={len(local_cbf_points)} | "
                f"local_rep={np.round(local_representative, 3).tolist()} | "
                f"filtered_point={np.round(filtered_human_point, 3).tolist()} | "
                f"minimum-distance processing: "
                f"current={self.current_min_distance_time_ms:.3f} ms, "
                f"average={self.average_min_distance_time_ms:.3f} ms, "
                f"max={max_time_ms:.3f} ms, "
                f"samples={self.min_distance_time_count}"
            )

            self.last_log_time = (now)

    # Watchdog

    def watchdog_callback(self,) -> None:

        if (self.last_cloud_arrival is None):

            self.publish_no_detection()

            return

        age = (( self.get_clock().now() - self.last_cloud_arrival ).nanoseconds * 1.0e-9)

        if (age > self.max_cloud_age):

            self.publish_no_detection()


# Main

def main(args=None,) -> None:

    rclpy.init(args=args)

    node = (HumanRobotDistanceNode())

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == "__main__":

    main()
