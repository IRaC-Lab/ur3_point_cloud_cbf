#!/usr/bin/env python3
"""UR3 Cartesian pick-and-place with joint-velocity CBF filtering.

The shared YAML defines 15 robot spheres and 3 carried-object spheres. Payload
constraints follow the pick/place state. Human input is one filtered local-cloud
representative and its estimated velocity, received from human_robot_distance.
Each active robot sphere is compared with that same representative in h_1.
With the supplied zero obstacle radius and capsule half-height, the retained
capsule geometry reduces to a point; it is not a full human capsule model.

Cartesian P/DLS motion and lateral avoidance form the QP reference. CBFpy applies
human, mounting-plate, work-table and optional singularity barriers. Prediction
guards then check payload/table and singularity behavior before publishing.
Geometric residual diagnostics are separate from the CBFpy optimization.

The module and ROS node names are retained for launch/YAML compatibility.
"""
import os
import csv
import socket
import time
import yaml
from datetime import datetime
from dataclasses import dataclass
from typing import List, Optional, Tuple

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("JAX_ENABLE_X64", "True")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
from cbfpy import CBF, CBFConfig

from ament_index_python.packages import get_package_share_directory
import rclpy
from geometry_msgs.msg import PointStamped, Vector3Stamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, Float64MultiArray, Int32, Int64MultiArray
from visualization_msgs.msg import Marker, MarkerArray

from .ur3_kinematics import (UR3Kinematics, quaternion_to_rotation_matrix, orientation_error,)


JOINTS = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
]


@dataclass
class CollisionSphere:
    link_index: int
    radius: float
    name: str
    group: str = 'robot'
    fraction: float = 1.0
    local_offset: Optional[Tuple[float, float, float]] = None


class RobotiqSocketGripper:
    def __init__(self, node, ip, port, speed, force, timeout=1.0):
        self.node = node
        self.ip = str(ip)
        self.port = int(port)
        self.speed = int(speed)
        self.force = int(force)
        self.timeout = float(timeout)

    def send(self, cmd):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(self.timeout)
                sock.connect((self.ip, self.port))
                sock.sendall((cmd + "\n").encode())
                try:
                    reply = sock.recv(1024).decode(errors="ignore").strip()
                    self.node.get_logger().info(f'Gripper: {cmd} -> {reply}')
                except socket.timeout:
                    pass
            return True
        except Exception as exc:
            self.node.get_logger().error(f'Gripper socket error: {exc}')
            return False

    def activate(self):
        self.send("SET ACT 1")
        self.send("SET GTO 1")
        self.send(f"SET SPE {self.speed}")
        self.send(f"SET FOR {self.force}")

    def open(self, position=0):
        self.send(f"SET POS {int(position)}")

    def close(self, position=255):
        self.send(f"SET POS {int(position)}")


class UR3SphereCBFConfig(CBFConfig):
    """Velocity CBF with an 11-state vector and six joint-velocity inputs."""

    def __init__(
        self,
        spheres: List[CollisionSphere],
        *,
        obstacle_radius: float,
        capsule_half_height: float,
        margin: float,
        base_plate_height: float,
        base_plate_size_x: float,
        base_plate_size_y: float,
        base_mount_radius: float,
        base_plate_margin: float,
        base_plate_cbf_enabled: bool,
        work_table_height: float,
        work_table_size_x: float,
        work_table_size_y: float,
        work_table_center_x: float,
        work_table_center_y: float,
        work_table_margin: float,
        work_table_cbf_enabled: bool,
        work_table_gamma: float,
        work_table_apply_mask,
        gamma: float,
        base_plate_gamma: float,
        max_speed: float,
        slack_weight: float,
        singularity_cbf_enabled: bool,
        singularity_manipulability_min: float,
        singularity_cbf_gamma: float,
        tcp_offset_xyz,
    ):
        self.sphere_link_indices = tuple(int(s.link_index) for s in spheres)
        self.object_sphere_mask = jnp.asarray(
            [s.group == 'carried_object' for s in spheres], dtype=jnp.bool_
        )
        self.sphere_radii = jnp.asarray([s.radius for s in spheres], dtype=jnp.float64)
        self.sphere_fractions = tuple(float(s.fraction) for s in spheres)
        self.sphere_offsets = tuple(
            (0.0, 0.0, 0.0)
            if s.local_offset is None
            else tuple(float(v) for v in s.local_offset)
            for s in spheres
        )
        self.sphere_uses_offset = tuple(s.local_offset is not None for s in spheres)

        self.obstacle_radius = float(obstacle_radius)
        self.capsule_half_height = float(capsule_half_height)
        self.margin = float(margin)
        self.base_plate_height = float(base_plate_height)
        self.base_plate_half_x = 0.5 * float(base_plate_size_x)
        self.base_plate_half_y = 0.5 * float(base_plate_size_y)
        self.base_mount_radius = float(base_mount_radius)
        self.base_plate_margin = float(base_plate_margin)
        self.base_plate_cbf_enabled = bool(base_plate_cbf_enabled)

        self.work_table_height = float(work_table_height)
        self.work_table_half_x = 0.5 * float(work_table_size_x)
        self.work_table_half_y = 0.5 * float(work_table_size_y)
        self.work_table_center_x = float(work_table_center_x)
        self.work_table_center_y = float(work_table_center_y)
        self.work_table_margin = float(work_table_margin)
        self.work_table_cbf_enabled = bool(work_table_cbf_enabled)
        self.work_table_gamma = float(work_table_gamma)
        self.work_table_apply_mask = jnp.asarray(work_table_apply_mask, dtype=jnp.bool_)

        self.gamma = float(gamma)
        self.base_plate_gamma = float(base_plate_gamma)

        self.a = jnp.asarray([0.0, -0.24365, -0.21325, 0.0, 0.0, 0.0], dtype=jnp.float64,)
        self.d = jnp.asarray([0.1519, 0.0, 0.0, 0.11235, 0.08535, 0.0819], dtype=jnp.float64,)
        self.dh_alpha = jnp.asarray(
            [jnp.pi / 2.0, 0.0, 0.0, jnp.pi / 2.0, -jnp.pi / 2.0, 0.0,],
            dtype=jnp.float64,
        )
        self.singularity_cbf_enabled = bool(singularity_cbf_enabled)
        self.singularity_manipulability_min = float(singularity_manipulability_min)
        self.singularity_cbf_gamma = float(singularity_cbf_gamma)
        self.tcp_offset_xyz = jnp.asarray(tcp_offset_xyz, dtype=jnp.float64)
        self.base_rotation = jnp.diag(jnp.asarray([-1.0, -1.0, 1.0], dtype=jnp.float64))

        super().__init__(
            # q(6), human representative xyz(3), carrying(1),
            # payload-table protection active(1).  Fixed dimension across states.
            n=11,
            m=6,
            u_min=-float(max_speed) * jnp.ones(6, dtype=jnp.float64),
            u_max=float(max_speed) * jnp.ones(6, dtype=jnp.float64),
            relax_qp=True,
            init_args=(jnp.zeros(3, dtype=jnp.float64),),
            cbf_relaxation_penalty=float(slack_weight),
        )

    @staticmethod
    def _dh(a, alpha, d, theta):
        c = jnp.cos(theta)
        s = jnp.sin(theta)
        ca = jnp.cos(alpha)
        sa = jnp.sin(alpha)
        return jnp.asarray([
            [c, -s * ca, s * sa, a * c],
            [s, c * ca, -c * sa, a * s],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=jnp.float64)

    def _frames(self, q):
        frames = [jnp.eye(4, dtype=jnp.float64)]
        transform = jnp.eye(4, dtype=jnp.float64)
        for index in range(6):
            transform = transform @ self._dh(
                self.a[index],
                self.dh_alpha[index],
                self.d[index],
                q[index],
            )
            frames.append(transform)
        return frames

    def _tcp_geometric_jacobian(self, q):
        """6x6 spatial Jacobian [linear; angular] at configured TCP.

        Keep this definition consistent with UR3Kinematics.tcp_pose_and_jacobian.
        The fixed base rotation is orthogonal and does not change |det(J)|.
        """
        frames = self._frames(q)
        tool = frames[6]
        tcp = tool[:3, 3] + tool[:3, :3] @ self.tcp_offset_xyz
        cols_linear = []
        cols_angular = []
        for i in range(6):
            axis = frames[i][:3, 2]
            cols_linear.append(jnp.cross(axis, tcp - frames[i][:3, 3]))
            cols_angular.append(axis)
        J_dh = jnp.vstack([ jnp.stack(cols_linear, axis=1), jnp.stack(cols_angular, axis=1), ])
        return jnp.vstack([ self.base_rotation @ J_dh[:3, :], self.base_rotation @ J_dh[3:, :], ])

    def _singularity_h(self, q):
        """Normalized smooth Yoshikawa manipulability CBF.

        For a square 6x6 Jacobian mu = product(singular values) = |det(J)|.
        A tiny smoothing term permits JAX autodiff at determinant zero.
        The threshold is an experimental calibration value, not a guarantee.
        """
        determinant = jnp.linalg.det(self._tcp_geometric_jacobian(q))
        mu = jnp.sqrt(determinant * determinant + 1.0e-16)
        return mu / self.singularity_manipulability_min - 1.0

    def _sphere_points(self, q):
        frames = self._frames(q)
        points = []

        for index, link_index in enumerate(self.sphere_link_indices):
            if self.sphere_uses_offset[index]:
                offset = jnp.asarray((*self.sphere_offsets[index], 1.0), dtype=jnp.float64,)
                point = (frames[link_index] @ offset)[:3]
            else:
                p_previous = frames[link_index - 1][:3, 3]
                p_current = frames[link_index][:3, 3]
                point = (p_previous + self.sphere_fractions[index] * (p_current - p_previous))
            points.append(self.base_rotation @ point)

        return jnp.stack(points)

    def f(self, z, obstacle_velocity, **kwargs):
        return jnp.concatenate([
            jnp.zeros(6, dtype=jnp.float64),
            obstacle_velocity,
            jnp.zeros(2, dtype=jnp.float64),
        ])

    def g(self, z, obstacle_velocity, **kwargs):
        return jnp.vstack([ jnp.eye(6, dtype=jnp.float64), jnp.zeros((5, 6), dtype=jnp.float64), ])

    def _base_plate_distances(self, points):
        """Distance from sphere centers to the finite square base plate surface.

        Plate model:
          - centered at base_link origin
          - top surface z = base_plate_height
          - square size base_plate_size_x x base_plate_size_y
          - central circular mounting region of radius base_mount_radius excluded

        This is intentionally a LOCAL floor constraint, not an infinite plane.
        """
        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]

        # Closest point on the square footprint.
        cx = jnp.clip(x, -self.base_plate_half_x, self.base_plate_half_x)
        cy = jnp.clip(y, -self.base_plate_half_y, self.base_plate_half_y)

        # If the projected closest point lies inside the central mounting
        # circle, move it to the circle rim so that the central robot mounting
        # region itself is not treated as a floor obstacle.
        rho = jnp.sqrt(cx * cx + cy * cy)
        safe_rho = jnp.maximum(rho, 1e-9)

        rim_x = self.base_mount_radius * cx / safe_rho
        rim_y = self.base_mount_radius * cy / safe_rho

        # Deterministic fallback direction at the exact origin.
        rim_x = jnp.where(rho < 1e-9, self.base_mount_radius, rim_x)
        rim_y = jnp.where(rho < 1e-9, 0.0, rim_y)

        inside_mount = rho < self.base_mount_radius
        cx = jnp.where(inside_mount, rim_x, cx)
        cy = jnp.where(inside_mount, rim_y, cy)

        closest = jnp.stack([ cx, cy, jnp.full_like(cx, self.base_plate_height), ], axis=1)

        return jnp.linalg.norm(points - closest, axis=1)

    def _work_table_distances(self, points):
        """Distance from sphere centers to the finite work-table top surface.

        The table is represented as a finite rectangle in base_link.
        Its center and size are configurable from YAML.
        """
        x = points[:, 0]
        y = points[:, 1]

        min_x = self.work_table_center_x - self.work_table_half_x
        max_x = self.work_table_center_x + self.work_table_half_x
        min_y = self.work_table_center_y - self.work_table_half_y
        max_y = self.work_table_center_y + self.work_table_half_y

        cx = jnp.clip(x, min_x, max_x)
        cy = jnp.clip(y, min_y, max_y)

        closest = jnp.stack([ cx, cy, jnp.full_like(cx, self.work_table_height), ], axis=1)

        delta = points - closest
        geometric_distance = jnp.linalg.norm(delta, axis=1)
        inside = jnp.logical_and(
            jnp.logical_and(x >= min_x, x <= max_x),
            jnp.logical_and(y >= min_y, y <= max_y),
        )
        # For center projections INSIDE the top rectangle, preserve sign:
        # z below the tabletop must be negative, not symmetric positive.
        return jnp.where(inside, points[:, 2] - self.work_table_height, geometric_distance)

    def h_1(self, z, obstacle_velocity, **kwargs):
        """Evaluate barriers; human velocity enters the augmented dynamics f.

        z = [q(6), human_representative(3), carrying, protect_payload_table].
        Each sphere uses the shared representative, not a per-sphere point array.
        """
        q = z[:6]
        obstacle_position = z[6:9]
        carrying = z[9] > 0.5
        protect_payload_table = z[10] > 0.5
        payload_live = jnp.logical_or(~self.object_sphere_mask, carrying)
        points = self._sphere_points(q)

        lower_z = obstacle_position[2] - self.capsule_half_height
        upper_z = obstacle_position[2] + self.capsule_half_height
        closest_z = jnp.clip(points[:, 2], lower_z, upper_z)

        closest_points = jnp.stack([
            jnp.full(points.shape[0], obstacle_position[0]),
            jnp.full(points.shape[0], obstacle_position[1]),
            closest_z,
        ], axis=1)

        capsule_distances = jnp.linalg.norm(points - closest_points, axis=1)
        safe_radii = (self.sphere_radii + self.obstacle_radius + self.margin)
        h_obstacle = jnp.where(payload_live, capsule_distances - safe_radii, 1000.0)

        if self.base_plate_cbf_enabled:
            plate_distances = self._base_plate_distances(points)
            h_base_plate = jnp.where(
                payload_live,
                plate_distances - self.sphere_radii - self.base_plate_margin,
                1000.0,
            )
        else:
            # Keep the CBF vector dimension fixed when disabled.
            h_base_plate = 1000.0 * jnp.ones_like(self.sphere_radii)

        if self.work_table_cbf_enabled:
            table_distances = self._work_table_distances(points)
            h_work_table_raw = (table_distances - self.sphere_radii - self.work_table_margin)
            # Robot mask remains static; payload mask changes with state.
            # Payload-table protection is ON in transport, and disabled only
            # for an authorized PLACE touchdown near the destination.
            table_live = jnp.where(
                self.object_sphere_mask,
                jnp.logical_and(carrying, protect_payload_table),
                self.work_table_apply_mask,
            )
            h_work_table = jnp.where(table_live, h_work_table_raw, 1000.0)
        else:
            h_work_table = 1000.0 * jnp.ones_like(self.sphere_radii)

        h_collisions = jnp.concatenate([ h_obstacle, h_base_plate, h_work_table ])
        if self.singularity_cbf_enabled:
            return jnp.concatenate([ h_collisions, jnp.reshape(self._singularity_h(q), (1,)), ])
        return h_collisions

    def alpha(self, h, *args, **kwargs):
        count = len(self.sphere_link_indices)
        gains = jnp.concatenate([
            self.gamma * jnp.ones(count, dtype=jnp.float64),
            self.base_plate_gamma * jnp.ones(count, dtype=jnp.float64),
            self.work_table_gamma * jnp.ones(count, dtype=jnp.float64),
        ])
        if self.singularity_cbf_enabled:
            gains = jnp.concatenate([
                gains,
                jnp.asarray([self.singularity_cbf_gamma], dtype=jnp.float64),
            ])
        return gains * h


class PickPlaceOldAvoidanceCBFController(Node):
    def __init__(self):
        super().__init__('ur3_pick_place_old_avoidance_cbf_controller')

        defaults = {
            # Pick & place nominal motion
            'control_rate': 50.0,
            'cartesian_kp': 1.0,
            'orientation_kp': 1.5,
            'max_linear_speed': 0.07,
            'max_angular_speed': 0.35,
            'max_joint_speed': 0.20,
            'max_joint_acceleration': 1.2,
            'position_tolerance': 0.008,
            # Geometric waypoints only (not PICK/PLACE contact targets).
            'lift_xy_tolerance': 0.003,
            'lift_z_below_tolerance': 0.002,
            'lift_z_above_tolerance': 0.010,
            'pre_place_xy_tolerance': 0.003,
            'pre_place_z_below_tolerance': 0.002,
            'pre_place_z_above_tolerance': 0.010,
            'orientation_tolerance': 0.06,
            'dls_lambda': 0.02,
            # OSCBF-inspired whole-Jacobian singularity constraint.
            'singularity_cbf_enabled': True,
            'singularity_manipulability_min': 0.0005,
            'singularity_cbf_gamma': 2.0,
            'singularity_command_guard_enabled': True,
            'singularity_command_lookahead_s': 0.10,
            'gripper_close_dwell': 1.5,
            'gripper_open_dwell': 1.5,
            'tcp_offset_xyz': [0.0, 0.0, 0.160],
            'target_orientation_xyzw': [0.995350, 0.090727, 0.016854, -0.027615],
            'point_a': [0.2480, 0.3875, 0.1896],
            'point_b': [-0.2150, 0.3875, 0.1896],
            # Endpoint approach / retreat heights.
            'point_a_approach_height': 0.025,
            'point_b_approach_height': 0.025,
            # Endpoint-specific lift heights after grasping.
            'point_a_lift_height': 0.025,
            'point_b_lift_height': 0.025,
            # High pass-through target near the destination.
            'transfer_height': 0.025,
            'transfer_inward_offset': 0.030,
            'transfer_blend_radius': 0.015,
            # Release the object slightly above the calibrated table contact.
            'pre_place_height': 0.025,
            'place_release_height': 0.005,
            # PICK/PLACE must get closer than ordinary waypoints before the
            # gripper state is advanced.
            'contact_position_tolerance': 0.005,
            'repeat': True,
            'velocity_command_topic': '/forward_velocity_controller/commands',

            # Gripper
            'gripper_ip': '192.168.0.60',
            'gripper_port': 63352,
            'gripper_speed': 255,
            'gripper_force': 100,
            'gripper_open_position': 0,
            'gripper_close_position': 255,
            'gripper_socket_timeout': 1.0,
            'activate_gripper_on_startup': True,

            # Human-input geometry and lateral-avoidance parameters.
            'obstacle_radius': 0.0,
            'capsule_half_height': 0.0,
            'margin': 0.04,
            'gamma': 1.0,
            'activation_distance': 0.30,
            'avoidance_release_margin': 0.05,
            'avoidance_pass_margin': 0.03,
            'avoidance_receding_speed': 0.01,
            'max_avoidance_duration': 3.0,
            'max_obstacle_age': 0.20,

            'avoid_speed': 0.045,
            'closing_speed_reference': 0.12,
            'dls_damping': 0.05,
            'body_avoid_direction': [0.0, -1.0, 0.0],

            'slack_weight': 20000.0,
            'regularization': 0.001,
            'startup_hold': 2.0,

            # Collision-sphere geometry is loaded from package config/.
            # Keep perception/tracker behavior unchanged; only the robot
            # collision model is externalized to this YAML file.
            'collision_sphere_config': 'ur3_collision_spheres.yaml',
            'carried_object_topic': '/carried_object_active',
            'object_place_contact_xy_tolerance': 0.020,
            'object_table_command_guard_enabled': True,
            'object_table_guard_lookahead_s': 0.10,

            # Local UR3 mounting base-plate CBF.
            # Finite mounting plate centered at base_link. The fallback below
            # is 0.198 m square; the supplied launch YAML overrides it to 0.50 m.
            'base_plate_cbf_enabled': True,
            'base_plate_height': 0.0,
            'base_plate_size_x': 0.198,
            'base_plate_size_y': 0.198,
            'base_mount_radius': 0.025,
            'base_plate_margin': 0.010,
            'base_plate_activation_distance': 0.08,
            'base_plate_gamma': 1.0,

            # Work-table CBF.  Assumption: the 0.91 x 0.61 m table starts
            # immediately in front of the current 0.50 m base plate.
            # Therefore y spans 0.25 .. 0.86 m and center_y = 0.555 m.
            'work_table_cbf_enabled': True,
            'work_table_height': 0.000,
            'work_table_size_x': 0.910,
            'work_table_size_y': 0.610,
            'work_table_center_x': 0.0,
            'work_table_center_y': 0.555,
            'work_table_margin': 0.010,
            'work_table_gamma': 1.0,
            # Test mode: apply the work-table CBF to ALL collision
            # spheres, including tool_flange and gripper spheres.
            'work_table_excluded_spheres': ['__none__'],

            # visualization
            'marker_frame': 'base_link',
            'marker_topic': '/cbf_controller_markers',
            'show_safe_region': True,
        }

        for key, value in defaults.items():
            self.declare_parameter(key, value)

        gp = lambda n: self.get_parameter(n).value

        self.rate = float(gp('control_rate'))
        self.dt = 1.0 / self.rate

        self.kp_p = float(gp('cartesian_kp'))
        self.kp_r = float(gp('orientation_kp'))
        self.max_linear_speed = float(gp('max_linear_speed'))
        self.max_angular_speed = float(gp('max_angular_speed'))
        self.max_speed = float(gp('max_joint_speed'))
        self.max_acc = float(gp('max_joint_acceleration'))
        self.position_tolerance = float(gp('position_tolerance'))
        self.lift_xy_tolerance = float(gp('lift_xy_tolerance'))
        self.lift_z_below_tolerance = float(gp('lift_z_below_tolerance'))
        self.lift_z_above_tolerance = float(gp('lift_z_above_tolerance'))
        self.pre_place_xy_tolerance = float(gp('pre_place_xy_tolerance'))
        self.pre_place_z_below_tolerance = float(gp('pre_place_z_below_tolerance'))
        self.pre_place_z_above_tolerance = float(gp('pre_place_z_above_tolerance'))
        if min(self.lift_xy_tolerance, self.lift_z_below_tolerance,
               self.lift_z_above_tolerance, self.pre_place_xy_tolerance,
               self.pre_place_z_below_tolerance,
               self.pre_place_z_above_tolerance) < 0.0:
            raise ValueError('Waypoint tolerances must be nonnegative')
        self.orientation_tolerance = float(gp('orientation_tolerance'))
        self.dls_lambda = float(gp('dls_lambda'))
        self.singularity_cbf_enabled = bool(gp('singularity_cbf_enabled'))
        self.singularity_manipulability_min = float(gp('singularity_manipulability_min'))
        self.singularity_cbf_gamma = float(gp('singularity_cbf_gamma'))
        self.singularity_command_guard_enabled = bool(gp('singularity_command_guard_enabled'))
        self.singularity_command_lookahead_s = float(gp('singularity_command_lookahead_s'))
        if self.singularity_manipulability_min <= 0.0:
            raise ValueError('singularity_manipulability_min must be > 0')
        if self.singularity_cbf_gamma <= 0.0:
            raise ValueError('singularity_cbf_gamma must be > 0')
        if self.singularity_command_lookahead_s <= 0.0:
            raise ValueError('singularity_command_lookahead_s must be > 0')
        self.singularity_mu = float('nan')
        self.singularity_sigma_min = float('nan')
        self.singularity_h = float('nan')
        self.singularity_command_blocked = False

        self.close_dwell = float(gp('gripper_close_dwell'))
        self.open_dwell = float(gp('gripper_open_dwell'))

        self.point_a = np.asarray(gp('point_a'), dtype=float)
        self.point_b = np.asarray(gp('point_b'), dtype=float)
        self.point_a_approach_height = float(gp('point_a_approach_height'))
        self.point_b_approach_height = float(gp('point_b_approach_height'))
        self.point_a_lift_height = float(gp('point_a_lift_height'))
        self.point_b_lift_height = float(gp('point_b_lift_height'))
        self.transport_height = float(gp('transfer_height'))
        self.transfer_inward_offset = float(gp('transfer_inward_offset'))
        self.transfer_blend_radius = float(gp('transfer_blend_radius'))
        self.pre_place_height = float(gp('pre_place_height'))
        self.place_release_height = float(gp('place_release_height'))
        self.contact_position_tolerance = float(gp('contact_position_tolerance'))
        self.repeat = bool(gp('repeat'))

        self.kinematics = UR3Kinematics(gp('tcp_offset_xyz'))
        self.R_des = quaternion_to_rotation_matrix(gp('target_orientation_xyzw'))

        self.obstacle_radius = float(gp('obstacle_radius'))
        self.capsule_half_height = float(gp('capsule_half_height'))
        self.margin = float(gp('margin'))
        self.gamma = float(gp('gamma'))
        self.activation_distance = float(gp('activation_distance'))
        self.avoidance_release_margin = float(gp('avoidance_release_margin'))
        self.avoidance_pass_margin = float(gp('avoidance_pass_margin'))
        self.avoidance_receding_speed = float(gp('avoidance_receding_speed'))
        self.max_avoidance_duration = float(gp('max_avoidance_duration'))
        self.max_obstacle_age = float(gp('max_obstacle_age'))

        self.avoid_speed = float(gp('avoid_speed'))
        self.closing_speed_reference = float(gp('closing_speed_reference'))
        self.dls_damping = float(gp('dls_damping'))

        self.body_avoid_direction = np.asarray(gp('body_avoid_direction'), dtype=float)
        norm = float(np.linalg.norm(self.body_avoid_direction))
        if norm < 1e-8:
            raise ValueError('body_avoid_direction must be non-zero')
        self.body_avoid_direction /= norm

        self.slack_weight = float(gp('slack_weight'))
        self.regularization = float(gp('regularization'))
        self.startup_hold = float(gp('startup_hold'))

        self.base_plate_cbf_enabled = bool(gp('base_plate_cbf_enabled'))
        self.base_plate_height = float(gp('base_plate_height'))
        self.base_plate_size_x = float(gp('base_plate_size_x'))
        self.base_plate_size_y = float(gp('base_plate_size_y'))
        self.base_mount_radius = float(gp('base_mount_radius'))
        self.base_plate_margin = float(gp('base_plate_margin'))
        self.base_plate_activation_distance = float(gp('base_plate_activation_distance'))
        self.base_plate_gamma = float(gp('base_plate_gamma'))

        self.work_table_cbf_enabled = bool(gp('work_table_cbf_enabled'))
        self.work_table_height = float(gp('work_table_height'))
        self.work_table_size_x = float(gp('work_table_size_x'))
        self.work_table_size_y = float(gp('work_table_size_y'))
        self.work_table_center_x = float(gp('work_table_center_x'))
        self.work_table_center_y = float(gp('work_table_center_y'))
        self.work_table_margin = float(gp('work_table_margin'))
        self.work_table_gamma = float(gp('work_table_gamma'))
        self.work_table_excluded_spheres = set(
            str(name) for name in gp('work_table_excluded_spheres')
        )

        self.marker_frame = str(gp('marker_frame'))
        self.marker_topic = str(gp('marker_topic'))
        self.show_safe_region = bool(gp('show_safe_region'))

        self.carried_object_topic = str(gp('carried_object_topic'))
        self.object_place_contact_xy_tolerance = float(gp('object_place_contact_xy_tolerance'))
        self.object_table_command_guard_enabled = bool(gp('object_table_command_guard_enabled'))
        self.object_table_guard_lookahead_s = float(gp('object_table_guard_lookahead_s'))
        self.collision_sphere_config = str(gp('collision_sphere_config'))
        self.spheres = self.load_collision_spheres(self.collision_sphere_config)
        self.get_logger().info(
            f'Loaded {len(self.spheres)} collision spheres '
            f'({sum(sp.group == "carried_object" for sp in self.spheres)} payload) '
            f'from {self.collision_sphere_config}'
        )

        self.object_sphere_indices = [
            idx for idx, sphere in enumerate(self.spheres)
            if sphere.group == 'carried_object'
        ]
        self.work_table_apply_mask = [
            (sphere.name not in self.work_table_excluded_spheres)
            for sphere in self.spheres
        ]
        excluded_names = [
            sphere.name for sphere, enabled in zip(
                self.spheres, self.work_table_apply_mask
            ) if not enabled
        ]
        self.get_logger().info(
            'Work-table CBF: '
            f'enabled={self.work_table_cbf_enabled}, '
            f'z={self.work_table_height:.3f} m, '
            f'size=({self.work_table_size_x:.3f}, '
            f'{self.work_table_size_y:.3f}) m, '
            f'center=({self.work_table_center_x:.3f}, '
            f'{self.work_table_center_y:.3f}) m, '
            f'excluded={excluded_names}'
        )

        self.cbf_config = UR3SphereCBFConfig(
            self.spheres,
            obstacle_radius=self.obstacle_radius,
            capsule_half_height=self.capsule_half_height,
            margin=self.margin,
            base_plate_height=self.base_plate_height,
            base_plate_size_x=self.base_plate_size_x,
            base_plate_size_y=self.base_plate_size_y,
            base_mount_radius=self.base_mount_radius,
            base_plate_margin=self.base_plate_margin,
            base_plate_cbf_enabled=self.base_plate_cbf_enabled,
            work_table_height=self.work_table_height,
            work_table_size_x=self.work_table_size_x,
            work_table_size_y=self.work_table_size_y,
            work_table_center_x=self.work_table_center_x,
            work_table_center_y=self.work_table_center_y,
            work_table_margin=self.work_table_margin,
            work_table_cbf_enabled=self.work_table_cbf_enabled,
            work_table_gamma=self.work_table_gamma,
            work_table_apply_mask=self.work_table_apply_mask,
            gamma=self.gamma,
            base_plate_gamma=self.base_plate_gamma,
            max_speed=self.max_speed,
            slack_weight=self.slack_weight,
            singularity_cbf_enabled=self.singularity_cbf_enabled,
            singularity_manipulability_min=self.singularity_manipulability_min,
            singularity_cbf_gamma=self.singularity_cbf_gamma,
            tcp_offset_xyz=gp('tcp_offset_xyz'),
        )
        self.cbf = CBF.from_config(self.cbf_config)
        self.cbf_safety_filter = jax.jit(self.cbf.safety_filter)

        self.q = None
        self.obstacle_position = None
        self.obstacle_velocity = np.zeros(3)
        self.last_obstacle_time = None
        self.previous_command = np.zeros(6)

        # Lateral-avoidance state, including the selected direction.
        self.avoidance_active = False
        self.saved_lateral = None
        self.saved_pass_direction = None
        self.active_sphere_name = None
        self.avoidance_start_time = None

        # Pick/place state machine.
        self.direction = 'A_TO_B'
        self.states = [
            'PRE_PICK',
            'PICK',
            'CLOSE',
            'LIFT',
            'PRE_PLACE',
            'PLACE',
            'OPEN',
            'RETREAT',
        ]
        self.state_index = 0
        self.state = self.states[0]

        # These are geometric waypoints only.  Do not command a zero-velocity
        # stop between them; immediately recompute the next target in the same
        # control cycle so the carried object does not pause at geometric state boundaries.
        self.continuous_waypoint_states = {'PRE_PICK', 'LIFT', 'PRE_PLACE',}

        self.state_enter_time = time.monotonic()
        self.gripper_command_sent = False
        self.finished = False
        self.cycle_count = 0

        self.gripper = RobotiqSocketGripper(
            self,
            gp('gripper_ip'),
            gp('gripper_port'),
            gp('gripper_speed'),
            gp('gripper_force'),
            gp('gripper_socket_timeout'),
        )
        self.gripper_open_position = int(gp('gripper_open_position'))
        self.gripper_close_position = int(gp('gripper_close_position'))

        if bool(gp('activate_gripper_on_startup')):
            self.gripper.activate()

        self.command_pub = self.create_publisher(
            Float64MultiArray,
            str(gp('velocity_command_topic')),
            10,
        )
        self.min_h_pub = self.create_publisher(Float64, '/cbf_min_h', 10)
        self.active_pub = self.create_publisher(Int32, '/cbf_active_constraints', 10)
        self.qp_status_pub = self.create_publisher(Int32, '/cbf_qp_status', 10)
        self.qp_time_pub = self.create_publisher(Float64, '/cbf_qp_time_ms', 10)
        # Passive timing in the *real* final 18-sphere controller.
        # No second controller, dummy command, or modified QP formulation.
        self.final_latency_controller_pub = self.create_publisher(
            Int64MultiArray, '/final18_latency/controller_stage', 20
        )
        self.final_latency_obstacle_stamp_ns = 0
        self.marker_pub = self.create_publisher(MarkerArray, self.marker_topic, 10)
        carrying_qos = QoSProfile(depth=1)
        carrying_qos.reliability = ReliabilityPolicy.RELIABLE
        carrying_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.carried_object_pub = self.create_publisher(
            Bool, self.carried_object_topic, carrying_qos
        )
        self.publish_carrying_state()

        self.create_subscription(JointState, '/joint_states', self.joint_state_callback, 20)
        self.create_subscription(
            PointStamped,
            '/obstacle_position',
            self.obstacle_position_callback,
            20,
        )
        self.create_subscription(
            Vector3Stamped,
            '/obstacle_velocity',
            self.obstacle_velocity_callback,
            20,
        )

        self.start_time = self.get_clock().now()
        self.last_control_loop_time = None

        self.create_timer(self.dt, self.control_loop)

        # Automatic experiment CSV logging.
        self.csv_file = None
        self.csv_writer = None
        self.csv_rows_since_flush = 0
        # Log-only latch: arm the transport-contact classifier only after the
        # payload has cleared the tabletop's modeled safety margin once.
        # This DOES NOT alter any CBF constraint, velocity, or robot command.
        self._payload_transport_monitor_armed = False
        self.init_csv_log()

        self.get_logger().warning(
            'Pick&Place CBF with shared YAML spheres / 3 state-gated payload spheres. '
            'Verify payload frame direction and table geometry before robot use.'
        )

    def init_csv_log(self):
        """Create a timestamped CSV file for every controller run."""
        log_dir = os.path.expanduser('~/ur3_cbf_logs')
        os.makedirs(log_dir, exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.csv_log_path = os.path.join(log_dir, f'pick_place_cbf_{timestamp}.csv',)

        self.csv_file = open(self.csv_log_path, 'w', newline='', buffering=1,)

        fieldnames = [
            'time_s',
            'state',
            'direction',
            'cycle_count',
            'position_error_m',
            'orientation_error_rad',
            'obstacle_x_m',
            'obstacle_y_m',
            'obstacle_z_m',
            'obstacle_vx_mps',
            'obstacle_vy_mps',
            'obstacle_vz_mps',
            'obstacle_speed_mps',
            'h_obs_m',
            'safety_violation',
            'collision_clearance_m',
            'collision',
            'minimum_distance_m',
            'h_floor_m',
            'carried_object_active',
            'payload_table_cbf_active',
            'payload_table_h_m',
            # Signed geometric clearance = payload_table_h_m + work_table_margin.
            # Empty outside carrying; contact can be authorized during PLACE.
            'payload_table_collision_clearance_m',
            'payload_table_collision',
            # Raw modeled overlap is preserved. Extra fields classify WHEN it
            # happens; neither is a sensor-confirmed physical collision.
            'payload_table_initial_overlap',
            'payload_table_transport_monitor_armed',
            'payload_table_transport_collision',
            'payload_table_safety_violation',
            'payload_table_contact_allowed',
            'payload_table_command_blocked',
            'human_observation_valid',
            'tcp_xy_error_m',
            'tcp_z_error_m',
            'avoidance',
            'avoid_sphere',
            'active_sphere',
            'avoid_ratio',
            'closing_speed_mps',
            'active_constraints',
            'qp_status',
            'qp_time_ms',
            'qdot_diff_norm',
            # Decompose reference -> rate-limited input -> QP -> guard.
            'qdot_bounded_norm',
            'qdot_qp_raw_norm',
            'rate_limit_delta_norm',
            'qp_filter_delta_norm',
            'post_qp_guard_delta_norm',
            'diagnostic_geometric_min_residual_ref',
            'diagnostic_geometric_min_residual_qp',
            'diagnostic_geometric_worst_group_ref',
            'diagnostic_geometric_worst_group_qp',
            # Geometric diagnostic uses active human/plate/table rows only,
            # not singularity or exact CBFpy solver residuals.
            'singularity_mu',
            'singularity_sigma_min',
            'singularity_h',
            'singularity_cbf_enabled',
            'singularity_command_blocked',
            'dls_lambda_eff',
            'tcp_x_m',
            'tcp_y_m',
            'tcp_z_m',
            'q1_rad',
            'q2_rad',
            'q3_rad',
            'q4_rad',
            'q5_rad',
            'q6_rad',
            'qdot_pp_1',
            'qdot_pp_2',
            'qdot_pp_3',
            'qdot_pp_4',
            'qdot_pp_5',
            'qdot_pp_6',
            'qdot_ref_1',
            'qdot_ref_2',
            'qdot_ref_3',
            'qdot_ref_4',
            'qdot_ref_5',
            'qdot_ref_6',
            'qdot_safe_1',
            'qdot_safe_2',
            'qdot_safe_3',
            'qdot_safe_4',
            'qdot_safe_5',
            'qdot_safe_6',
            'qdot_bounded_1',
            'qdot_bounded_2',
            'qdot_bounded_3',
            'qdot_bounded_4',
            'qdot_bounded_5',
            'qdot_bounded_6',
            'qdot_qp_raw_1',
            'qdot_qp_raw_2',
            'qdot_qp_raw_3',
            'qdot_qp_raw_4',
            'qdot_qp_raw_5',
            'qdot_qp_raw_6',
        ]

        self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=fieldnames,)
        self.csv_writer.writeheader()

        self.get_logger().info(f'CSV log: {self.csv_log_path}')

    @staticmethod
    def _csv_vector(prefix, values):
        values = np.asarray(values, dtype=float).reshape(-1)
        return {f'{prefix}{index + 1}': float(value) for index, value in enumerate(values)}

    def write_csv_log(
        self,
        *,
        elapsed,
        position_error,
        orientation_error_norm,
        minimum_h,
        minimum_floor_h,
        avoid_ratio,
        avoid_sphere_name,
        closing_speed,
        obstacle_active_count,
        floor_active_count,
        qp_status,
        qp_ms,
        qdot_pickplace,
        qdot_nominal,
        qdot_safe,
        tcp_position,
    ):
        if self.csv_writer is None:
            return

        if self.obstacle_position is None:
            obstacle_position = [np.nan, np.nan, np.nan]
        else:
            obstacle_position = self.obstacle_position

        obstacle_velocity = np.asarray(self.obstacle_velocity, dtype=float,)

        qdot_diff = float(np.linalg.norm( np.asarray(qdot_safe) - np.asarray(qdot_pickplace) ))
        bounded = np.asarray(getattr(
            self, '_diag_qdot_bounded', qdot_nominal
        ), dtype=float).reshape(6)
        qp_raw = np.asarray(getattr( self, '_diag_qdot_qp_raw', qdot_safe ), dtype=float).reshape(6)
        geo_A = np.asarray(getattr(
            self, '_diag_geometric_A', np.zeros((0, 6))
        ), dtype=float).reshape(-1, 6)
        geo_b = np.asarray(getattr(self, '_diag_geometric_b', np.zeros(0)), dtype=float).reshape(-1)
        # Auxiliary A@q-b checks are diagnostic approximations, NOT
        # the full CBFpy relaxation/slack/solver KKT residual.
        geo_ref = (float(np.min(geo_A @ bounded - geo_b))
                   if geo_A.shape[0] and np.all(np.isfinite(bounded))
                   else np.nan)
        geo_qp = (float(np.min(geo_A @ qp_raw - geo_b))
                  if geo_A.shape[0] and np.all(np.isfinite(qp_raw))
                  else np.nan)
        geo_groups = getattr(self, '_diag_row_groups', [])
        geo_ref_group = (geo_groups[int(np.argmin(geo_A @ bounded - geo_b))]
                         if np.isfinite(geo_ref) and len(geo_groups) == geo_A.shape[0]
                         else '')
        geo_qp_group = (geo_groups[int(np.argmin(geo_A @ qp_raw - geo_b))]
                        if np.isfinite(geo_qp) and len(geo_groups) == geo_A.shape[0]
                        else '')

        # Safety-region and modeled-collision evaluation.
        #
        # minimum_h is defined as:
        #   center_distance
        #   - (robot_sphere_radius + obstacle_radius + margin)
        #
        # Therefore:
        #   minimum_h <= 0
        #       -> CBF safety-region violation
        #
        # Removing only the safety margin gives the modeled geometric
        # clearance between the robot collision sphere and obstacle model:
        #   collision_clearance = minimum_h + margin
        #
        #   collision_clearance <= 0
        #       -> modeled contact / overlap
        if np.isfinite(minimum_h):
            safety_violation = int(float(minimum_h) <= 0.0)

            # Geometric minimum clearance between the nearest robot collision
            # sphere surface and the obstacle model.  minimum_h already has
            # the safety margin subtracted, so add the margin back to recover
            # the actual modeled minimum distance.
            minimum_distance = float(minimum_h) + float(self.margin)

            # Kept for backward compatibility with the existing log format.
            collision_clearance = minimum_distance
            collision = int(collision_clearance <= 0.0)
        else:
            safety_violation = 0
            minimum_distance = np.inf
            collision_clearance = np.inf
            collision = 0

        # Diagnostic-only payload/table contact check; no change to CBF/QP.
        # The SAME finite-table signed-distance model is used as in the QP:
        #   h = signed_distance(center, table_top) - radius - table_margin
        #   geometric_clearance = h + table_margin
        # A negative clearance indicates modeled sphere/table overlap, not
        # force-sensor-confirmed physical contact.  Near the destination,
        # PLACE deliberately allows touchdown and must be distinguished from
        # an unintended contact during protected transport.
        carrying = bool(self.carrying_object())
        table_protection_active = bool(
            self.work_table_cbf_enabled
            and self.protect_carried_object_from_table()
        )
        payload_table_h = np.nan
        payload_table_collision_clearance = np.nan
        payload_table_collision = ''
        payload_table_initial_overlap = ''
        payload_table_transport_monitor_armed = ''
        payload_table_transport_collision = ''
        payload_table_safety_violation = ''
        payload_table_contact_allowed = ''
        if carrying and self.object_sphere_indices:
            payload_table_h = float(self.object_table_clearance(self.q))
            payload_table_collision_clearance = (payload_table_h + float(self.work_table_margin))
            if np.isfinite(payload_table_collision_clearance):
                payload_table_collision = int(payload_table_collision_clearance <= 0.0)
                # Arm ONCE per grasp, only after the modeled payload has
                # reached at least the table safety-margin clearance.
                # A temporary or actual contact before that is still visible
                # in the *raw* collision flag and initial_overlap flag.
                if payload_table_h >= 0.0:
                    self._payload_transport_monitor_armed = True
                monitor_armed = bool(getattr( self, '_payload_transport_monitor_armed', False ))
                payload_table_transport_monitor_armed = int(monitor_armed)
                payload_table_initial_overlap = int(
                    bool(payload_table_collision) and not monitor_armed
                )
                payload_table_transport_collision = int(
                    bool(payload_table_collision)
                    and monitor_armed and table_protection_active
                )
                # A safety violation is meaningful only when the payload
                # table constraint is actually enforced in this state.
                if table_protection_active:
                    payload_table_safety_violation = int(payload_table_h <= 0.0)
            payload_table_contact_allowed = int(not table_protection_active)

        target_position = np.asarray(self.target_for_state(), dtype=float).reshape(3)
        tcp_position = np.asarray(tcp_position, dtype=float).reshape(3)
        tcp_xy_error = float(np.linalg.norm(tcp_position[:2] - target_position[:2]))
        tcp_z_error = float(tcp_position[2] - target_position[2])

        row = {
            'time_s': float(elapsed),
            'state': self.state,
            'direction': self.direction,
            'cycle_count': int(self.cycle_count),
            'position_error_m': float(position_error),
            'orientation_error_rad': float(orientation_error_norm),
            'obstacle_x_m': float(obstacle_position[0]),
            'obstacle_y_m': float(obstacle_position[1]),
            'obstacle_z_m': float(obstacle_position[2]),
            'obstacle_vx_mps': float(obstacle_velocity[0]),
            'obstacle_vy_mps': float(obstacle_velocity[1]),
            'obstacle_vz_mps': float(obstacle_velocity[2]),
            'obstacle_speed_mps': float(np.linalg.norm(obstacle_velocity)),
            'h_obs_m': float(minimum_h),
            'safety_violation': int(safety_violation),
            'collision_clearance_m': float(collision_clearance),
            'collision': int(collision),
            'minimum_distance_m': float(minimum_distance),
            'h_floor_m': float(minimum_floor_h),
            'carried_object_active': int(self.carrying_object()),
            'payload_table_cbf_active': int(table_protection_active),
            'payload_table_h_m': payload_table_h,
            'payload_table_collision_clearance_m': (payload_table_collision_clearance),
            'payload_table_collision': payload_table_collision,
            'payload_table_initial_overlap': payload_table_initial_overlap,
            'payload_table_transport_monitor_armed': (payload_table_transport_monitor_armed),
            'payload_table_transport_collision': (payload_table_transport_collision),
            'payload_table_safety_violation': payload_table_safety_violation,
            'payload_table_contact_allowed': payload_table_contact_allowed,
            'payload_table_command_blocked': int(
                getattr(self, 'payload_table_command_blocked', False)
            ),
            'human_observation_valid': int(
                self.obstacle_position is not None and not self.obstacle_stale()
            ),
            'tcp_xy_error_m': tcp_xy_error,
            'tcp_z_error_m': tcp_z_error,
            'avoidance': int(self.avoidance_active),
            'avoid_sphere': str(avoid_sphere_name),
            'active_sphere': (
                ''
                if self.active_sphere_name is None
                else str(self.active_sphere_name)
            ),
            'avoid_ratio': float(avoid_ratio),
            'closing_speed_mps': float(closing_speed),
            'active_constraints': int(
                obstacle_active_count + floor_active_count
                + int(self.singularity_cbf_enabled and self.singularity_h <= 0.5)
            ),
            'qp_status': int(qp_status),
            'qp_time_ms': float(qp_ms),
            'qdot_diff_norm': qdot_diff,
            'qdot_bounded_norm': float(np.linalg.norm(bounded)),
            'qdot_qp_raw_norm': float(np.linalg.norm(qp_raw)),
            'rate_limit_delta_norm': float(np.linalg.norm( np.asarray(qdot_nominal) - bounded)),
            'qp_filter_delta_norm': float(np.linalg.norm(qp_raw - bounded)),
            'post_qp_guard_delta_norm': float(np.linalg.norm( np.asarray(qdot_safe) - qp_raw)),
            'diagnostic_geometric_min_residual_ref': geo_ref,
            'diagnostic_geometric_min_residual_qp': geo_qp,
            'diagnostic_geometric_worst_group_ref': geo_ref_group,
            'diagnostic_geometric_worst_group_qp': geo_qp_group,
            'singularity_mu': float(self.singularity_mu),
            'singularity_sigma_min': float(self.singularity_sigma_min),
            'singularity_h': float(self.singularity_h),
            'singularity_cbf_enabled': int(self.singularity_cbf_enabled),
            'singularity_command_blocked': int(self.singularity_command_blocked),
            'dls_lambda_eff': float(self.dls_lambda),
        }

        tcp_position = np.asarray(tcp_position, dtype=float).reshape(3)

        row.update({
            'tcp_x_m': float(tcp_position[0]),
            'tcp_y_m': float(tcp_position[1]),
            'tcp_z_m': float(tcp_position[2]),
            'q1_rad': float(self.q[0]),
            'q2_rad': float(self.q[1]),
            'q3_rad': float(self.q[2]),
            'q4_rad': float(self.q[3]),
            'q5_rad': float(self.q[4]),
            'q6_rad': float(self.q[5]),
        })
        row.update(self._csv_vector('qdot_pp_', qdot_pickplace))
        row.update(self._csv_vector('qdot_ref_', qdot_nominal))
        row.update(self._csv_vector('qdot_safe_', qdot_safe))
        row.update(self._csv_vector('qdot_bounded_', bounded))
        row.update(self._csv_vector('qdot_qp_raw_', qp_raw))

        self.csv_writer.writerow(row)

        self.csv_rows_since_flush += 1
        if self.csv_rows_since_flush >= int(max(1.0, self.rate)):
            self.csv_file.flush()
            self.csv_rows_since_flush = 0

    def close_csv_log(self):
        if self.csv_file is None:
            return

        try:
            self.csv_file.flush()
            self.csv_file.close()
            self.get_logger().info(f'CSV log saved: {self.csv_log_path}')
        finally:
            self.csv_file = None
            self.csv_writer = None

    def joint_state_callback(self, msg):
        lookup = dict(zip(msg.name, msg.position))
        try:
            self.q = np.asarray([lookup[name] for name in JOINTS], dtype=float)
        except KeyError:
            return


    def obstacle_position_callback(self, msg):
        if msg.header.frame_id not in ('', 'base', 'base_link'):
            return

        self.obstacle_position = np.asarray([ msg.point.x, msg.point.y, msg.point.z ], dtype=float)
        self.last_obstacle_time = self.get_clock().now()
        self.final_latency_obstacle_stamp_ns = (
            int(msg.header.stamp.sec) * 1_000_000_000
            + int(msg.header.stamp.nanosec)
        )

    def obstacle_velocity_callback(self, msg):
        self.obstacle_velocity = np.asarray([msg.vector.x, msg.vector.y, msg.vector.z], dtype=float)

    def obstacle_stale(self):
        if self.last_obstacle_time is None:
            return True
        age = (self.get_clock().now() - self.last_obstacle_time).nanoseconds * 1e-9
        return age > self.max_obstacle_age

    # Cartesian pick/place targets and nominal joint-velocity commands.

    @staticmethod
    def limit_norm(vector, maximum):
        norm = np.linalg.norm(vector)
        if norm > maximum and norm > 1e-12:
            return vector * (maximum / norm)
        return vector

    def current_source_and_destination(self):
        if self.direction == 'A_TO_B':
            return self.point_a, self.point_b
        return self.point_b, self.point_a

    def source_and_destination_approach_heights(self):
        if self.direction == 'A_TO_B':
            return (self.point_a_approach_height, self.point_b_approach_height,)
        return (self.point_b_approach_height, self.point_a_approach_height,)

    def source_lift_height(self):
        return (
            self.point_a_lift_height
            if self.direction == 'A_TO_B'
            else self.point_b_lift_height
        )

    @staticmethod
    def point_shifted_toward_base(point, offset):
        target = np.asarray(point, dtype=float).copy()
        xy_norm = float(np.linalg.norm(target[:2]))
        if offset > 0.0 and xy_norm > 1e-9:
            scale = max(0.0, (xy_norm - float(offset)) / xy_norm)
            target[:2] *= scale
        return target

    def target_for_state(self):
        source, destination = self.current_source_and_destination()
        source_approach, destination_approach = (self.source_and_destination_approach_heights())

        if self.state == 'PRE_PICK':
            target = source.copy()
            target[2] += source_approach
            return target

        if self.state == 'PICK':
            return source.copy()

        if self.state == 'LIFT':
            target = source.copy()
            target[2] += self.source_lift_height()
            return target

        if self.state == 'PRE_PLACE':
            # Arrive at the destination XY while keeping exactly the same
            # transport height used after LIFT.  This creates a level,
            # straight A<->B carry segment before the vertical PLACE descent.
            target = destination.copy()
            target[2] += self.transport_height
            return target

        if self.state == 'PLACE':
            target = destination.copy()
            target[2] += self.place_release_height
            return target

        if self.state == 'RETREAT':
            target = destination.copy()
            target[2] += destination_approach
            return target

        raise RuntimeError(f'No target for state {self.state}')

    def pick_place_nominal_velocity(self):
        target = self.target_for_state()
        p_tcp, R_tcp, J = self.kinematics.tcp_pose_and_jacobian(self.q)

        e_p = target - p_tcp
        e_R = orientation_error(R_tcp, self.R_des)

        v_des = self.limit_norm(self.kp_p * e_p, self.max_linear_speed,)
        w_des = self.limit_norm(self.kp_r * e_R, self.max_angular_speed,)

        # The original straight-elbow posture heuristic was removed.
        # The same fixed DLS remains for nominal Cartesian tracking; the
        # whole-Jacobian singularity CBF is enforced in the shared QP.
        twist = np.concatenate([v_des, w_des])
        J_pinv = self.kinematics.damped_pseudoinverse(J, self.dls_lambda)
        qdot_nominal = J_pinv @ twist

        qdot_nominal = np.clip(qdot_nominal, -self.max_speed, self.max_speed)

        return (qdot_nominal, float(np.linalg.norm(e_p)), float(np.linalg.norm(e_R)), p_tcp.copy(),)

    def advance_pick_place_state(self):
        was_carrying = self.carrying_object()
        if self.state_index < len(self.states) - 1:
            self.state_index += 1
            self.state = self.states[self.state_index]
        else:
            self.cycle_count += 1

            if not self.repeat:
                self.finished = True
                self.publish_command(np.zeros(6))
                self.publish_carrying_state()
                return

            self.direction = ('B_TO_A' if self.direction == 'A_TO_B' else 'A_TO_B')

            # Full pick-and-place cycle is complete.  Only here is it safe to
            # discard stale pass-direction state before the opposite task.
            self.reset_avoidance()

            self.state_index = 0
            self.state = self.states[0]

        self.state_enter_time = time.monotonic()
        self.gripper_command_sent = False
        # Independent per-pick CSV classification. Reset at the new LIFT
        # entry and once the payload is released; never reset CBF state.
        if (self.state == 'LIFT' and not was_carrying) or (
            was_carrying and not self.carrying_object()
        ):
            self._payload_transport_monitor_armed = False
        if was_carrying and not self.carrying_object():
            if any(sp.group == 'carried_object' and
                   sp.name == self.active_sphere_name for sp in self.spheres):
                self.reset_avoidance()

        # Do NOT reset avoidance here.
        # The old diagnostic controller intentionally keeps saved_lateral,
        # saved_pass_direction, and active_sphere_name until the obstacle is
        # geometrically passed / safely receding / timed out.  Resetting at a
        # waypoint transition reintroduces the left-right direction flip.
        self.publish_carrying_state()
        self.get_logger().info(f'Next state: {self.state} ({self.direction})')

    # Human avoidance and carried-object activation.

    def carrying_object(self):
        # Keep object until OPEN dwell completes (actual grip is not sensed).
        return self.state in ('LIFT', 'PRE_PLACE', 'PLACE', 'OPEN')

    def publish_carrying_state(self):
        if hasattr(self, 'carried_object_pub'):
            self.carried_object_pub.publish(Bool(data=self.carrying_object()))

    def protect_carried_object_from_table(self):
        if not self.carrying_object() or self.state == 'OPEN':
            return False
        if self.state in ('LIFT', 'PRE_PLACE'):
            return True
        if self.state != 'PLACE':
            return False
        # An intentional release is allowed only within a small XY area
        # around the destination, without ongoing person avoidance.
        if self.avoidance_active:
            return True
        if self.obstacle_position is not None and not self.obstacle_stale():
            # Avoid treating a nearby worker as an authorized touchdown.
            kin = [self.sphere_point_and_jacobian(s) for s in self.spheres]
            if self.most_dangerous_obstacle_sphere(kin)[-1] <= self.activation_distance:
                return True
        tcp_position, _, _ = self.kinematics.tcp_pose_and_jacobian(self.q)
        target_xy = self.target_for_state()[:2]
        return bool(np.linalg.norm(tcp_position[:2] - target_xy)
                    > self.object_place_contact_xy_tolerance)

    def sphere_is_active(self, sphere):
        return sphere.group != 'carried_object' or self.carrying_object()

    def work_table_sphere_is_active(self, sphere):
        if sphere.group == 'carried_object':
            return self.protect_carried_object_from_table()
        return (self.work_table_cbf_enabled and sphere.name not in self.work_table_excluded_spheres)

    def reset_avoidance(self):
        if self.avoidance_active:
            self.get_logger().info('Avoidance finished.')

        self.avoidance_active = False
        self.saved_lateral = None
        self.saved_pass_direction = None
        self.active_sphere_name = None
        self.avoidance_start_time = None

    def choose_lateral_direction(
        self,
        goal_direction: np.ndarray,
        normal_away: np.ndarray,
    ) -> Optional[np.ndarray]:
        del goal_direction

        body_tangent = (
            self.body_avoid_direction
            - np.dot(self.body_avoid_direction, normal_away,)
            * normal_away
        )

        tangent_norm = float(np.linalg.norm(body_tangent))

        if tangent_norm < 1e-8:
            fallback_axes = (
                np.array([0.0, 0.0, 1.0]),
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]),
            )

            for axis in fallback_axes:
                candidate = (axis - np.dot(axis, normal_away) * normal_away)
                candidate_norm = float(np.linalg.norm(candidate))

                if candidate_norm >= 1e-8:
                    body_tangent = candidate
                    tangent_norm = candidate_norm
                    break

        if tangent_norm < 1e-8:
            return None

        lateral = body_tangent / tangent_norm
        lateral = (lateral - np.dot(lateral, normal_away) * normal_away)

        lateral_norm = float(np.linalg.norm(lateral))

        if lateral_norm < 1e-8:
            return None

        return lateral / lateral_norm

    def closest_point_on_human_capsule(self, point):
        """Project onto the legacy capsule axis (a single point when height=0)."""
        if self.obstacle_position is None:
            return np.zeros(3, dtype=float)

        closest = self.obstacle_position.copy()
        closest[2] = float(np.clip(
            point[2],
            self.obstacle_position[2] - self.capsule_half_height,
            self.obstacle_position[2] + self.capsule_half_height,
        ))
        return closest

    def load_collision_spheres(self, config_file):
        """Load the robot collision-sphere model from a YAML file."""
        config_path = str(config_file).strip()
        if not config_path:
            raise ValueError('collision_sphere_config must not be empty')

        if not os.path.isabs(config_path):
            package_share = get_package_share_directory('ur3_cartesian_pick_place')
            config_path = os.path.join(package_share, 'config', config_path)

        with open(config_path, 'r', encoding='utf-8') as stream:
            data = yaml.safe_load(stream) or {}

        entries = data.get('collision_spheres', [])
        if not isinstance(entries, list) or not entries:
            raise ValueError(f'No collision_spheres found in {config_path}')

        spheres = []
        used_names = set()

        for index, item in enumerate(entries):
            if not isinstance(item, dict):
                raise ValueError(f'collision_spheres[{index}] must be a mapping')

            if not bool(item.get('enabled', True)):
                continue

            name = str(item.get('name', f'sphere_{index:02d}'))
            if name in used_names:
                raise ValueError(f'Duplicate collision sphere name: {name}')
            used_names.add(name)
            group = str(item.get('group', 'robot')).strip()
            if group not in ('robot', 'carried_object'):
                raise ValueError(f'{name}: unsupported group {group!r}')

            link_index = int(item['link_index'])
            if link_index < 1 or link_index > 6:
                raise ValueError(f'{name}: link_index must be between 1 and 6')

            radius = float(item['radius'])
            if radius <= 0.0:
                raise ValueError(f'{name}: radius must be positive')

            local_offset = item.get('local_offset', None)
            if local_offset is not None:
                if len(local_offset) != 3:
                    raise ValueError(f'{name}: local_offset must have 3 values')
                local_offset = tuple(float(v) for v in local_offset)
                fraction = float(item.get('fraction', 1.0))
            else:
                fraction = float(item.get('fraction', 1.0))
                if fraction < 0.0 or fraction > 1.0:
                    raise ValueError(f'{name}: fraction must be in [0, 1]')

            spheres.append(
                CollisionSphere(
                    link_index=link_index,
                    radius=radius,
                    name=name,
                    group=group,
                    fraction=fraction,
                    local_offset=local_offset,
                )
            )

        if not spheres:
            raise ValueError(f'All collision spheres are disabled in {config_path}')

        return spheres

    def capsule_distance_data(self, point, robot_radius):
        closest = self.closest_point_on_human_capsule(point)
        delta = point - closest
        distance = float(np.linalg.norm(delta))
        safe_radius = (robot_radius + self.obstacle_radius + self.margin)
        h_value = distance - safe_radius
        return closest, delta, distance, h_value

    def sphere_point_and_jacobian(self, sphere):
        frames = self.kinematics.frames(self.q)
        link_index = sphere.link_index

        if sphere.local_offset is None:
            p_previous = frames[link_index - 1][:3, 3]
            p_current = frames[link_index][:3, 3]
            point = (p_previous + sphere.fraction * (p_current - p_previous))
        else:
            offset_h = np.array([
                sphere.local_offset[0],
                sphere.local_offset[1],
                sphere.local_offset[2],
                1.0,
            ])
            point = (frames[link_index] @ offset_h)[:3]

        jacobian = np.zeros((3, 6))

        for joint_index in range(link_index):
            origin = frames[joint_index][:3, 3]
            axis = frames[joint_index][:3, 2]
            jacobian[:, joint_index] = np.cross(axis, point - origin)

        Rfix = np.diag([-1.0, -1.0, 1.0])
        return Rfix @ point, Rfix @ jacobian

    def most_dangerous_obstacle_sphere(self, sphere_kinematics):
        best_index = next((i for i, sp in enumerate(self.spheres) if self.sphere_is_active(sp)), 0,)
        best_h = np.inf

        for index, (sphere, (point, _),) in enumerate(zip(self.spheres, sphere_kinematics)):
            if not self.sphere_is_active(sphere):
                continue
            _, _, _, h_value = (self.capsule_distance_data( point, sphere.radius ))
            if h_value < best_h:
                best_h = h_value
                best_index = index

        sphere = self.spheres[best_index]
        point, jacobian = sphere_kinematics[best_index]

        return (best_index, sphere, point, jacobian, float(best_h),)

    def avoidance_nominal_velocity(self, sphere_kinematics, qdot_joint_nominal,):
        """Original diagnostic avoidance logic; only nominal source is replaced."""

        if self.obstacle_position is None:
            self.reset_avoidance()
            return (qdot_joint_nominal, 0.0, 'none', 0.0,)

        (
            min_index,
            min_sphere,
            min_point,
            min_jacobian,
            min_h,
        ) = self.most_dangerous_obstacle_sphere(sphere_kinematics)

        if (
            self.avoidance_active
            and self.active_sphere_name is not None
            and any(s.name == self.active_sphere_name and self.sphere_is_active(s)
                    for s in self.spheres)
        ):
            active_index = next(
                (
                    index
                    for index, candidate
                    in enumerate(self.spheres)
                    if candidate.name == self.active_sphere_name
                    and self.sphere_is_active(candidate)
                ),
                min_index,
            )
            sphere = self.spheres[active_index]
            point, jacobian = (sphere_kinematics[active_index])
        else:
            sphere = min_sphere
            point = min_point
            jacobian = min_jacobian

        (closest_obstacle_point, delta, distance, _,) = self.capsule_distance_data(point, sphere.radius)

        if distance < 1e-8:
            return (np.zeros(6), 1.0, sphere.name, np.inf,)

        safe_radius = (sphere.radius + self.obstacle_radius + self.margin)
        start_distance = (safe_radius + self.activation_distance)

        normal_away = delta / distance

        point_goal_velocity = (jacobian @ qdot_joint_nominal)

        relative_velocity = (point_goal_velocity - self.obstacle_velocity)
        distance_rate = float(np.dot(normal_away, relative_velocity))
        closing_speed = max(0.0, -distance_rate)

        goal_speed = float(np.linalg.norm(point_goal_velocity))

        if goal_speed >= 1e-6:
            goal_direction = (point_goal_velocity / goal_speed)
        elif closing_speed > 1e-6:
            obstacle_speed = float(np.linalg.norm( self.obstacle_velocity ))
            if obstacle_speed >= 1e-6:
                goal_direction = (-self.obstacle_velocity / obstacle_speed)
            else:
                goal_direction = (normal_away.copy())
        else:
            goal_direction = (normal_away.copy())

        should_start = (
            not self.avoidance_active
            and distance < start_distance
            and closing_speed > 0.005
        )

        if should_start:
            lateral = (self.choose_lateral_direction( goal_direction, normal_away, ))

            if lateral is not None:
                self.avoidance_active = True
                self.active_sphere_name = (min_sphere.name)
                self.saved_lateral = (lateral.copy())
                self.saved_pass_direction = (goal_direction.copy())
                self.avoidance_start_time = (self.get_clock().now())

                sphere = min_sphere
                point = min_point
                jacobian = min_jacobian

                (closest_obstacle_point, delta, distance, _,) = self.capsule_distance_data(point, sphere.radius)

                safe_radius = (sphere.radius + self.obstacle_radius + self.margin)
                start_distance = (safe_radius + self.activation_distance)

                self.get_logger().info(
                    'Avoidance started. '
                    f'sphere={sphere.name}, '
                    f'h={min_h:.3f}, '
                    f'distance={distance:.3f}, '
                    f'closing_speed={closing_speed:.3f}'
                )

        if (self.avoidance_active and self.saved_pass_direction is not None):
            passed_projection = float(
                np.dot(point - closest_obstacle_point, self.saved_pass_direction,)
            )
            safely_clear = (distance > safe_radius + self.avoidance_release_margin)
            obstacle_passed = (passed_projection > self.avoidance_pass_margin)

            obstacle_receding = (distance_rate > self.avoidance_receding_speed)

            moving_obstacle_clear = (safely_clear and obstacle_receding)

            timed_out = False

            if self.avoidance_start_time is not None:
                avoidance_duration = (
                    self.get_clock().now()
                    - self.avoidance_start_time
                ).nanoseconds * 1e-9

                timed_out = (avoidance_duration > self.max_avoidance_duration)

            if (( safely_clear and obstacle_passed ) or moving_obstacle_clear or timed_out):
                if timed_out:
                    self.get_logger().warning(
                        'Avoidance timeout; resetting saved lateral direction.'
                    )
                self.reset_avoidance()

        if (
            not self.avoidance_active
            or self.saved_lateral is None
            or self.saved_pass_direction is None
        ):
            return (qdot_joint_nominal, 0.0, min_sphere.name, closing_speed,)

        distance_ratio = float(
            np.clip((start_distance - distance) / max(self.activation_distance, 1e-6,), 0.0, 1.0,)
        )

        closing_ratio = float(
            np.clip(closing_speed / max( self.closing_speed_reference, 1e-6, ), 0.0, 1.0,)
        )

        avoid_ratio = float(np.clip( max( distance_ratio, closing_ratio, ), 0.0, 1.0, ))

        if (distance >= start_distance and closing_speed <= 0.005):
            avoid_ratio = 0.0

        cartesian_avoid_velocity = (self.avoid_speed * avoid_ratio * self.saved_lateral)

        damping_matrix = (self.dls_damping ** 2) * np.eye(3)

        try:
            qdot_avoid = (
                jacobian.T
                @ np.linalg.solve(jacobian @ jacobian.T + damping_matrix, cartesian_avoid_velocity,)
            )
        except np.linalg.LinAlgError:
            return (qdot_joint_nominal, avoid_ratio, sphere.name, closing_speed,)

        qdot_nominal = np.clip(qdot_joint_nominal + qdot_avoid, -self.max_speed, self.max_speed,)

        return (qdot_nominal, avoid_ratio, sphere.name, closing_speed,)

    def base_plate_distance_data(self, point, sphere_radius):
        """Closest-point distance from one collision sphere to local base plate."""
        point = np.asarray(point, dtype=float)

        half_x = 0.5 * self.base_plate_size_x
        half_y = 0.5 * self.base_plate_size_y

        closest_xy = np.array([
            np.clip(point[0], -half_x, half_x),
            np.clip(point[1], -half_y, half_y),
        ], dtype=float)

        rho = float(np.linalg.norm(closest_xy))
        if rho < self.base_mount_radius:
            if rho < 1e-9:
                closest_xy = np.array([self.base_mount_radius, 0.0], dtype=float,)
            else:
                closest_xy = (closest_xy * (self.base_mount_radius / rho))

        closest = np.array([ closest_xy[0], closest_xy[1], self.base_plate_height, ], dtype=float)

        delta = point - closest
        distance = float(np.linalg.norm(delta))
        h_plate = (distance - float(sphere_radius) - self.base_plate_margin)

        return closest, delta, distance, h_plate

    def work_table_distance_data(self, point, sphere_radius):
        point = np.asarray(point, dtype=float)
        closest = np.array([
            np.clip(point[0], self.work_table_center_x - 0.5 * self.work_table_size_x,
                    self.work_table_center_x + 0.5 * self.work_table_size_x),
            np.clip(point[1], self.work_table_center_y - 0.5 * self.work_table_size_y,
                    self.work_table_center_y + 0.5 * self.work_table_size_y),
            self.work_table_height,
        ], dtype=float)
        delta = point - closest
        euclidean = float(np.linalg.norm(delta))
        inside = (
            abs(point[0] - self.work_table_center_x) <= 0.5 * self.work_table_size_x
            and abs(point[1] - self.work_table_center_y) <= 0.5 * self.work_table_size_y
        )
        distance = float(point[2] - self.work_table_height) if inside else euclidean
        return closest, delta, distance, (distance - float(sphere_radius) - self.work_table_margin)

    def object_table_clearance(self, q):
        # Same link-6 sphere positions / finite table geometry used by CBFpy.
        saved_q = self.q
        try:
            self.q = np.asarray(q, dtype=float)
            return min(
                self.work_table_distance_data(
                    self.sphere_point_and_jacobian(self.spheres[index])[0],
                    self.spheres[index].radius,
                )[-1]
                for index in self.object_sphere_indices
            )
        finally:
            self.q = saved_q

    def guarded_object_table_command(self, qdot):
        # Diagnostic flag only. It records when the existing prediction guard
        # replaces the QP output with a zero-velocity command.
        self.payload_table_command_blocked = False
        if not (self.object_table_command_guard_enabled
                and self.work_table_cbf_enabled
                and self.object_sphere_indices
                and self.protect_carried_object_from_table()):
            return qdot
        current = self.object_table_clearance(self.q)
        lookahead = max(self.dt, self.object_table_guard_lookahead_s)
        prediction = self.object_table_clearance(self.q + lookahead * qdot)
        # If already too close, allow recovery but never allow worsening.
        # If clear, block a command predicted to penetrate into negative h.
        if (prediction < 0.0 and prediction < current - 1e-5):
            self.payload_table_command_blocked = True
            self.get_logger().warning(
                f'Payload-table motion guard: h={current:.4f}, '
                f'predicted={prediction:.4f}; sending zero joint velocity'
            )
            return np.zeros(6, dtype=float)
        return qdot

    def singularity_metrics(self, q):
        """Yoshikawa mu from the SAME 6x6 TCP Jacobian used by DLS.

        mu has mixed Jacobian units, so the threshold is robot/model-specific.
        """
        _, _, J = self.kinematics.tcp_pose_and_jacobian(np.asarray(q, dtype=float))
        # abs(det) == product of the six singular values for a square J.
        mu = abs(float(np.linalg.det(J)))
        sigma_min = float(np.linalg.svd(J, compute_uv=False)[-1])
        h = mu / self.singularity_manipulability_min - 1.0
        return mu, sigma_min, h

    def guarded_singularity_command(self, qdot):
        """Last-resort check after relaxed CBF-QP and table command guard.

        Stop a command predicted to cross the threshold or to worsen an
        already unsafe manipulability. This cannot guarantee hardware safety
        under latency; it is an extra layer above the CBF-QP, not a proof.
        """
        self.singularity_command_blocked = False
        if not (self.singularity_cbf_enabled and self.singularity_command_guard_enabled):
            return qdot
        horizon = max(self.dt, self.singularity_command_lookahead_s)
        mu_pred, _, h_pred = self.singularity_metrics(
            self.q + horizon * np.asarray(qdot, dtype=float)
        )
        if not np.isfinite(mu_pred):
            self.singularity_command_blocked = True
        elif h_pred < 0.0 and h_pred < self.singularity_h - 1.0e-5:
            self.singularity_command_blocked = True
        if self.singularity_command_blocked:
            self.get_logger().warning(
                f'Singularity command guard: mu={self.singularity_mu:.7g}, '
                f'predicted_mu={mu_pred:.7g}, '
                f'min={self.singularity_manipulability_min:.7g}; '
                'commanding zero velocity'
            )
            return np.zeros(6, dtype=float)
        return qdot

    # CBFpy obstacle + local base-plate + WORK TABLE diagnostics.

    def build_cbf_constraints(self, sphere_kinematics):
        a_rows = []
        b_rows = []
        row_groups = []  # CSV-only; never passed to CBFpy
        obstacle_h_values = []
        floor_h_values = []
        obstacle_active_count = 0
        floor_active_count = 0
        payload_table_live = self.protect_carried_object_from_table()

        for sphere, (point, jacobian,) in zip(self.spheres, sphere_kinematics,):
            if not self.sphere_is_active(sphere):
                continue

            if self.obstacle_position is not None:
                (_, delta, center_distance, h_obs,) = self.capsule_distance_data(point, sphere.radius,)

                obstacle_h_values.append(h_obs)

                if (center_distance > 1e-8 and h_obs <= self.activation_distance):
                    normal = (delta / center_distance)
                    a_row = normal @ jacobian
                    b_value = (
                        float(np.dot( normal, self.obstacle_velocity, ))
                        - self.gamma * h_obs
                    )
                    a_rows.append(a_row)
                    b_rows.append(b_value)
                    row_groups.append('human')
                    obstacle_active_count += 1

            if self.base_plate_cbf_enabled:
                (_, plate_delta, plate_distance, h_floor,) = self.base_plate_distance_data(point, sphere.radius,)
                floor_h_values.append(h_floor)

                if (h_floor <= self.base_plate_activation_distance):
                    if plate_distance > 1e-8:
                        plate_normal = (plate_delta / plate_distance)
                    else:
                        # At an exact surface coincidence, use upward normal.
                        plate_normal = np.array([0.0, 0.0, 1.0], dtype=float,)

                    a_row = plate_normal @ jacobian
                    b_value = (-self.base_plate_gamma * h_floor)
                    a_rows.append(a_row)
                    b_rows.append(b_value)
                    row_groups.append('base_plate')
                    floor_active_count += 1

            if self.work_table_cbf_enabled and (
                (payload_table_live if sphere.group == 'carried_object'
                 else sphere.name not in self.work_table_excluded_spheres)
            ):
                _, delta_table, table_distance, h_table = (
                    self.work_table_distance_data(point, sphere.radius)
                )
                floor_h_values.append(h_table)
                # This matches the local signed-distance gradient used in
                # the JAX CBF; these diagnostic rows are not fed to the QP.
                if h_table <= self.base_plate_activation_distance:
                    inside_xy = (
                        abs(point[0] - self.work_table_center_x)
                        <= 0.5 * self.work_table_size_x
                        and abs(point[1] - self.work_table_center_y)
                        <= 0.5 * self.work_table_size_y
                    )
                    if inside_xy or abs(table_distance) < 1e-8:
                        table_normal = np.array([0.0, 0.0, 1.0])
                    else:
                        table_normal = delta_table / table_distance
                    a_rows.append(table_normal @ jacobian)
                    b_rows.append(-self.work_table_gamma * h_table)
                    row_groups.append('payload_table' if sphere.group == 'carried_object'
                                      else 'robot_table')
                    floor_active_count += 1

        minimum_h = (min(obstacle_h_values) if obstacle_h_values else np.inf)
        minimum_floor_h = (min(floor_h_values) if floor_h_values else np.inf)

        if a_rows:
            return (
                np.asarray(a_rows, dtype=float),
                np.asarray(b_rows, dtype=float),
                minimum_h,
                minimum_floor_h,
                obstacle_active_count,
                floor_active_count,
                row_groups,
            )

        return (np.zeros((0, 6)), np.zeros(0), minimum_h, minimum_floor_h, 0, 0, [],)

    def solve_qp(self, qdot_nominal):
        """Bound the reference, run CBFpy, then clip output to joint-speed limits.

        The acceleration bound is applied to the reference before the QP;
        the final output clipping here enforces only the speed bound.
        """
        maximum_delta = (self.max_acc * self.dt)
        lower = np.maximum(-self.max_speed, self.previous_command - maximum_delta,)
        upper = np.minimum(self.max_speed, self.previous_command + maximum_delta,)

        bounded_nominal = np.clip(qdot_nominal, lower, upper,)
        # CSV-only diagnostics; no change to the optimization or command.
        self._diag_qdot_bounded = np.asarray(bounded_nominal, dtype=float).copy()
        self._diag_qdot_qp_raw = np.full(6, np.nan, dtype=float)

        if (self.obstacle_position is None or self.obstacle_stale()):
            obstacle_position = np.asarray([1.0e3, 1.0e3, 1.0e3], dtype=float,)
            obstacle_velocity = np.zeros(3, dtype=float)
        else:
            obstacle_position = (self.obstacle_position)
            obstacle_velocity = (self.obstacle_velocity)

        z = np.concatenate([
            self.q,
            obstacle_position,
            [float(self.carrying_object()), float(self.protect_carried_object_from_table())],
        ])

        try:
            start = time.perf_counter()

            solution = self.cbf_safety_filter(
                jnp.asarray(z, dtype=jnp.float64,),
                jnp.asarray(bounded_nominal, dtype=jnp.float64,),
                jnp.asarray(obstacle_velocity, dtype=jnp.float64,),
            )

            solution = (jax.block_until_ready( solution ))
            qp_ms = (time.perf_counter() - start) * 1000.0

            result = np.asarray(solution, dtype=float,).reshape(6)

        except Exception as error:
            self.get_logger().error(f'CBFpy safety filter error: {error}')
            return (np.zeros(6, dtype=float), -1, np.nan,)

        if not np.all(np.isfinite(result)):
            self.get_logger().warning('CBFpy returned NaN/Inf; commanding zero velocity.')
            return (np.zeros(6, dtype=float), -1, qp_ms,)

        result = np.clip(result, -self.max_speed, self.max_speed,)
        self._diag_qdot_qp_raw = result.copy()

        return result, 1, qp_ms

    def publish_command(self, command):
        command = np.asarray(command, dtype=float).reshape(6)
        command = np.clip(command, -self.max_speed, self.max_speed,)
        self.previous_command = command.copy()

        msg = Float64MultiArray()
        msg.data = [float(value) for value in command]
        self.command_pub.publish(msg)

    # Collision geometry, work surfaces and avoidance visualization.

    def make_sphere_marker(self, marker_id, namespace, position, radius, rgba,):
        marker = Marker()
        marker.header.frame_id = (self.marker_frame)
        marker.header.stamp = (self.get_clock().now().to_msg())
        marker.ns = namespace
        marker.id = int(marker_id)
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = float(position[0])
        marker.pose.position.y = float(position[1])
        marker.pose.position.z = float(position[2])
        marker.pose.orientation.w = 1.0

        diameter = 2.0 * radius
        marker.scale.x = diameter
        marker.scale.y = diameter
        marker.scale.z = diameter

        marker.color.r = float(rgba[0])
        marker.color.g = float(rgba[1])
        marker.color.b = float(rgba[2])
        marker.color.a = float(rgba[3])
        return marker

    def make_capsule_cylinder_marker(self, marker_id, namespace, radius, half_height, rgba,):
        marker = Marker()
        marker.header.frame_id = self.marker_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = namespace
        marker.id = int(marker_id)
        marker.type = Marker.CYLINDER
        marker.action = Marker.ADD
        marker.pose.position.x = float(self.obstacle_position[0])
        marker.pose.position.y = float(self.obstacle_position[1])
        marker.pose.position.z = float(self.obstacle_position[2])
        marker.pose.orientation.w = 1.0
        marker.scale.x = 2.0 * float(radius)
        marker.scale.y = 2.0 * float(radius)
        marker.scale.z = 2.0 * float(half_height)
        marker.color.r = float(rgba[0])
        marker.color.g = float(rgba[1])
        marker.color.b = float(rgba[2])
        marker.color.a = float(rgba[3])
        return marker

    def append_capsule_markers(self, markers, base_id, namespace, radius, half_height, rgba,):
        # Vertical capsule = cylinder + upper/lower hemispherical caps.
        # In RViz the caps are represented by full spheres centered at
        # the cylinder endpoints, producing the same rounded capsule
        # appearance used by the previous human-CBF controller.
        markers.markers.append(
            self.make_capsule_cylinder_marker(base_id, namespace, radius, half_height, rgba,)
        )

        for offset, sign in ((1, -1.0), (2, 1.0)):
            cap_position = np.asarray(self.obstacle_position, dtype=float,).copy()
            cap_position[2] += sign * float(half_height)
            markers.markers.append(
                self.make_sphere_marker(base_id + offset, namespace, cap_position, radius, rgba,)
            )

    def make_base_plate_marker(self):
        """Visualize the finite local plate used by the plate CBF."""
        marker = Marker()
        marker.header.frame_id = self.marker_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'base_plate_cbf'
        marker.id = 200
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        marker.pose.position.x = 0.0
        marker.pose.position.y = 0.0
        # Thin slab whose top surface coincides with base_plate_height.
        marker.pose.position.z = self.base_plate_height - 0.0025
        marker.pose.orientation.w = 1.0
        marker.scale.x = self.base_plate_size_x
        marker.scale.y = self.base_plate_size_y
        marker.scale.z = 0.005
        marker.color.r = 0.9
        marker.color.g = 0.65
        marker.color.b = 0.1
        marker.color.a = 0.30
        return marker

    def make_work_table_marker(self):
        """Visualize the finite work-table surface used by the CBF."""
        marker = Marker()
        marker.header.frame_id = self.marker_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'work_table_cbf'
        marker.id = 201
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        marker.pose.position.x = self.work_table_center_x
        marker.pose.position.y = self.work_table_center_y
        marker.pose.position.z = self.work_table_height - 0.0025
        marker.pose.orientation.w = 1.0
        marker.scale.x = self.work_table_size_x
        marker.scale.y = self.work_table_size_y
        marker.scale.z = 0.005
        marker.color.r = 0.20
        marker.color.g = 0.55
        marker.color.b = 1.00
        marker.color.a = 0.25
        return marker

    def publish_visualization(self, sphere_positions, minimum_h=np.inf,):
        # IMPORTANT: everything is published in ONE MarkerArray topic.
        # In RViz add only /cbf_controller_markers as MarkerArray to see
        # robot/payload spheres and the configured human-input geometry.
        markers = MarkerArray()


        if self.base_plate_cbf_enabled:
            markers.markers.append(self.make_base_plate_marker())

        if self.work_table_cbf_enabled:
            markers.markers.append(self.make_work_table_marker())

        # RViz uses one persistent ID per sphere, deleting carried-object
        # markers when OPEN completes (no ghost spheres left on screen).
        for index, (sphere, point) in enumerate(zip(self.spheres, sphere_positions)):
            if sphere.group == 'carried_object' and not self.carrying_object():
                marker = Marker()
                marker.header.frame_id = self.marker_frame
                marker.ns = 'cbf_payload_spheres'
                marker.id = 100 + index
                marker.action = Marker.DELETE
            else:
                marker = self.make_sphere_marker(
                    100 + index,
                    'cbf_payload_spheres' if sphere.group == 'carried_object'
                    else 'cbf_robot_spheres',
                    point,
                    sphere.radius,
                    (0.0, 0.55, 1.0, 0.62) if sphere.group == 'carried_object'
                    else (0.0, 1.0, 0.0, 0.70),
                )
            markers.markers.append(marker)

        if (self.obstacle_position is not None and not self.obstacle_stale()):
            # Human-input marker: capsule helper; zero radius/height in this YAML.
            self.append_capsule_markers(
                markers=markers,
                base_id=0,
                namespace='cbf_human_capsule',
                radius=self.obstacle_radius,
                half_height=self.capsule_half_height,
                rgba=(1.0, 0.0, 0.0, 0.72),
            )

            if self.show_safe_region:
                # Visualization uses the largest robot sphere so one
                # conservative capsule can represent the safe region.
                # The actual CBF still uses each sphere's own radius.
                max_robot_radius = max(
                    sphere.radius for sphere in self.spheres
                    if self.sphere_is_active(sphere)
                )
                safe_radius = (self.obstacle_radius + max_robot_radius + self.margin)
                safe_rgba = ((1.0, 0.0, 0.0, 0.20) if minimum_h <= 0.0 else (1.0, 0.75, 0.0, 0.13))
                self.append_capsule_markers(
                    markers=markers,
                    base_id=10,
                    namespace='cbf_safe_capsule',
                    radius=safe_radius,
                    half_height=self.capsule_half_height,
                    rgba=safe_rgba,
                )

        self.marker_pub.publish(markers)

    # Main loop.

    def control_loop(self):
        # Redundant periodic status for subscriber reconnection/late startup.
        self.publish_carrying_state()
        if self.q is None or self.finished:
            return

        elapsed = (self.get_clock().now() - self.start_time).nanoseconds * 1e-9

        if elapsed < self.startup_hold:
            self.previous_command[:] = 0.0
            msg = Float64MultiArray()
            msg.data = [0.0] * 6
            self.command_pub.publish(msg)
            return

        # Stop arm while opening/closing gripper.
        if self.state == 'CLOSE':
            self.publish_command(np.zeros(6))

            if not self.gripper_command_sent:
                self.gripper.close(self.gripper_close_position)
                self.gripper_command_sent = True

            if (time.monotonic() - self.state_enter_time >= self.close_dwell):
                self.advance_pick_place_state()

            return

        if self.state == 'OPEN':
            self.publish_command(np.zeros(6))

            if not self.gripper_command_sent:
                self.gripper.open(self.gripper_open_position)
                self.gripper_command_sent = True

            if (time.monotonic() - self.state_enter_time >= self.open_dwell):
                self.advance_pick_place_state()

            return

        final_control_start_perf_ns = time.perf_counter_ns()

        # Geometric waypoints should blend into one another instead of
        # inserting a zero-velocity command at every state boundary.  Recompute
        # the next target immediately in the same 50 Hz callback.
        for _ in range(8):
            (
                qdot_pickplace,
                position_error,
                orientation_error_norm,
                tcp_position,
            ) = self.pick_place_nominal_velocity()

            if self.state in ('PICK', 'PLACE'):
                state_position_tolerance = self.contact_position_tolerance
            else:
                state_position_tolerance = self.position_tolerance

            reached_waypoint = (
                position_error <= state_position_tolerance
                and orientation_error_norm
                <= self.orientation_tolerance
            )

            # LIFT transition: an already-raised payload must not descend
            # just to reach a nominal transport Z within a 3 mm 3-D norm.
            # Only relax the upward Z error.  Keep the minimum attained
            # lift height, the XY/orientation accuracy and the payload/table
            # safety constraint.  PICK/PLACE contact tolerances are unchanged.
            if self.state == 'LIFT':
                target = self.target_for_state()
                xy_error = float(np.linalg.norm( tcp_position[:2] - target[:2] ))
                z_error = float(tcp_position[2] - target[2])
                payload_table_safe = (
                    not (self.work_table_cbf_enabled and self.object_sphere_indices)
                    or self.object_table_clearance(self.q) > 0.0
                )
                reached_waypoint = (
                    xy_error <= self.lift_xy_tolerance
                    and -self.lift_z_below_tolerance <= z_error
                    <= self.lift_z_above_tolerance
                    and orientation_error_norm <= self.orientation_tolerance
                    and not self.avoidance_active
                    and payload_table_safe
                )

            # PRE_PLACE 도착 판정: XY와 Z 오차 분리
            if self.state == 'PRE_PLACE':
                target = self.target_for_state()

                xy_error = np.linalg.norm(tcp_position[:2] - target[:2])
                z_error = tcp_position[2] - target[2]

                reached_waypoint = (
                    xy_error <= self.pre_place_xy_tolerance
                    and -self.pre_place_z_below_tolerance <= z_error
                    <= self.pre_place_z_above_tolerance
                    and orientation_error_norm <= self.orientation_tolerance
                    and not self.avoidance_active
                )

            if not reached_waypoint:
                break

            if self.state in self.continuous_waypoint_states:
                self.advance_pick_place_state()
                continue

            self.publish_command(np.zeros(6))
            self.advance_pick_place_state()
            return
        else:
            self.get_logger().warning(
                'Too many waypoint transitions in one control cycle; holding.'
            )
            self.publish_command(np.zeros(6))
            return

        final_fk_start_perf_ns = time.perf_counter_ns()
        sphere_kinematics = [self.sphere_point_and_jacobian( sphere ) for sphere in self.spheres]
        sphere_positions = [point for point, _ in sphere_kinematics]
        final_fk_elapsed_ns = time.perf_counter_ns() - final_fk_start_perf_ns

        if (self.obstacle_position is None or self.obstacle_stale()):
            self.reset_avoidance()
            qdot_nominal = qdot_pickplace
            avoid_ratio = 0.0
            avoid_sphere_name = 'none'
            closing_speed = 0.0
        else:
            (
                qdot_nominal,
                avoid_ratio,
                avoid_sphere_name,
                closing_speed,
            ) = self.avoidance_nominal_velocity(sphere_kinematics, qdot_pickplace,)

        final_cbf_diag_start_perf_ns = time.perf_counter_ns()
        (
            diag_A,
            diag_b,
            minimum_h,
            minimum_floor_h,
            obstacle_active_count,
            floor_active_count,
            diag_row_groups,
        ) = self.build_cbf_constraints(sphere_kinematics)
        self._diag_geometric_A = diag_A
        self._diag_geometric_b = diag_b
        self._diag_row_groups = diag_row_groups
        final_cbf_diag_elapsed_ns = (time.perf_counter_ns() - final_cbf_diag_start_perf_ns)

        (
            self.singularity_mu,
            self.singularity_sigma_min,
            self.singularity_h,
        ) = self.singularity_metrics(self.q)

        (qdot_safe, qp_status, qp_ms,) = self.solve_qp(qdot_nominal)

        qdot_safe = self.guarded_object_table_command(qdot_safe)
        qdot_safe = self.guarded_singularity_command(qdot_safe)
        self.publish_command(qdot_safe)
        # The obstacle stamp is the camera/depth source time carried through
        # PointCloud2 -> /obstacle_position.  It may be reused for several
        # 50-Hz controller cycles; the recorder selects the first matching one.
        final_controller_event = Int64MultiArray()
        final_controller_event.data = [
            int(self.final_latency_obstacle_stamp_ns)
                if self.obstacle_position is not None
                and not self.obstacle_stale() else 0,
            int(self.get_clock().now().nanoseconds),
            int(time.perf_counter_ns() - final_control_start_perf_ns),
            int(final_fk_elapsed_ns),
            int(final_cbf_diag_elapsed_ns),
            int(round(float(qp_ms) * 1_000_000.0))
                if np.isfinite(qp_ms) else -1,
            int(sum(self.sphere_is_active(sp) for sp in self.spheres)),
            int(bool(self.carrying_object())),
            int(qp_status),
        ]
        self.final_latency_controller_pub.publish(final_controller_event)

        hmsg = Float64()
        hmsg.data = float(min( minimum_h, minimum_floor_h, ))
        self.min_h_pub.publish(hmsg)

        active_msg = Int32()
        active_msg.data = int(
            obstacle_active_count
            + floor_active_count
            + int(self.singularity_cbf_enabled and self.singularity_h <= 0.5)
        )
        self.active_pub.publish(active_msg)

        status_msg = Int32()
        status_msg.data = int(qp_status)
        self.qp_status_pub.publish(status_msg)

        qptime_msg = Float64()
        qptime_msg.data = float(qp_ms)
        self.qp_time_pub.publish(qptime_msg)

        self.publish_visualization(sphere_positions, minimum_h,)

        self.write_csv_log(
            elapsed=elapsed,
            position_error=position_error,
            orientation_error_norm=orientation_error_norm,
            minimum_h=minimum_h,
            minimum_floor_h=minimum_floor_h,
            avoid_ratio=avoid_ratio,
            avoid_sphere_name=avoid_sphere_name,
            closing_speed=closing_speed,
            obstacle_active_count=obstacle_active_count,
            floor_active_count=floor_active_count,
            qp_status=qp_status,
            qp_ms=qp_ms,
            qdot_pickplace=qdot_pickplace,
            qdot_nominal=qdot_nominal,
            qdot_safe=qdot_safe,
            tcp_position=tcp_position,
        )

        if (int(elapsed * 2.0) != int( ( elapsed - self.dt ) * 2.0 )):
            qdot_diff = float(np.linalg.norm( qdot_safe - qdot_pickplace ))

            self.get_logger().info(
                f'state={self.state}, '
                f'dir={self.direction}, '
                f'avoidance={int(self.avoidance_active)}, '
                f'avoid_sphere={avoid_sphere_name}, '
                f'avoid_ratio={avoid_ratio:.2f}, '
                f'closing_speed={closing_speed:.3f}, '
                f'h_obs={minimum_h:.3f}, '
                f'h_floor={minimum_floor_h:.3f}, '
                f'qp={qp_status}, '
                f'qdot_diff={qdot_diff:.4f}, '
                f'qp_time={qp_ms:.2f} ms, '
                f'sing_mu={self.singularity_mu:.7g}, '
                f'sing_h={self.singularity_h:.3f}, '
                f'sing_blocked={int(self.singularity_command_blocked)}, '
                f'active_sphere={self.active_sphere_name}, '
                f'target={np.round(self.target_for_state(), 3).tolist()}'
            )


def main(args=None):
    rclpy.init(args=args)
    node = PickPlaceOldAvoidanceCBFController()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.publish_command(np.zeros(6))
        except Exception:
            pass

        try:
            node.close_csv_log()
        except Exception:
            pass

        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
