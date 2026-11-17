import numpy as np


def _dh(a, alpha, d, theta):
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ], dtype=float)


def rotation_matrix_to_quaternion(R):
    R = np.asarray(R, dtype=float)
    tr = np.trace(R)

    if tr > 0.0:
        S = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S

    q = np.array([x, y, z, w], dtype=float)
    return q / np.linalg.norm(q)


def quaternion_to_rotation_matrix(q):
    x, y, z, w = np.asarray(q, dtype=float)
    n = np.linalg.norm([x, y, z, w])
    if n < 1e-12:
        return np.eye(3)
    x, y, z, w = np.array([x, y, z, w]) / n

    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=float)


def orientation_error(R_current, R_desired):
    return 0.5 * (
        np.cross(R_current[:, 0], R_desired[:, 0]) +
        np.cross(R_current[:, 1], R_desired[:, 1]) +
        np.cross(R_current[:, 2], R_desired[:, 2])
    )


class UR3Kinematics:
    def __init__(self, tcp_offset_xyz=(0.0, 0.0, 0.160)):
        self.a = np.array([0.0, -0.24365, -0.21325, 0.0, 0.0, 0.0])
        self.d = np.array([0.1519, 0.0, 0.0, 0.11235, 0.08535, 0.0819])
        self.alpha = np.array([ np.pi / 2.0, 0.0, 0.0, np.pi / 2.0, -np.pi / 2.0, 0.0 ])
        self.tcp_offset_xyz = np.array(tcp_offset_xyz, dtype=float)
        self.R_base_from_dh = np.diag([-1.0, -1.0, 1.0])

    def frames(self, q):
        T = np.eye(4)
        frames = [T.copy()]
        for i in range(6):
            T = T @ _dh(self.a[i], self.alpha[i], self.d[i], q[i])
            frames.append(T.copy())
        return frames

    def tcp_pose_and_jacobian(self, q):
        frames = self.frames(np.asarray(q, dtype=float))
        T_tool = frames[6]
        p_tool = T_tool[:3, 3]
        R_tool = T_tool[:3, :3]
        p_tcp_dh = p_tool + R_tool @ self.tcp_offset_xyz

        Jv_dh = np.zeros((3, 6))
        Jw_dh = np.zeros((3, 6))
        for i in range(6):
            o_i = frames[i][:3, 3]
            z_i = frames[i][:3, 2]
            Jv_dh[:, i] = np.cross(z_i, p_tcp_dh - o_i)
            Jw_dh[:, i] = z_i

        p_tcp = self.R_base_from_dh @ p_tcp_dh
        R_tcp = self.R_base_from_dh @ R_tool
        Jv = self.R_base_from_dh @ Jv_dh
        Jw = self.R_base_from_dh @ Jw_dh
        return p_tcp, R_tcp, np.vstack([Jv, Jw])

    @staticmethod
    def damped_pseudoinverse(J, damping=0.02):
        lam2 = float(damping) ** 2
        return J.T @ np.linalg.inv(J @ J.T + lam2 * np.eye(J.shape[0]))
