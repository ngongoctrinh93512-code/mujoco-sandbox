"""Geometric SE(3) cascade position & attitude controller with live variable-mass adaptation.

Adapted from Zhushan MuJoCo V5 (src/control/se3_controller.py) and upgraded for
continuously depleting hopper/tank payload mass during agricultural spreading & spraying.
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np


def quat_wxyz_to_rotmat(quat_wxyz: Sequence[float]) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


class SE3FlightController:
    """Geometric SO(3)/SE(3) trajectory tracker for heavy agricultural coaxial multirotors."""

    def __init__(
        self,
        max_tilt_deg: float = 25.0,
        max_thrust_N: float = 4200.0,
        inertia_diag: Sequence[float] = (16.0, 16.0, 28.0),
    ) -> None:
        self.g = 9.81
        self.kp_pos = np.array([2.2, 2.2, 4.8], dtype=np.float64)
        self.kv_pos = np.array([2.9, 2.9, 4.2], dtype=np.float64)
        self.k_R = np.array([56.0, 56.0, 22.0], dtype=np.float64)
        self.k_omega = np.array([14.0, 14.0, 8.5], dtype=np.float64)
        self.inertia = np.asarray(inertia_diag, dtype=np.float64).reshape(3)
        self.max_tilt_deg = float(max_tilt_deg)
        self._tan_max_tilt = math.tan(math.radians(self.max_tilt_deg))
        self.max_thrust_N = float(max_thrust_N)
        self.max_torque_Nm = np.array([750.0, 750.0, 350.0], dtype=np.float64)

    def compute_control(
        self,
        pos: Sequence[float],
        quat_wxyz: Sequence[float],
        vel: Sequence[float],
        angvel_body: Sequence[float],
        pos_des: Sequence[float],
        vel_des: Sequence[float],
        acc_des: Sequence[float] = (0.0, 0.0, 0.0),
        yaw_des: float = 0.0,
        m_total_kg: float = 100.0,
    ) -> Tuple[float, np.ndarray]:
        p = np.asarray(pos, dtype=np.float64).reshape(3)
        v = np.asarray(vel, dtype=np.float64).reshape(3)
        w = np.asarray(angvel_body, dtype=np.float64).reshape(3)
        pd = np.asarray(pos_des, dtype=np.float64).reshape(3)
        vd = np.asarray(vel_des, dtype=np.float64).reshape(3)
        ad = np.asarray(acc_des, dtype=np.float64).reshape(3)

        a_cmd = self.kp_pos * (pd - p) + self.kv_pos * (vd - v) + ad
        a_cmd[2] = max(a_cmd[2], -0.65 * self.g)
        f_des_z = max(0.15 * m_total_kg * self.g, m_total_kg * (a_cmd[2] + self.g))

        a_xy_max = self._tan_max_tilt * (f_des_z / max(m_total_kg, 1.0))
        a_xy_norm = float(np.hypot(a_cmd[0], a_cmd[1]))
        if a_xy_norm > a_xy_max and a_xy_norm > 1e-9:
            scale = a_xy_max / a_xy_norm
            a_cmd[0] *= scale
            a_cmd[1] *= scale

        f_des = np.array([m_total_kg * a_cmd[0], m_total_kg * a_cmd[1], f_des_z], dtype=np.float64)
        f_norm = float(np.linalg.norm(f_des))
        b3_d = f_des / max(f_norm, 1e-9)

        b1_c = np.array([math.cos(yaw_des), math.sin(yaw_des), 0.0], dtype=np.float64)
        b2_d = np.cross(b3_d, b1_c)
        b2_n = float(np.linalg.norm(b2_d))
        if b2_n < 1e-6:
            b2_d = np.array([-math.sin(yaw_des), math.cos(yaw_des), 0.0], dtype=np.float64)
        else:
            b2_d /= b2_n
        b1_d = np.cross(b2_d, b3_d)
        R_d = np.column_stack([b1_d, b2_d, b3_d])

        R = quat_wxyz_to_rotmat(quat_wxyz)
        thrust_N = float(np.clip(np.dot(f_des, R[:, 2]), 0.0, self.max_thrust_N))

        err_mat = 0.5 * (R_d.T @ R - R.T @ R_d)
        e_R = np.array([err_mat[2, 1], err_mat[0, 2], err_mat[1, 0]], dtype=np.float64)
        alpha_cmd = -self.k_R * e_R - self.k_omega * w
        torque_Nm = self.inertia * alpha_cmd + np.cross(w, self.inertia * w)
        torque_Nm = np.clip(torque_Nm, -self.max_torque_Nm, self.max_torque_Nm)
        return thrust_N, torque_Nm
