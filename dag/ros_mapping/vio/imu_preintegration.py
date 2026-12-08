"""IMU preintegration for VIO pose/velocity factors."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .se3 import inv, so3_exp, so3_log


@dataclass
class PreintegrationResult:
    dR: np.ndarray
    dv: np.ndarray
    dp: np.ndarray
    dt: float
    bg: np.ndarray
    ba: np.ndarray


def preintegrate(samples: Sequence, bg: np.ndarray,
                 ba: np.ndarray) -> PreintegrationResult:
    """Integrate IMU samples in IMU frame.

    samples: objects with .stamp, .gyro, .accel
    bg, ba: gyro/accel biases
    """
    bg = np.asarray(bg, dtype=np.float64).reshape(3)
    ba = np.asarray(ba, dtype=np.float64).reshape(3)
    dR = np.eye(3)
    dv = np.zeros(3)
    dp = np.zeros(3)
    dt_total = 0.0

    for a, b in zip(samples[:-1], samples[1:]):
        dt = b.stamp - a.stamp
        if dt <= 0.0:
            continue
        omega = 0.5 * (a.gyro + b.gyro) - bg
        acc = 0.5 * (a.accel + b.accel) - ba
        # midpoint integration in the current IMU frame
        acc_wrt_prev = dR @ acc
        dp = dp + dv * dt + 0.5 * acc_wrt_prev * dt * dt
        dv = dv + acc_wrt_prev * dt
        dR = dR @ so3_exp(omega * dt)
        dt_total += dt

    return PreintegrationResult(dR=dR, dv=dv, dp=dp,
                                dt=dt_total, bg=bg, ba=ba)


def imu_residual(T_i: np.ndarray, v_i: np.ndarray,
                 T_j: np.ndarray, v_j: np.ndarray,
                 pre: PreintegrationResult,
                 gravity_w: np.ndarray) -> np.ndarray:
    """Residual [r_R, r_v, r_p], world velocity vector."""
    g = np.asarray(gravity_w, dtype=np.float64).reshape(3)
    R_i = T_i[:3, :3]
    p_i = T_i[:3, 3]
    p_j = T_j[:3, 3]
    v_i = np.asarray(v_i, dtype=np.float64).reshape(3)
    v_j = np.asarray(v_j, dtype=np.float64).reshape(3)

    r_R = so3_log(pre.dR.T @ R_i.T @ T_j[:3, :3])
    r_v = R_i.T @ (v_j - v_i - g * pre.dt) - pre.dv
    r_p = R_i.T @ (p_j - p_i - v_i * pre.dt - 0.5 * g * pre.dt ** 2) - pre.dp
    return np.concatenate([r_R, r_v, r_p])
