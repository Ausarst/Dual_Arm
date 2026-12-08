"""Batch/sliding-window VIO backend.

State per keyframe: T_w_c (rvec,t) + world velocity.
Factors: visual relative pose + IMU preintegration + first-frame prior.

This is a pose/velocity VIO backend; it does not optimize landmarks/biases.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from scipy.optimize import least_squares

from .imu_preintegration import PreintegrationResult, imu_residual
from .se3 import se3_log


@dataclass
class VIOKeyframe:
    stamp: float
    T_w_c: np.ndarray
    v_w: np.ndarray


@dataclass
class VIOEdge:
    i: int
    j: int
    visual_T: np.ndarray
    visual_ok: bool
    pre: PreintegrationResult
    imu_ok: bool


class VIOBackend:
    def __init__(self, gravity_w: np.ndarray,
                 visual_weight: float = 1.0,
                 imu_weight: float = 1.0,
                 prior_weight: float = 100.0):
        self.gravity_w = np.asarray(gravity_w, dtype=np.float64).reshape(3)
        self.visual_weight = float(visual_weight)
        self.imu_weight = float(imu_weight)
        self.prior_weight = float(prior_weight)

    @staticmethod
    def _pack(keyframes: Sequence[VIOKeyframe]) -> np.ndarray:
        x = []
        for kf in keyframes:
            x.extend(se3_log(kf.T_w_c))
            x.extend(np.asarray(kf.v_w, dtype=np.float64).reshape(3))
        return np.asarray(x, dtype=np.float64)

    @staticmethod
    def _unpack(x: np.ndarray, n: int):
        T = []
        v = []
        for k in range(n):
            base = k * 9
            xi = x[base:base + 6]
            Tk = np.eye(4)
            from .se3 import so3_exp
            Tk[:3, :3] = so3_exp(xi[:3])
            Tk[:3, 3] = xi[3:6]
            T.append(Tk)
            v.append(x[base + 6:base + 9])
        return T, v

    def _residual(self, x, keyframes, edges) -> np.ndarray:
        T, v = self._unpack(x, len(keyframes))
        res = []
        # gauge prior: first pose identity, first velocity zero
        res.extend(self.prior_weight * se3_log(T[0]))
        res.extend(self.prior_weight * v[0])
        for e in edges:
            if e.visual_ok:
                # Z maps i -> j; residual log(Z^-1 T_i^-1 T_j)
                from .se3 import inv
                r = se3_log(inv(e.visual_T) @ inv(T[e.i]) @ T[e.j])
                res.extend(self.visual_weight * r)
            if e.imu_ok:
                r = imu_residual(T[e.i], v[e.i], T[e.j], v[e.j],
                                 e.pre, self.gravity_w)
                res.extend(self.imu_weight * r)
        return np.asarray(res, dtype=np.float64)

    def optimize(self, keyframes: List[VIOKeyframe],
                 edges: List[VIOEdge], max_nfev: int = 100):
        x0 = self._pack(keyframes)
        out = least_squares(
            self._residual, x0,
            args=(keyframes, edges),
            method="trf",
            loss="huber",
            max_nfev=max_nfev,
            verbose=0,
        )
        T, v = self._unpack(out.x, len(keyframes))
        for kf, Tk, vk in zip(keyframes, T, v):
            kf.T_w_c = Tk
            kf.v_w = vk
        return keyframes, float(np.linalg.norm(out.fun))
