"""RGB-D + IMU VIO prototype.

This is a pose/velocity VIO:
- visual relative pose from RGB-D ORB features;
- IMU preintegration between keyframes;
- batch pose/velocity optimization.

It does not estimate landmarks or online IMU biases yet.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .backend import VIOBackend, VIOEdge, VIOKeyframe
from .imu_buffer import IMUBuffer
from .imu_preintegration import preintegrate
from .se3 import inv, se3_log, so3_exp
from .visual_frontend import RGBDVisualFrontend


@dataclass
class VIOConfig:
    keyframe_dt: float = 0.3
    nfeatures: int = 1500
    min_matches: int = 20
    min_inliers: int = 8
    min_depth: float = 0.2
    max_depth: float = 5.0
    max_optimize_keyframes: int = 60
    visual_weight: float = 1.0
    imu_weight: float = 1.0
    gravity: Optional[np.ndarray] = None


class VIOEstimator:
    def __init__(self, cfg: VIOConfig):
        self.cfg = cfg
        self.frontend = RGBDVisualFrontend(
            nfeatures=cfg.nfeatures,
            min_matches=cfg.min_matches,
            min_inliers=cfg.min_inliers,
            min_depth=cfg.min_depth,
            max_depth=cfg.max_depth,
        )

    @staticmethod
    def _select_keyframes(frames: Sequence, dt: float):
        if not frames:
            return []
        out = [frames[0]]
        for f in frames[1:]:
            if f.stamp - out[-1].stamp >= dt - 1e-9:
                out.append(f)
        return out

    def _estimate_gravity(self, imu: IMUBuffer,
                          T_c_i: np.ndarray) -> np.ndarray:
        if self.cfg.gravity is not None:
            return np.asarray(self.cfg.gravity, dtype=np.float64).reshape(3)
        if not imu.samples:
            return np.array([0.0, 0.0, 9.81])
        n = min(50, len(imu.samples))
        acc = np.mean([s.accel for s in imu.samples[:n]], axis=0)
        # At rest, accelerometer measures -gravity in IMU frame.
        # T_c_i maps IMU coordinates to camera coordinates.
        R_c_i = np.asarray(T_c_i, dtype=np.float64)[:3, :3]
        g_w = -R_c_i @ acc
        norm = np.linalg.norm(g_w)
        if norm < 1e-6:
            return np.array([0.0, 0.0, 9.81])
        return g_w / norm * 9.81

    def _init_poses(self, frames, imu: IMUBuffer,
                    T_c_i: np.ndarray, bg: np.ndarray,
                    ba: np.ndarray):
        keyframes: List[VIOKeyframe] = []
        edges: List[VIOEdge] = []
        first = frames[0]
        keyframes.append(VIOKeyframe(
            stamp=first.stamp, T_w_c=np.eye(4), v_w=np.zeros(3)))
        prev_frame = first

        for f in frames[1:]:
            prev_kf = keyframes[-1]
            vis = self.frontend.estimate(prev_frame, f)
            dt = f.stamp - prev_kf.stamp
            samples = imu.slice(prev_frame.stamp, f.stamp)
            pre = preintegrate(samples, bg, ba) if len(samples) >= 2 else None
            imu_ok = pre is not None and pre.dt > 1e-6

            if vis.ok:
                T = prev_kf.T_w_c @ vis.T_prev_to_cur
            elif imu_ok:
                T = np.eye(4)
                T[:3, :3] = prev_kf.T_w_c[:3, :3] @ pre.dR
                # translation prior from previous velocity
                T[:3, 3] = prev_kf.T_w_c[:3, 3] + prev_kf.v_w * dt
            else:
                continue

            kf = VIOKeyframe(stamp=f.stamp, T_w_c=T,
                             v_w=prev_kf.v_w.copy())
            prev_frame = f
            keyframes.append(kf)
            if len(keyframes) >= 2 and pre is not None:
                edges.append(VIOEdge(
                    i=len(keyframes) - 2, j=len(keyframes) - 1,
                    visual_T=vis.T_prev_to_cur if vis.ok else np.eye(4),
                    visual_ok=bool(vis.ok),
                    pre=pre, imu_ok=bool(imu_ok)))
        return keyframes, edges

    def run(self, frames: Sequence, imu: IMUBuffer,
            T_c_i: Optional[np.ndarray] = None):
        T_c_i = np.eye(4) if T_c_i is None else np.asarray(T_c_i, float)
        frames = sorted(frames, key=lambda f: f.stamp)
        if len(frames) < 2:
            return []
        kfs = self._select_keyframes(frames, self.cfg.keyframe_dt)
        if len(kfs) < 2:
            return []
        if len(kfs) > self.cfg.max_optimize_keyframes:
            kfs = kfs[-self.cfg.max_optimize_keyframes:]

        # static gyro bias from first samples
        n_bias = min(100, len(imu.samples))
        bg = np.mean([s.gyro for s in imu.samples[:n_bias]], axis=0) \
            if n_bias else np.zeros(3)
        ba = np.zeros(3)

        keyframes, edges = self._init_poses(kfs, imu, T_c_i, bg, ba)
        if len(keyframes) < 2:
            return keyframes
        gravity = self._estimate_gravity(imu, T_c_i)
        backend = VIOBackend(
            gravity_w=gravity,
            visual_weight=self.cfg.visual_weight,
            imu_weight=self.cfg.imu_weight,
        )
        keyframes, cost = backend.optimize(keyframes, edges)
        print("VIO optimize: keyframes=%d edges=%d cost=%.4f gravity=%s" %
              (len(keyframes), len(edges), cost, np.round(gravity, 3)))
        return keyframes
