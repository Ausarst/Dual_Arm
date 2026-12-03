"""3D-3D 绝对定向：Umeyama/SVD + RANSAC。

约定：
    T_prev_to_cur @ X_prev ~= X_cur
即 T_prev_to_cur 把上一帧相机系的点变换到当前帧相机系。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class RansacConfig:
    threshold: float = 0.01      # 3D 内点阈值，米
    max_iterations: int = 300
    min_inliers: int = 20
    random_seed: int = 0


def umeyama(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """求 T，使 T @ src ~= dst（刚体，不含尺度）。

    src, dst: N×3，且一一对应。
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 3)
    if len(src) != len(dst) or len(src) < 3:
        raise ValueError("Umeyama 需要至少 3 对一一对应的 3D 点")

    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    s = src - mu_s
    d = dst - mu_d

    cov = (d.T @ s) / float(len(src))
    U, _, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    t = mu_d - R @ mu_s

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _residuals(T: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    pred = (T[:3, :3] @ np.asarray(src).T).T + T[:3, 3]
    return np.linalg.norm(pred - np.asarray(dst), axis=1)


def ransac_3d3d(src: np.ndarray, dst: np.ndarray,
                cfg: RansacConfig) -> Tuple[np.ndarray, np.ndarray]:
    """RANSAC + Umeyama。

    返回:
        T: 4×4，src -> dst
        inliers: bool 数组
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 3)
    n = len(src)
    if n < 3 or n != len(dst):
        return np.eye(4), np.zeros(n, dtype=bool)

    rng = np.random.default_rng(cfg.random_seed)
    best_T = np.eye(4, dtype=np.float64)
    best_mask = np.zeros(n, dtype=bool)
    best_count = 0

    for _ in range(int(cfg.max_iterations)):
        idx = rng.choice(n, size=3, replace=False)
        # 三点接近共线时跳过，避免 SVD 退化。
        a, b, c = src[idx]
        if np.linalg.norm(np.cross(b - a, c - a)) < 1e-8:
            continue
        try:
            T = umeyama(src[idx], dst[idx])
        except Exception:
            continue
        res = _residuals(T, src, dst)
        mask = res < cfg.threshold
        count = int(mask.sum())
        if count > best_count:
            best_count = count
            best_mask = mask
            best_T = T

    if best_count >= cfg.min_inliers:
        try:
            best_T = umeyama(src[best_mask], dst[best_mask])
            best_mask = _residuals(best_T, src, dst) < cfg.threshold
        except Exception:
            pass

    return best_T, best_mask


if __name__ == "__main__":
    # 简单自检：已知 T + 噪声 + 外点。
    rng = np.random.default_rng(0)
    src = rng.normal(size=(200, 3))
    R = np.array([[0.0, -1.0, 0.0],
                  [1.0,  0.0, 0.0],
                  [0.0,  0.0, 1.0]])
    t = np.array([0.1, -0.2, 0.3])
    T_gt = np.eye(4)
    T_gt[:3, :3] = R
    T_gt[:3, 3] = t
    dst = (R @ src.T).T + t + rng.normal(scale=0.001, size=src.shape)
    dst[::20] += 1.0  # 外点
    T_est, mask = ransac_3d3d(src, dst, RansacConfig(threshold=0.02))
    print("T error:", np.linalg.norm(T_est - T_gt))
    print("inliers:", int(mask.sum()), "/", len(mask))
