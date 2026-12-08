"""基础数据结构：帧、配置、位姿约定。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Frame:
    """一帧对齐后的 RGB-D 数据。

    约定：
    - rgb: H×W×3, uint8, RGB 顺序；
    - depth: H×W, float32, 米；
    - K: 3×3 相机内参；
    - T_w_c: 相机到世界位姿（4×4），由外部维护；
    - stamp: ROS 时间戳（秒）。
    """
    rgb: np.ndarray
    depth: np.ndarray
    K: np.ndarray
    stamp: float
    frame_id: str = "camera_color_optical_frame"


@dataclass
class VOResult:
    """VO 前端输出。

    T_prev_to_cur 表示：
        上一帧相机系 k-1  ->  当前帧相机系 k
    """
    ok: bool
    T_prev_to_cur: np.ndarray
    inliers: np.ndarray
    num_matches: int = 0
    num_inliers: int = 0
    num_kp_prev: int = 0
    num_kp_cur: int = 0
    num_raw_matches: int = 0
    inlier_ratio: float = 0.0
    blur_prev: float = 0.0
    blur_cur: float = 0.0
    depth_ratio_prev: float = 0.0
    depth_ratio_cur: float = 0.0
    message: str = ""


def as_homogeneous(points: np.ndarray) -> np.ndarray:
    """N×3 -> N×4。"""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return np.concatenate([p, np.ones((len(p), 1), dtype=np.float64)], axis=1)


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """用 4×4 T 变换 N×3 点。"""
    ph = as_homogeneous(points)
    return (np.asarray(T, dtype=np.float64) @ ph.T).T[:, :3]
