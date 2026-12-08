"""深度图空间滤波。

当前只做空间滤波：范围过滤 + 中值。
时域滤波暂不启用，避免在运动场景产生拖影。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DepthFilterConfig:
    enable: bool = True
    median_ksize: int = 3
    min_depth: float = 0.2
    max_depth: float = 3.0


class DepthFilter:
    def __init__(self, cfg: DepthFilterConfig):
        self.cfg = cfg
        if cfg.median_ksize % 2 == 0:
            raise ValueError("depth_filter.median_ksize 必须是奇数")

    def apply(self, depth: np.ndarray) -> np.ndarray:
        depth = np.asarray(depth, dtype=np.float32)
        valid = ((depth > self.cfg.min_depth) &
                 (depth < self.cfg.max_depth) &
                 np.isfinite(depth))
        if self.cfg.enable and self.cfg.median_ksize > 1:
            filtered = cv2.medianBlur(depth, self.cfg.median_ksize)
        else:
            filtered = depth.copy()
        filtered[~valid] = 0.0
        return filtered
