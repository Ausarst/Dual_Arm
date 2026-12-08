"""RGB-D visual relative-pose frontend for VIO."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

try:
    from ..frame_types import Frame
    from ..ransac_umeyama import RansacConfig, ransac_3d3d
except ImportError:  # direct script execution
    from frame_types import Frame
    from ransac_umeyama import RansacConfig, ransac_3d3d


@dataclass
class VisualEdge:
    ok: bool
    T_prev_to_cur: np.ndarray
    num_matches: int = 0
    num_inliers: int = 0
    message: str = ""


class RGBDVisualFrontend:
    def __init__(self, nfeatures: int = 1500,
                 min_matches: int = 20,
                 min_inliers: int = 8,
                 min_depth: float = 0.2,
                 max_depth: float = 5.0):
        self.orb = cv2.ORB_create(nfeatures=nfeatures)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.min_matches = min_matches
        self.min_inliers = min_inliers
        self.min_depth = min_depth
        self.max_depth = max_depth

    @staticmethod
    def _gray(frame: Frame) -> np.ndarray:
        return cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)

    def _extract(self, frame: Frame):
        return self.orb.detectAndCompute(self._gray(frame), None)

    def _match(self, des_a, des_b):
        if des_a is None or des_b is None or len(des_a) < 2 or len(des_b) < 2:
            return []
        knn = self.matcher.knnMatch(des_a, des_b, k=2)
        good = []
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < 0.8 * pair[1].distance:
                good.append(pair[0])
        return good

    def _backproject(self, xy, depth, K):
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        h, w = depth.shape
        u = np.clip(np.round(xy[:, 0]).astype(int), 0, w - 1)
        v = np.clip(np.round(xy[:, 1]).astype(int), 0, h - 1)
        z = depth[v, u].astype(np.float64)
        valid = (z > self.min_depth) & (z < self.max_depth) & np.isfinite(z)
        X = np.full((len(xy), 3), np.nan)
        X[valid, 0] = (xy[valid, 0] - K[0, 2]) * z[valid] / K[0, 0]
        X[valid, 1] = (xy[valid, 1] - K[1, 2]) * z[valid] / K[1, 1]
        X[valid, 2] = z[valid]
        return X, valid

    def estimate(self, prev: Frame, cur: Frame) -> VisualEdge:
        kp_a, des_a = self._extract(prev)
        kp_b, des_b = self._extract(cur)
        matches = self._match(des_a, des_b)
        if len(matches) < self.min_matches:
            return VisualEdge(False, np.eye(4), len(matches), 0,
                              "too few matches")

        xy_a = np.array([kp_a[m.queryIdx].pt for m in matches])
        xy_b = np.array([kp_b[m.trainIdx].pt for m in matches])
        Xa, va = self._backproject(xy_a, prev.depth, prev.K)
        Xb, vb = self._backproject(xy_b, cur.depth, cur.K)
        valid = va & vb & np.isfinite(Xa).all(1) & np.isfinite(Xb).all(1)
        if int(valid.sum()) < self.min_matches:
            return VisualEdge(False, np.eye(4), len(matches), 0,
                              "too few valid 3D matches")

        T, mask = ransac_3d3d(
            Xa[valid], Xb[valid],
            RansacConfig(threshold=0.01, min_inliers=self.min_inliers))
        n_in = int(mask.sum())
        if n_in < self.min_inliers:
            return VisualEdge(False, T, len(matches), n_in,
                              "too few 3D inliers")
        return VisualEdge(True, T, len(matches), n_in, "ok")
