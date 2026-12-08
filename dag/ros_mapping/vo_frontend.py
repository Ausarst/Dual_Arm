"""2D ORB 特征匹配 + 3D-3D RANSAC 的 VO 前端。

当前版本是低成本改进版：
- 缓存上一帧 ORB 特征，避免每帧重复提取；
- 在匹配前做模糊/关键点/深度有效率门控；
- 在匹配后记录 matches、inliers、inlier_ratio。

注意：
- 这一版不使用 PnP；匹配后两帧都反投影成 3D，再做 3D-3D。
- 输入必须是对齐到彩色图的深度。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from frame_types import Frame, VOResult
from ransac_umeyama import RansacConfig, ransac_3d3d


@dataclass
class VOConfig:
    nfeatures: int = 1500
    scale_factor: float = 1.2
    nlevels: int = 8
    fast_threshold: int = 5
    match_ratio: float = 0.8
    min_matches: int = 20
    min_inliers: int = 8
    min_keypoints: int = 100
    min_depth_ratio: float = 0.05
    min_blur: float = 0.0       # 0 表示不按绝对模糊分数拒绝
    min_depth: float = 0.2
    max_depth: float = 3.0
    ransac_threshold: float = 0.01
    ransac_max_iterations: int = 300
    random_seed: int = 0


class VOFrontend:
    def __init__(self, cfg: VOConfig):
        self.cfg = cfg
        self.orb = cv2.ORB_create(
            nfeatures=cfg.nfeatures,
            scaleFactor=cfg.scale_factor,
            nlevels=cfg.nlevels,
            edgeThreshold=15,
            fastThreshold=cfg.fast_threshold,
        )
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        # 只缓存最近一帧，避免每帧重复提取 prev_frame 的 ORB。
        self._cache_stamp: Optional[float] = None
        self._cache_kp = None
        self._cache_des = None
        self._cache_gray: Optional[np.ndarray] = None

    def _gray(self, frame: Frame) -> np.ndarray:
        if frame.rgb.ndim == 2:
            return frame.rgb
        return cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)

    def _extract_cached(self, frame: Frame):
        if self._cache_stamp is not None and self._cache_stamp == frame.stamp:
            return self._cache_kp, self._cache_des, self._cache_gray
        gray = self._gray(frame)
        kp, des = self.orb.detectAndCompute(gray, None)
        self._cache_stamp = frame.stamp
        self._cache_kp = kp
        self._cache_des = des
        self._cache_gray = gray
        return kp, des, gray

    def extract(self, frame: Frame):
        """保留旧接口，便于单独调试特征。"""
        kp, des, _ = self._extract_cached(frame)
        return kp, des

    @staticmethod
    def _blur_score(gray: np.ndarray) -> float:
        if gray is None or gray.size == 0:
            return 0.0
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def _depth_ratio(self, depth: np.ndarray) -> float:
        if depth is None or depth.size == 0:
            return 0.0
        valid = ((depth > self.cfg.min_depth) &
                 (depth < self.cfg.max_depth) &
                 np.isfinite(depth))
        return float(valid.mean())

    def match(self, des_prev, des_cur) -> Tuple[list, int]:
        if des_prev is None or des_cur is None:
            return [], 0
        if len(des_prev) < 2 or len(des_cur) < 2:
            return [], 0
        knn = self.matcher.knnMatch(des_prev, des_cur, k=2)
        good = []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < self.cfg.match_ratio * n.distance:
                good.append(m)
        return good, len(knn)

    @staticmethod
    def _kp_xy(kp):
        return np.array([k.pt for k in kp], dtype=np.float64)

    def _depth_at(self, depth: np.ndarray, xy: np.ndarray) -> np.ndarray:
        h, w = depth.shape
        u = np.clip(np.round(xy[:, 0]).astype(int), 0, w - 1)
        v = np.clip(np.round(xy[:, 1]).astype(int), 0, h - 1)
        return depth[v, u]

    def _backproject(self, xy: np.ndarray, depth: np.ndarray,
                     K: np.ndarray):
        """反投影全部匹配点。

        返回:
            X_all: (N,3)，无效深度为 NaN；
            valid: (N,) bool，长度与 xy 一致。

        不能只返回有效点，否则后续 X_prev[valid] 的
        mask 长度和数组长度会不一致。
        """
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        d = self._depth_at(depth, xy)
        valid = (d > self.cfg.min_depth) & (d < self.cfg.max_depth)

        X_all = np.full((len(xy), 3), np.nan, dtype=np.float64)
        z = d[valid]
        if len(z) > 0:
            fx, fy = K[0, 0], K[1, 1]
            cx, cy = K[0, 2], K[1, 2]
            X_all[valid, 0] = (xy[valid, 0] - cx) * z / fx
            X_all[valid, 1] = (xy[valid, 1] - cy) * z / fy
            X_all[valid, 2] = z
        return X_all, valid

    def estimate(self, prev: Frame, cur: Frame) -> VOResult:
        kp_prev, des_prev, gray_prev = self._extract_cached(prev)
        kp_cur, des_cur, gray_cur = self._extract_cached(cur)

        n_kp_prev = len(kp_prev or [])
        n_kp_cur = len(kp_cur or [])
        blur_prev = self._blur_score(gray_prev)
        blur_cur = self._blur_score(gray_cur)
        depth_ratio_prev = self._depth_ratio(prev.depth)
        depth_ratio_cur = self._depth_ratio(cur.depth)

        if des_prev is None or des_cur is None:
            return VOResult(
                False, np.eye(4), np.zeros(0, bool),
                num_kp_prev=n_kp_prev, num_kp_cur=n_kp_cur,
                blur_prev=blur_prev, blur_cur=blur_cur,
                depth_ratio_prev=depth_ratio_prev,
                depth_ratio_cur=depth_ratio_cur,
                message="no descriptors")

        if (n_kp_prev < self.cfg.min_keypoints or
                n_kp_cur < self.cfg.min_keypoints):
            return VOResult(
                False, np.eye(4), np.zeros(0, bool),
                num_kp_prev=n_kp_prev, num_kp_cur=n_kp_cur,
                blur_prev=blur_prev, blur_cur=blur_cur,
                depth_ratio_prev=depth_ratio_prev,
                depth_ratio_cur=depth_ratio_cur,
                message="too few keypoints")

        if (depth_ratio_prev < self.cfg.min_depth_ratio or
                depth_ratio_cur < self.cfg.min_depth_ratio):
            return VOResult(
                False, np.eye(4), np.zeros(0, bool),
                num_kp_prev=n_kp_prev, num_kp_cur=n_kp_cur,
                blur_prev=blur_prev, blur_cur=blur_cur,
                depth_ratio_prev=depth_ratio_prev,
                depth_ratio_cur=depth_ratio_cur,
                message="too few valid depth")

        if (self.cfg.min_blur > 0.0 and
                (blur_prev < self.cfg.min_blur or
                 blur_cur < self.cfg.min_blur)):
            return VOResult(
                False, np.eye(4), np.zeros(0, bool),
                num_kp_prev=n_kp_prev, num_kp_cur=n_kp_cur,
                blur_prev=blur_prev, blur_cur=blur_cur,
                depth_ratio_prev=depth_ratio_prev,
                depth_ratio_cur=depth_ratio_cur,
                message="blurry frame")

        matches, raw_matches = self.match(des_prev, des_cur)
        if len(matches) < self.cfg.min_matches:
            return VOResult(
                False, np.eye(4), np.zeros(0, bool),
                num_matches=len(matches),
                num_kp_prev=n_kp_prev, num_kp_cur=n_kp_cur,
                num_raw_matches=raw_matches,
                blur_prev=blur_prev, blur_cur=blur_cur,
                depth_ratio_prev=depth_ratio_prev,
                depth_ratio_cur=depth_ratio_cur,
                message="too few matches")

        xy_prev = self._kp_xy(kp_prev)
        xy_cur = self._kp_xy(kp_cur)
        src_xy = np.array([xy_prev[m.queryIdx] for m in matches])
        dst_xy = np.array([xy_cur[m.trainIdx] for m in matches])

        X_prev, valid_prev = self._backproject(src_xy, prev.depth, prev.K)
        X_cur, valid_cur = self._backproject(dst_xy, cur.depth, cur.K)
        valid = (valid_prev & valid_cur &
                 np.isfinite(X_prev).all(axis=1) &
                 np.isfinite(X_cur).all(axis=1))
        if int(valid.sum()) < self.cfg.min_matches:
            return VOResult(
                False, np.eye(4), np.zeros(0, bool),
                num_matches=len(matches),
                num_kp_prev=n_kp_prev, num_kp_cur=n_kp_cur,
                num_raw_matches=raw_matches,
                blur_prev=blur_prev, blur_cur=blur_cur,
                depth_ratio_prev=depth_ratio_prev,
                depth_ratio_cur=depth_ratio_cur,
                message="too few valid 3D matches")

        X_prev = X_prev[valid]
        X_cur = X_cur[valid]

        cfg = RansacConfig(
            threshold=self.cfg.ransac_threshold,
            max_iterations=self.cfg.ransac_max_iterations,
            min_inliers=self.cfg.min_inliers,
            random_seed=self.cfg.random_seed,
        )
        T, inlier_mask = ransac_3d3d(X_prev, X_cur, cfg)
        n_in = int(inlier_mask.sum())
        inlier_ratio = float(n_in) / max(len(matches), 1)
        if n_in < self.cfg.min_inliers:
            return VOResult(
                False, T, inlier_mask,
                num_matches=len(matches), num_inliers=n_in,
                num_kp_prev=n_kp_prev, num_kp_cur=n_kp_cur,
                num_raw_matches=raw_matches,
                inlier_ratio=inlier_ratio,
                blur_prev=blur_prev, blur_cur=blur_cur,
                depth_ratio_prev=depth_ratio_prev,
                depth_ratio_cur=depth_ratio_cur,
                message="too few 3D inliers")

        return VOResult(
            True, T, inlier_mask,
            num_matches=len(matches), num_inliers=n_in,
            num_kp_prev=n_kp_prev, num_kp_cur=n_kp_cur,
            num_raw_matches=raw_matches,
            inlier_ratio=inlier_ratio,
            blur_prev=blur_prev, blur_cur=blur_cur,
            depth_ratio_prev=depth_ratio_prev,
            depth_ratio_cur=depth_ratio_cur,
            message="ok")
