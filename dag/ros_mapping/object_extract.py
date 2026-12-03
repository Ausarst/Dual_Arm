"""最后一步：第一帧 mask -> 3D -> 裁剪融合模型。

YOLO/SAM2 的实际模型不在这里绑定，避免把检测依赖塞进建图节点。
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import open3d as o3d


class ObjectSegmenter:
    """YOLO + SAM2 的接口占位。

    实际项目中在这里接：
        bboxes = yolo(rgb)
        masks  = sam2(rgb, bboxes)
    """

    def predict_mask(self, rgb: np.ndarray) -> Optional[np.ndarray]:
        raise NotImplementedError(
            "请在这里接入 YOLO + SAM2，并返回 H×W 的 bool mask")


def project_world_to_image(points_w: np.ndarray,
                           T_w_c: np.ndarray,
                           K: np.ndarray,
                           width: int, height: int):
    """世界点 -> 第一帧相机 -> 像素。"""
    p = np.asarray(points_w, dtype=np.float64).reshape(-1, 3)
    T_c_w = np.linalg.inv(np.asarray(T_w_c, dtype=np.float64))
    pc = (T_c_w[:3, :3] @ p.T).T + T_c_w[:3, 3]
    z = pc[:, 2]
    valid = z > 1e-6
    u = np.full(len(p), -1, dtype=int)
    v = np.full(len(p), -1, dtype=int)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    u[valid] = np.round(fx * pc[valid, 0] / z[valid] + cx).astype(int)
    v[valid] = np.round(fy * pc[valid, 1] / z[valid] + cy).astype(int)
    inside = valid & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return u, v, inside


def crop_model_by_mask(model_pcd: o3d.geometry.PointCloud,
                       first_rgb: np.ndarray,
                       first_T_w_c: np.ndarray,
                       first_K: np.ndarray,
                       mask: np.ndarray,
                       z_margin: float = 0.02) -> o3d.geometry.PointCloud:
    """把融合模型投影回第一帧，用 mask 裁剪物体点云。"""
    h, w = first_rgb.shape[:2]
    points = np.asarray(model_pcd.points)
    u, v, inside = project_world_to_image(
        points, first_T_w_c, first_K, w, h)

    keep = np.zeros(len(points), dtype=bool)
    if inside.any():
        keep[inside] = np.asarray(mask, dtype=bool)[v[inside], u[inside]]

    obj = o3d.geometry.PointCloud()
    if keep.any():
        obj.points = o3d.utility.Vector3dVector(points[keep])
    if model_pcd.has_colors() and keep.any():
        obj.colors = o3d.utility.Vector3dVector(
            np.asarray(model_pcd.colors)[keep])
    return obj
