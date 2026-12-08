"""帧到模型 ICP：当前帧点云对齐到 TSDF 模型点云。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import open3d as o3d


@dataclass
class ICPConfig:
    max_correspondence_distance: float = 0.03
    max_iteration: int = 50
    min_fitness: float = 0.1


class FrameToModelICP:
    def __init__(self, cfg: ICPConfig):
        self.cfg = cfg

    @staticmethod
    def make_pcd(points: np.ndarray) -> o3d.geometry.PointCloud:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(
            np.asarray(points, dtype=np.float64).reshape(-1, 3))
        return pcd

    def refine(self, current_camera_points: np.ndarray,
               model_pcd: o3d.geometry.PointCloud,
               init_T_w_cur: np.ndarray):
        """current_camera_points 是当前帧相机系点云。

        init_T_w_cur 是当前帧相机->世界，作为 ICP 初值；
        ICP 输出的是当前帧相机->世界的精配准位姿。
        返回 (T_w_cur_icp, fitness, inlier_rmse)。
        """
        if model_pcd is None or len(model_pcd.points) < 100:
            return (np.array(init_T_w_cur, dtype=np.float64, copy=True),
                    0.0, 0.0)

        cur = self.make_pcd(current_camera_points)
        cur.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))

        model = o3d.geometry.PointCloud(model_pcd)
        if not model.has_normals():
            model.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))

        reg = o3d.pipelines.registration.registration_icp(
            cur, model,
            self.cfg.max_correspondence_distance,
            np.asarray(init_T_w_cur, dtype=np.float64),
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=self.cfg.max_iteration),
        )
        if reg.fitness < self.cfg.min_fitness:
            return (np.array(init_T_w_cur, dtype=np.float64, copy=True),
                    float(reg.fitness), float(reg.inlier_rmse))
        return (np.array(reg.transformation, dtype=np.float64, copy=True),
                float(reg.fitness), float(reg.inlier_rmse))
