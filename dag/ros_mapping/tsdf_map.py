"""TSDF 体素地图封装。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import open3d as o3d


@dataclass
class TSDFConfig:
    voxel_length: float = 0.005
    sdf_trunc: float = 0.02
    depth_trunc: float = 3.0


class TSDFMap:
    def __init__(self, cfg: TSDFConfig):
        self.cfg = cfg
        self.volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=cfg.voxel_length,
            sdf_trunc=cfg.sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )

    def integrate(self, rgb: np.ndarray, depth_m: np.ndarray,
                  K: np.ndarray, T_w_cur: np.ndarray) -> None:
        """depth_m 单位米；T_w_cur 相机->世界。"""
        color = o3d.geometry.Image(np.asarray(rgb, dtype=np.uint8))
        depth = o3d.geometry.Image(np.asarray(depth_m, dtype=np.float32))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color, depth,
            depth_scale=1.0,
            depth_trunc=self.cfg.depth_trunc,
            convert_rgb_to_intensity=False,
        )
        # Open3D integrate 需要 PinholeCameraIntrinsic，不是 3×3 numpy K。
        # 分辨率从当前 depth 图像取，不写死 640×480。
        h, w = np.asarray(depth_m).shape[:2]
        K = np.asarray(K, dtype=np.float64)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            int(w), int(h), fx, fy, cx, cy)

        # Open3D integrate 的 extrinsic 是 world->camera。
        extrinsic = np.linalg.inv(np.asarray(T_w_cur, dtype=np.float64))
        self.volume.integrate(rgbd, intrinsic, extrinsic)

    def extract_point_cloud(self) -> o3d.geometry.PointCloud:
        return self.volume.extract_point_cloud()

    def extract_mesh(self) -> o3d.geometry.TriangleMesh:
        return self.volume.extract_triangle_mesh()

    def save(self, ply_path: str, obj_path: str = "") -> None:
        pcd = self.extract_point_cloud()
        o3d.io.write_point_cloud(ply_path, pcd)
        if obj_path:
            mesh = self.extract_mesh()
            mesh.compute_vertex_normals()
            o3d.io.write_triangle_mesh(obj_path, mesh)
