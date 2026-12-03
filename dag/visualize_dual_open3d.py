#!/usr/bin/env python3
"""DAGDiff dual-arm grasp visualization with Open3D.

用法:
  # 交互窗口
  python3 visualize_dual_open3d.py --temp temp --topk 8 --show

  # 无显示环境：导出 mesh / point cloud
  python3 visualize_dual_open3d.py --temp temp --topk 8 --no-show \
      --out-mesh temp/dual_scene.obj --out-pcd temp/dual_scene.ply

默认:
  - 点云 + 夹爪
  - 蓝/红夹爪 = 左/右臂
  - --topk 8 按 energy 从小到大显示
"""
import argparse
import copy
import os

import numpy as np
import open3d as o3d
import torch


def load_torch(path, default=None):
    if not os.path.exists(path):
        return default
    try:
        return torch.load(path, map_location="cpu")
    except TypeError:
        return torch.load(path, map_location="cpu")


def to_np(x):
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    return np.asarray(x)


def make_gripper(template, T, color):
    g = copy.deepcopy(template)
    g.transform(np.asarray(T, dtype=np.float64))
    g.paint_uniform_color(color)
    g.compute_vertex_normals()
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temp", default="temp")
    ap.add_argument("--gripper", default="gripper.obj")
    ap.add_argument("--topk", type=int, default=8,
                    help="按 energy 从小到大显示多少对；-1 表示全部")
    ap.add_argument("--show", action="store_true", help="打开 Open3D 窗口")
    ap.add_argument("--no-show", action="store_true", help="不打开窗口")
    ap.add_argument("--show-pcd", action="store_true", default=True)
    ap.add_argument("--show-mesh", action="store_true",
                    help="同时显示 temp/only_output_mesh.obj")
    ap.add_argument("--frames", action="store_true",
                    help="额外显示每个抓取的坐标轴")
    ap.add_argument("--out-mesh", default="")
    ap.add_argument("--out-pcd", default="")
    args = ap.parse_args()

    temp = args.temp
    H = to_np(load_torch(os.path.join(temp, "ouput_dual_grasps.pt")))
    P = to_np(load_torch(os.path.join(temp, "point_cloud.pt")))
    E = to_np(load_torch(os.path.join(temp, "output_energy.pt")))
    if H is None:
        raise SystemExit("缺少 temp/ouput_dual_grasps.pt")
    H = H.reshape(-1, 2, 4, 4)
    E = np.asarray(E).reshape(-1) if E is not None else np.zeros(len(H))

    order = np.argsort(E)
    if args.topk > 0:
        order = order[:args.topk]

    template = o3d.io.read_triangle_mesh(args.gripper)
    if len(template.vertices) == 0:
        raise SystemExit("无法读取夹爪 mesh: %s" % args.gripper)
    template.compute_vertex_normals()

    geoms = []

    if args.show_pcd and P is not None:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.asarray(P, dtype=np.float64))
        pcd.paint_uniform_color([0.55, 0.55, 0.55])
        geoms.append(pcd)

    if args.show_mesh:
        mesh_path = os.path.join(temp, "only_output_mesh.obj")
        mesh = o3d.io.read_triangle_mesh(mesh_path)
        if len(mesh.vertices):
            mesh.compute_vertex_normals()
            mesh.paint_uniform_color([0.7, 0.7, 0.7])
            geoms.append(mesh)

    for i in order:
        for j, color in enumerate(([0.10, 0.35, 1.00],   # left: blue
                                   [1.00, 0.15, 0.15])):  # right: red
            T = np.asarray(H[i, j], dtype=np.float64)
            geoms.append(make_gripper(template, T, color))
            if args.frames:
                frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.025)
                frame.transform(T)
                geoms.append(frame)

    print("显示抓取对:")
    for i in order:
        print("  pair %2d energy=%8.3f" % (i, E[i]))

    if args.out_mesh:
        # 合并夹爪（如有 mesh 也合并）
        combined = o3d.geometry.TriangleMesh()
        for g in geoms:
            if isinstance(g, o3d.geometry.TriangleMesh):
                combined += copy.deepcopy(g)
        o3d.io.write_triangle_mesh(args.out_mesh, combined)
        print("saved mesh:", args.out_mesh)

    if args.out_pcd and P is not None:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.asarray(P, dtype=np.float64))
        o3d.io.write_point_cloud(args.out_pcd, pcd)
        print("saved pcd:", args.out_pcd)

    if args.show and not args.no_show:
        o3d.visualization.draw_geometries(
            geoms,
            window_name="DAGDiff dual-arm grasps",
            width=1280,
            height=960,
            point_show_normal=False,
        )
    elif not args.no_show:
        print("未指定 --show，默认不打开窗口；加 --show 打开 Open3D 窗口。")


if __name__ == "__main__":
    main()
