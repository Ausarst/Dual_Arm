#!/usr/bin/env python3
"""用 Open3D 打开 PLY 点云或 mesh。

用法:
    python3 ros_mapping/tool/show_ply.py ros_mapping_out/map.ply
    python3 ros_mapping/tool/show_ply.py ros_mapping_out/map.ply --point-size 2.0
    python3 ros_mapping/tool/show_ply.py ros_mapping_out/map.ply --voxel 0.01

说明:
- 读取 .ply；
- 如果文件包含三角面，按 mesh 显示；
- 否则按点云显示；
- 可选体素降采样；
- 可选保存截图（需要 Open3D 的离屏渲染/可写目录）。
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import open3d as o3d


def parse_args():
    p = argparse.ArgumentParser(description="Open3D PLY viewer")
    p.add_argument("path", help="PLY 文件路径")
    p.add_argument("--voxel", type=float, default=0.0,
                   help="点云体素降采样大小，米；0 表示不降采样")
    p.add_argument("--point-size", type=float, default=2.0,
                   help="点大小")
    p.add_argument("--background", default="0.08 0.08 0.08",
                   help="背景 RGB，例如 '0.08 0.08 0.08'")
    p.add_argument("--no-mesh", action="store_true",
                   help="即使有三角面也按点云显示")
    p.add_argument("--save", default="",
                   help="可选：保存截图路径，例如 map.png")
    p.add_argument("--info", action="store_true",
                   help="只打印 PLY 信息，不打开窗口")
    return p.parse_args()


def parse_rgb(text: str):
    vals = [float(x) for x in text.replace(",", " ").split()]
    if len(vals) != 3:
        raise ValueError("background 需要 3 个数")
    return vals


def main():
    args = parse_args()
    if not os.path.isfile(args.path):
        raise SystemExit("文件不存在: %s" % args.path)

    mesh = o3d.io.read_triangle_mesh(args.path)
    has_mesh = (not args.no_mesh) and len(mesh.triangles) > 0

    if has_mesh:
        mesh.compute_vertex_normals()
        geoms = [mesh]
        title = "Mesh: %s" % os.path.basename(args.path)
    else:
        pcd = o3d.io.read_point_cloud(args.path)
        if len(pcd.points) == 0:
            raise SystemExit("无法读取点云或 mesh: %s" % args.path)
        if args.voxel > 0:
            pcd = pcd.voxel_down_sample(args.voxel)
            print("voxel downsampled: %d points" % len(pcd.points))
        geoms = [pcd]
        title = "Point cloud: %s (%d points)" % (
            os.path.basename(args.path), len(pcd.points))

    num_points = sum(len(g.points) for g in geoms)
    num_triangles = sum(
        len(g.triangles) for g in geoms
        if isinstance(g, o3d.geometry.TriangleMesh))

    print("loaded:", args.path)
    print("points:", num_points)
    print("triangles:", num_triangles)

    if args.info:
        return

    vis = o3d.visualization.Visualizer()
    ok = vis.create_window(window_name=title, width=1280, height=900)
    if not ok:
        raise SystemExit(
            "Open3D 窗口创建失败；可能是无 DISPLAY 环境。"
            "请在有图形界面的终端运行，或使用 --save 导出。")
    for g in geoms:
        vis.add_geometry(g)
    opt = vis.get_render_option()
    opt.background_color = np.asarray(parse_rgb(args.background), dtype=float)
    opt.point_size = float(args.point_size)
    vis.run()
    if args.save:
        vis.capture_screen_image(args.save, do_render=True)
        print("saved screenshot:", args.save)
    vis.destroy_window()


if __name__ == "__main__":
    main()
