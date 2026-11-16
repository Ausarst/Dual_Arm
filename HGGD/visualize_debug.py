#!/usr/bin/env python3
"""用 Open3D 显示 object_serv 保存的点云 + 夹爪（不依赖 RViz）。

先触发一次：
    rosservice call /arm1_cam/trigger_object_inference

然后：
    cd ~/Dual_Arm/HGGD
    python3 visualize_debug.py --npz /tmp/object_debug/debug_xxx.npz --topk 1

默认只画 top-1 成功对（绿色），不画全部候选。
"""

import argparse
import glob
import json
import os

import numpy as np
import open3d as o3d

from dataset.grasp import Grasp


def latest_npz():
    files = sorted(glob.glob("/tmp/object_debug/debug_*.npz"))
    if not files:
        raise SystemExit("no /tmp/object_debug/debug_*.npz; trigger object inference first")
    return files[-1]


def make_gripper(g, color):
    return Grasp(
        translation=np.asarray(g["translation"], float),
        rotation=np.asarray(g["rotation"], float),
        height=float(g.get("height", 0.02)),
        width=float(g.get("width", 0.06)),
        depth=float(g.get("depth", 0.02)),
        score=float(g.get("score", 1.0)),
    ).to_open3d_geometry(color=color)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=None)
    ap.add_argument("--topk", type=int, default=1, help="显示前 k 对，默认 1")
    ap.add_argument("--show-candidates", action="store_true",
                    help="额外显示全部候选（左蓝右红）")
    ap.add_argument("--show-rejected", action="store_true",
                    help="显示配对前被删的位姿：灰=几何失败，橙=接触失败，黄=QP失败")
    ap.add_argument("--no-show", action="store_true", help="只加载/打印，不弹窗口")
    ap.add_argument("--save-ply", default=None, help="把物体点云存成 ply")
    args = ap.parse_args()

    path = args.npz or latest_npz()
    d = np.load(path, allow_pickle=True)
    pts = np.asarray(d["points"], float)
    cols = np.asarray(d["colors"], float)
    if cols.max() > 1.5:
        cols = cols / 255.0
    candidates = json.loads(str(d["candidates"])) if "candidates" in d else []
    pairs = json.loads(str(d["pairs"])) if "pairs" in d else []
    all_pairs = json.loads(str(d["all_pairs"])) if "all_pairs" in d else []
    sel_path = os.path.splitext(path)[0] + "_selected.json"
    selected = json.load(open(sel_path)) if os.path.exists(sel_path) else None

    print("npz:", path)
    print("points:", pts.shape, "candidates:", len(candidates),
          "pairs:", len(pairs), "all_pairs:", len(all_pairs),
          "selected:", bool(selected))

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(np.clip(cols, 0, 1))
    geoms = [pcd, o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.08)]

    if args.save_ply:
        o3d.io.write_point_cloud(args.save_ply, pcd)
        print("saved:", args.save_ply)

    if args.show_candidates:
        for c in candidates:
            side = c.get("side")
            if side == "left":
                color = [0.1, 0.3, 1.0]       # 左蓝
            elif side == "right":
                color = [1.0, 0.2, 0.1]       # 右红
            else:
                color = [1.0, 0.55, 0.0]      # single/all 橙
            geoms.append(make_gripper(c, color))

    if selected is not None:
        # selected 已由 object_serv 转回相机系 + HGGD 原始抓取系。
        geoms.append(make_gripper(selected, [0.0, 1.0, 0.3]))
        fr = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.06)
        fr.translate(np.asarray(selected["translation"], float))
        geoms.append(fr)
        print("selected: t=%s width=%.4f score=%.3f" % (
            np.round(selected["translation"], 4),
            float(selected.get("width", 0.0)),
            float(selected.get("score", 0.0))))

    if args.show_rejected and all_pairs:
        status_color = {
            "geometry_fail": [0.55, 0.55, 0.55],
            "contact_fail": [1.0, 0.45, 0.0],
            "qp_fail": [1.0, 1.0, 0.0],
            "force_closure": [0.0, 0.8, 1.0],
        }
        counts = {}
        for rec in all_pairs:
            status = rec.get("status", "unknown")
            counts[status] = counts.get(status, 0) + 1
            color = status_color.get(status, [0.7, 0.7, 0.7])
            for key in ("g1", "g2"):
                if key in rec:
                    geoms.append(make_gripper(rec[key], color))
        print("rejected/status counts:", counts)

    # 成功对：g1 青色，g2 品红；接触点黄色球
    # 一对里两个夹爪用不同颜色，避免同色重叠时看起来只有一个。
    pair_colors = ([0.1, 0.8, 1.0], [1.0, 0.2, 0.8])
    for k, p in enumerate(pairs[:max(1, args.topk)]):
        gs = p.get("grasps", [])
        print("pair %d: score=%.3f grasps=%d contacts=%d" % (
            k + 1, float(p.get("score", 0.0)), len(gs),
            len(p.get("contacts", []))))
        centers = []
        for j, g in enumerate(gs):
            t = np.asarray(g["translation"], float)
            centers.append(t)
            print("  g%d t=%s" % (j + 1, np.round(t, 4)))
            geoms.append(make_gripper(g, pair_colors[j % 2]))
            frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.04)
            frame.translate(t)
            geoms.append(frame)
        if len(centers) >= 2:
            print("  grasp distance=%.4f m" % float(np.linalg.norm(centers[0] - centers[1])))
        for q in np.asarray(p.get("contacts", []), float).reshape(-1, 3):
            s = o3d.geometry.TriangleMesh.create_sphere(radius=0.006)
            s.translate(q)
            s.paint_uniform_color([1.0, 1.0, 0.0])
            geoms.append(s)

    if args.no_show:
        return
    o3d.visualization.draw_geometries(
        geoms, window_name="HGGD object debug: points + grippers",
        width=1280, height=800)


if __name__ == "__main__":
    main()
