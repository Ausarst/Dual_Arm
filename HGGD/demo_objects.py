#!/usr/bin/env python3
"""离线演示：RGB-D + 物体 mask -> 每个物体左右 HGGD 候选 -> 双臂 QP 配对。

输入：
  --rgb       RGB 图 (png/jpg)
  --depth     对齐到 RGB 的深度图 (png, uint16 mm)
  --masks     masks.npz:
                masks:   (N,H,W) bool/uint8
                ids:     (N,) int, optional
                classes: (N,) str, optional
  --checkpoint HGGD 权重 (HGGD_realsense_checkpoint)
  --fx --fy --cx --cy  相机内参；也可以用 --intrinsics 9 个数

输出 JSON：
  objects: 每个物体的候选数/是否跳过
  candidates: 左右候选位姿
  pairs: 每个物体的 top 对（含接触点/力/指标）

注意：
- 完整推理需要 CUDA；当前机器没有 CUDA 时只能跑 object_heatmap 的纯函数测试。
- 重力默认按 RealSense 光学系 y 向下：[0, 9.81, 0]。
  如果候选已经变到臂基系，改成 [0,0,-9.81]。
"""

import argparse
import json
import os

import numpy as np

from object_pipeline import (HGGDObjectPipeline, ObjectMask,
                             ObjectPipelineConfig, load_objects_npz,
                             load_rgb_depth)
from object_pairing import pair_object_candidates


def parse_vec(s, n):
    a = np.asarray([float(x) for x in str(s).replace(",", " ").split()], float)
    if a.size != n:
        raise ValueError("need %d numbers, got %d" % (n, a.size))
    return a


def object_points_from_mask(rgb, depth, K, mask):
    v, u = np.nonzero(mask)
    if len(u) == 0:
        return np.zeros((0, 3))
    z = depth[v, u].astype(np.float32) / 1000.0
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb", required=True)
    ap.add_argument("--depth", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output", default="object_grasps.json")
    ap.add_argument("--intrinsics", default=None, help="9 numbers row-major")
    ap.add_argument("--fx", type=float, default=None)
    ap.add_argument("--fy", type=float, default=None)
    ap.add_argument("--cx", type=float, default=None)
    ap.add_argument("--cy", type=float, default=None)
    ap.add_argument("--mass", type=float, default=1.0)
    ap.add_argument("--mu", type=float, default=0.5)
    ap.add_argument("--gravity", default="0 9.81 0")
    ap.add_argument("--center-num", type=int, default=64)
    ap.add_argument("--local-k", type=int, default=10)
    ap.add_argument("--grid-size", type=int, default=2)
    ap.add_argument("--grasp-nms", type=int, default=6)
    ap.add_argument("--min-object-pixels", type=int, default=200)
    ap.add_argument("--min-points", type=int, default=32)
    ap.add_argument("--max-surface-dist", type=float, default=0.03)
    ap.add_argument("--contact-mode", choices=["point", "face"], default="face")
    ap.add_argument("--finger-length", type=float, default=0.07)
    ap.add_argument("--finger-height", type=float, default=0.02)
    ap.add_argument("--heatmap-thres", type=float, default=0.001)
    ap.add_argument("--local-thres", type=float, default=0.001)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-pair", action="store_true")
    ap.add_argument("--pretty", action="store_true")
    args = ap.parse_args()

    rgb, depth = load_rgb_depth(args.rgb, args.depth)
    H, W = depth.shape
    if args.intrinsics:
        K = parse_vec(args.intrinsics, 9).reshape(3, 3)
    else:
        if None in (args.fx, args.fy, args.cx, args.cy):
            raise SystemExit("need --intrinsics or --fx --fy --cx --cy")
        K = np.array([[args.fx, 0, args.cx], [0, args.fy, args.cy], [0, 0, 1]], float)

    objects = load_objects_npz(args.masks)
    cfg = ObjectPipelineConfig(
        checkpoint_path=args.checkpoint, center_num=args.center_num,
        local_k=args.local_k, grid_size=args.grid_size,
        grasp_nms=args.grasp_nms, min_object_pixels=args.min_object_pixels,
        heatmap_thres=args.heatmap_thres, local_thres=args.local_thres,
        min_points=args.min_points,
        device=args.device)
    pipe = HGGDObjectPipeline(cfg)
    result = pipe.infer(rgb, depth, K, objects)

    # 按物体取点云，配对
    pairs_out = []
    if not args.no_pair:
        gravity = parse_vec(args.gravity, 3)
        by_obj = {}
        for c in result["candidates"]:
            by_obj.setdefault(int(c["object_id"]), []).append(c)
        for obj in objects:
            cs = by_obj.get(int(obj.object_id), [])
            left = [c for c in cs if c["side"] == "left"]
            right = [c for c in cs if c["side"] == "right"]
            if not left or not right:
                continue
            pts = object_points_from_mask(rgb, depth, K, obj.mask)
            if len(pts) < 20:
                continue
            pairs = pair_object_candidates(
                left, right, pts, mass=args.mass, mu=args.mu,
                gravity=gravity, max_pairs=3)
            for p in pairs:
                d = p.to_dict()
                d["object_id"] = int(obj.object_id)
                d["class_name"] = obj.class_name
                pairs_out.append(d)

    out = {
        "config": {
            "mass": args.mass, "mu": args.mu,
            "gravity": args.gravity, "grid_size": args.grid_size,
            "center_num": args.center_num, "local_k": args.local_k,
            "grasp_nms": args.grasp_nms,
        },
        "objects": result["objects"],
        "candidates": result["candidates"],
        "pairs": pairs_out,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2 if args.pretty else None, ensure_ascii=False)
    print("objects=%d candidates=%d pairs=%d -> %s" % (
        len(result["objects"]), len(result["candidates"]), len(pairs_out), args.output))
    for p in pairs_out[:5]:
        print("obj=%s pair=%s score=%.3f FC=%s resid=%.3e" % (
            p.get("object_id"), p.get("pair"), p["score"],
            p["quality"]["force_closure"], p["quality"]["residual"]))


if __name__ == "__main__":
    main()
