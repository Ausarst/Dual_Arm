#!/usr/bin/env python3
"""用 TUM 格式轨迹 + rosbag 深度/RGB 做 TSDF 融合。

轨迹格式：
    timestamp tx ty tz qx qy qz qw
"""
from __future__ import annotations

import argparse
import bisect
import os
import sys

import cv2
import numpy as np
import open3d as o3d
import rosbag
from cv_bridge import CvBridge
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from tsdf_map import TSDFConfig, TSDFMap  # noqa: E402


def load_tbc(path):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise SystemExit("无法打开配置: " + path)
    m = fs.getNode("IMU.T_b_c1").mat()
    fs.release()
    if m is None or m.shape != (4, 4):
        raise SystemExit("配置里没有 4x4 的 IMU.T_b_c1")
    return np.asarray(m, float)


def load_traj(path):
    data = np.loadtxt(path, comments="#")
    if data.ndim == 1:
        data = data[None, :]
    assert data.shape[1] >= 8, "TUM 轨迹需要 8 列"
    data = data[np.argsort(data[:, 0])]
    T = []
    for row in data:
        q = row[4:8]
        Tk = np.eye(4)
        Tk[:3, :3] = R.from_quat(q).as_matrix()
        Tk[:3, 3] = row[1:4]
        T.append(Tk)
    return data[:, 0], T


def depth_to_m(msg, bridge):
    d = bridge.imgmsg_to_cv2(msg, "passthrough")
    if msg.encoding == "16UC1":
        return d.astype(np.float32) * 0.001
    return d.astype(np.float32)


def image_to_rgb(msg, bridge):
    img = bridge.imgmsg_to_cv2(msg, "passthrough")
    if msg.encoding == "mono8":
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if msg.encoding == "bgr8":
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img


def nearest_idx(stamps, t):
    j = bisect.bisect_left(stamps, t)
    cands = [k for k in (j - 1, j) if 0 <= k < len(stamps)]
    if not cands:
        return None
    return min(cands, key=lambda k: abs(stamps[k] - t))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bag", required=True)
    p.add_argument("--trajectory", required=True,
                   help="ORB-SLAM3 CameraTrajectory.txt，TUM 格式")
    p.add_argument("--depth-topic", default="/camera/depth/image_raw")
    p.add_argument("--info-topic", default="/camera/depth/camera_info")
    p.add_argument("--color-topic", default="",
                   help="可选 RGB 或 IR 话题；为空时只用深度")
    p.add_argument("--out", default="tsdf_out")
    p.add_argument("--voxel-length", type=float, default=0.005)
    p.add_argument("--sdf-trunc", type=float, default=0.02)
    p.add_argument("--depth-trunc", type=float, default=3.0)
    p.add_argument("--crop-min", type=float, nargs=3, default=None)
    p.add_argument("--crop-max", type=float, nargs=3, default=None)
    p.add_argument("--max-dt", type=float, default=0.05)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--no-obj", action="store_true",
                   help="只保存 map.ply，不提取 mesh/OBJ")
    p.add_argument("--pose-frame", choices=["camera", "body"], default="camera",
                   help="CameraTrajectory 对 IMU 传感器通常是 body；TSDF 需要 camera")
    p.add_argument("--config", default="",
                   help="--pose-frame body 时，从中读取 IMU.T_b_c1")
    args = p.parse_args()

    Tbc = None
    if args.pose_frame == "body":
        if not args.config:
            raise SystemExit("--pose-frame body 需要 --config")
        Tbc = load_tbc(args.config)
        print("T_b_c1:\n", np.round(Tbc, 6))

    stamps, poses = load_traj(args.trajectory)
    print("trajectory poses:", len(poses), "range", stamps[0], stamps[-1])

    bridge = CvBridge()
    K = None
    depth_msgs = []
    color_msgs = []
    topics = [args.depth_topic, args.info_topic]
    if args.color_topic:
        topics.append(args.color_topic)
    with rosbag.Bag(args.bag, "r") as bag:
        for topic, msg, _ in bag.read_messages(topics=topics):
            if topic == args.info_topic and K is None:
                K = np.array(msg.K, float).reshape(3, 3)
            elif topic == args.depth_topic:
                depth_msgs.append(msg)
            elif topic == args.color_topic:
                color_msgs.append(msg)

    if K is None:
        raise SystemExit("没有找到 camera_info")
    depth_msgs.sort(key=lambda m: m.header.stamp.to_sec())
    color_stamps = [m.header.stamp.to_sec() for m in color_msgs]
    tsdf = TSDFMap(TSDFConfig(
        voxel_length=args.voxel_length,
        sdf_trunc=args.sdf_trunc,
        depth_trunc=args.depth_trunc,
    ))
    used = 0
    for i in range(0, len(depth_msgs), max(args.stride, 1)):
        dm = depth_msgs[i]
        t = dm.header.stamp.to_sec()
        k = nearest_idx(stamps, t)
        if k is None or abs(stamps[k] - t) > args.max_dt:
            continue
        if not color_msgs:
            continue
        ci = nearest_idx(color_stamps, t)
        if ci is None or abs(color_stamps[ci] - t) > args.max_dt:
            continue
        rgb = image_to_rgb(color_msgs[ci], bridge)
        dep = depth_to_m(dm, bridge)
        T_w_c = poses[k] @ Tbc if Tbc is not None else poses[k]
        tsdf.integrate(rgb, dep, K, T_w_c)
        used += 1
        if used % 50 == 0:
            print("fused %d frames..." % used, flush=True)

    if used == 0:
        raise SystemExit("没有匹配到任何深度-轨迹帧")
    os.makedirs(args.out, exist_ok=True)
    pcd = tsdf.extract_point_cloud()
    if args.crop_min is not None and args.crop_max is not None:
        aabb = o3d.geometry.AxisAlignedBoundingBox(
            np.asarray(args.crop_min, float),
            np.asarray(args.crop_max, float))
        pcd = pcd.crop(aabb)
        print("cropped points:", len(pcd.points))
    ply_path = os.path.join(args.out, "map.ply")
    o3d.io.write_point_cloud(ply_path, pcd)
    if not args.no_obj:
        mesh = tsdf.extract_mesh()
        mesh.compute_vertex_normals()
        o3d.io.write_triangle_mesh(os.path.join(args.out, "map.obj"), mesh)
    print("fused frames:", used)
    print("saved:", ply_path)


if __name__ == "__main__":
    main()
