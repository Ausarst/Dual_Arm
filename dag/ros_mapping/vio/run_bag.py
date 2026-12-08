#!/usr/bin/env python3
"""Run the offline RGB-D + IMU VIO prototype on a ROS1 bag."""
from __future__ import annotations

import argparse
import bisect
import os

import cv2
import numpy as np
import rosbag
import yaml
from cv_bridge import CvBridge

try:
    from ..frame_types import Frame
except ImportError:
    from frame_types import Frame

from .estimator import VIOConfig, VIOEstimator
from .imu_buffer import IMUBuffer, IMUSample

try:
    from ..tsdf_map import TSDFConfig, TSDFMap
except ImportError:
    from tsdf_map import TSDFConfig, TSDFMap


def load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def image_to_np(msg, bridge):
    img = bridge.imgmsg_to_cv2(msg, "passthrough")
    if msg.encoding in ("rgb8", "bgr8"):
        if msg.encoding == "bgr8":
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif msg.encoding == "mono8":
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img = bridge.imgmsg_to_cv2(msg, "rgb8")
    return img


def depth_to_m(msg, bridge):
    d = bridge.imgmsg_to_cv2(msg, "passthrough")
    if msg.encoding == "16UC1":
        return d.astype(np.float32) * 0.001
    return d.astype(np.float32)


def read_bag(path, cfg):
    bridge = CvBridge()
    color = []
    depth = []
    imu_samples = []
    T_c_i = np.eye(4)
    with rosbag.Bag(path, "r") as bag:
        for topic, msg, _ in bag.read_messages(
                topics=["/camera/color/image_raw",
                        "/camera/color/camera_info",
                        "/camera/depth/image_raw",
                        "/camera/gyro_accel/sample",
                        "/camera/depth_to_gyro"]):
            if topic == "/camera/color/image_raw":
                color.append(msg)
            elif topic == "/camera/depth/image_raw":
                depth.append(msg)
            elif topic == "/camera/gyro_accel/sample":
                imu_samples.append(IMUSample(
                    stamp=msg.header.stamp.to_sec(),
                    gyro=np.array([msg.angular_velocity.x,
                                   msg.angular_velocity.y,
                                   msg.angular_velocity.z], float),
                    accel=np.array([msg.linear_acceleration.x,
                                    msg.linear_acceleration.y,
                                    msg.linear_acceleration.z], float),
                ))
            elif topic == "/camera/depth_to_gyro":
                R = np.array(msg.rotation, float).reshape(3, 3)
                t = np.array(msg.translation, float).reshape(3)
                T_gyro_depth = np.eye(4)
                T_gyro_depth[:3, :3] = R
                T_gyro_depth[:3, 3] = t
                # message is depth_to_gyro; T_c_i needs IMU -> camera
                T_c_i = np.linalg.inv(T_gyro_depth)

    color.sort(key=lambda m: m.header.stamp.to_sec())
    depth.sort(key=lambda m: m.header.stamp.to_sec())
    d_stamps = [m.header.stamp.to_sec() for m in depth]
    frames = []
    for c in color:
        t = c.header.stamp.to_sec()
        j = bisect.bisect_left(d_stamps, t)
        cands = [k for k in (j - 1, j) if 0 <= k < len(depth)]
        if not cands:
            continue
        k = min(cands, key=lambda q: abs(d_stamps[q] - t))
        if abs(d_stamps[k] - t) > 0.02:
            continue
        K = None
        # camera_info is read separately below
        frames.append((c, depth[k], K, t))

    # second pass for camera_info
    info = None
    with rosbag.Bag(path, "r") as bag:
        for topic, msg, _ in bag.read_messages(
                topics=["/camera/color/camera_info"]):
            info = msg
            break
    if info is not None:
        K = np.array(info.K, float).reshape(3, 3)
        frames = [(c, d, K, t) for c, d, _, t in frames]

    out = []
    for c, d, K, t in frames:
        if K is None:
            continue
        out.append(Frame(
            rgb=image_to_np(c, bridge),
            depth=depth_to_m(d, bridge),
            K=K,
            stamp=t,
            frame_id=c.header.frame_id,
        ))
    out.sort(key=lambda f: f.stamp)
    return out, IMUBuffer(imu_samples), T_c_i


def fuse_tsdf(frames, keyframes, cfg, out_dir):
    """用 VIO 关键帧位姿把 RGB-D 融合成 TSDF，保存 map.ply/map.obj。"""
    cfg_tsdf = cfg.get("tsdf", {})
    tsdf = TSDFMap(TSDFConfig(**cfg_tsdf))
    for kf in keyframes:
        frame = min(frames, key=lambda f: abs(f.stamp - kf.stamp))
        tsdf.integrate(frame.rgb, frame.depth, frame.K, kf.T_w_c)
    tsdf.save(os.path.join(out_dir, "map.ply"),
              os.path.join(out_dir, "map.obj"))
    print("saved TSDF map:", os.path.join(out_dir, "map.ply"))


def save_trajectory(path, keyframes):
    with open(path, "w", encoding="utf-8") as f:
        for kf in keyframes:
            T = kf.T_w_c
            q = np.zeros(4)
            from scipy.spatial.transform import Rotation as R
            q = R.from_matrix(T[:3, :3]).as_quat()
            f.write("%.6f %.9f %.9f %.9f %.9f %.9f %.9f %.9f\n" % (
                kf.stamp,
                T[0, 3], T[1, 3], T[2, 3],
                q[0], q[1], q[2], q[3]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bag", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--out", default="vio_out")
    p.add_argument("--no-tsdf", action="store_true",
                   help="只输出轨迹，不融合 TSDF")
    args = p.parse_args()
    cfg = load_cfg(args.config)
    vcfg = VIOConfig(**cfg.get("vio", {}))
    frames, imu, T_c_i = read_bag(args.bag, cfg)
    print("frames=%d imu=%d T_c_i=\n%s" %
          (len(frames), len(imu.samples), np.round(T_c_i, 4)))
    if not frames:
        raise SystemExit("no synchronized frames")
    estimator = VIOEstimator(vcfg)
    kfs = estimator.run(frames, imu, T_c_i)
    os.makedirs(args.out, exist_ok=True)
    save_trajectory(os.path.join(args.out, "vio_trajectory.txt"), kfs)
    print("saved", os.path.join(args.out, "vio_trajectory.txt"),
          "keyframes", len(kfs))
    if not args.no_tsdf and kfs:
        fuse_tsdf(frames, kfs, cfg, args.out)


if __name__ == "__main__":
    main()
