#!/usr/bin/env python3
"""检查 TUM 轨迹和 rosbag 图像时间戳是否来自同一段数据。"""
from __future__ import annotations

import argparse
import bisect

import numpy as np
import rosbag


def nearest_offsets(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if not len(a) or not len(b):
        return None
    idx = np.searchsorted(b, a)
    idx = np.clip(idx, 1, len(b) - 1)
    left = b[idx - 1]
    right = b[idx]
    choose = np.where(np.abs(left - a) < np.abs(right - a), idx - 1, idx)
    return np.abs(b[choose] - a) * 1000.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bag", required=True)
    p.add_argument("--trajectory", required=True)
    p.add_argument("--topic", default="/camera/left_ir/image_raw")
    args = p.parse_args()

    traj = np.loadtxt(args.trajectory, comments="#")
    if traj.ndim == 1:
        traj = traj[None, :]
    traj_stamps = traj[:, 0]

    bag_stamps = []
    with rosbag.Bag(args.bag, "r") as bag:
        for _, msg, _ in bag.read_messages(topics=[args.topic]):
            bag_stamps.append(msg.header.stamp.to_sec())
    bag_stamps = np.asarray(bag_stamps, float)

    print("bag images:", len(bag_stamps),
          "bag header range:", bag_stamps[0], bag_stamps[-1])
    print("traj poses:", len(traj_stamps),
          "traj range:", traj_stamps[0], traj_stamps[-1])

    lo = max(bag_stamps[0], traj_stamps[0])
    hi = min(bag_stamps[-1], traj_stamps[-1])
    print("overlap:", hi - lo, "s")
    if hi <= lo:
        raise SystemExit("没有时间重叠，不是同一段数据或时钟域不同")

    inside = bag_stamps[(bag_stamps >= lo) & (bag_stamps <= hi)]
    off = nearest_offsets(inside, traj_stamps)
    print("overlap images:", len(inside))
    print("nearest traj offset median/max ms: %.3f / %.3f" %
          (np.median(off), np.max(off)))
    print("within 10 ms: %d / %d" % (int((off <= 10).sum()), len(off)))
    print("within 33 ms: %d / %d" % (int((off <= 33).sum()), len(off)))


if __name__ == "__main__":
    main()
