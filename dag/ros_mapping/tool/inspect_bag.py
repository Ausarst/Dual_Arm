#!/usr/bin/env python3
"""检查 RGB-D / stereo / IMU bag 的帧率、时间同步和覆盖范围。"""
from __future__ import annotations

import argparse
import bisect
from collections import defaultdict

import numpy as np
import rosbag


DEFAULTS = {
    "color": "/camera/color/image_raw",
    "depth": "/camera/depth/image_raw",
    "left": "/camera/left_ir/image_raw",
    "right": "/camera/right_ir/image_raw",
    "imu": "/camera/gyro_accel/sample",
    "extrinsics": [
        "/camera/depth_to_color",
        "/camera/depth_to_left_ir",
        "/camera/depth_to_right_ir",
        "/camera/depth_to_gyro",
        "/camera/depth_to_accel",
    ],
}


def stats(stamps):
    if len(stamps) < 2:
        return None
    dt = np.diff(stamps)
    return {
        "count": len(stamps),
        "duration": stamps[-1] - stamps[0],
        "hz": 1.0 / np.median(dt) if np.median(dt) > 0 else 0.0,
        "dt_med_ms": np.median(dt) * 1000,
        "dt_max_ms": np.max(dt) * 1000,
        "max_gap_ms": np.max(dt) * 1000,
    }


def nearest_offsets(query, ref):
    query = np.asarray(query, float)
    ref = np.asarray(ref, float)
    if len(query) == 0 or len(ref) == 0:
        return None
    idx = np.searchsorted(ref, query)
    idx = np.clip(idx, 1, len(ref) - 1)
    left = ref[idx - 1]
    right = ref[idx]
    choose = np.where(np.abs(left - query) < np.abs(right - query), idx - 1, idx)
    off = (ref[choose] - query) * 1000.0
    return {
        "median_ms": float(np.median(off)),
        "max_abs_ms": float(np.max(np.abs(off))),
        "p95_abs_ms": float(np.percentile(np.abs(off), 95)),
    }


def print_stats(name, stamps):
    s = stats(stamps)
    if s is None:
        print("%-10s missing or <2 messages" % name)
        return
    print("%-10s count=%d  duration=%.2fs  hz=%.2f  dt_med=%.2fms  max_gap=%.2fms"
          % (name, s["count"], s["duration"], s["hz"],
             s["dt_med_ms"], s["max_gap_ms"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bag")
    p.add_argument("--color", default=DEFAULTS["color"])
    p.add_argument("--depth", default=DEFAULTS["depth"])
    p.add_argument("--left", default=DEFAULTS["left"])
    p.add_argument("--right", default=DEFAULTS["right"])
    p.add_argument("--imu", default=DEFAULTS["imu"])
    args = p.parse_args()

    topics = [args.color, args.depth, args.left, args.right, args.imu] + \
        DEFAULTS["extrinsics"]
    stamps = defaultdict(list)
    ext_counts = defaultdict(int)
    with rosbag.Bag(args.bag, "r") as bag:
        for topic, msg, _ in bag.read_messages(topics=topics):
            if topic in DEFAULTS["extrinsics"]:
                ext_counts[topic] += 1
                continue
            stamps[topic].append(msg.header.stamp.to_sec())

    print("bag:", args.bag)
    print_stats("color", stamps[args.color])
    print_stats("depth", stamps[args.depth])
    print_stats("left_ir", stamps[args.left])
    print_stats("right_ir", stamps[args.right])
    print_stats("imu", stamps[args.imu])

    cd = nearest_offsets(stamps[args.color], stamps[args.depth])
    if cd:
        print("color-depth offset: median=%.3fms max_abs=%.3fms"
              % (cd["median_ms"], cd["max_abs_ms"]))
    lr = nearest_offsets(stamps[args.left], stamps[args.right])
    if lr:
        print("left-right offset: median=%.3fms max_abs=%.3fms"
              % (lr["median_ms"], lr["max_abs_ms"]))
    im = nearest_offsets(stamps[args.color], stamps[args.imu])
    if im:
        print("color-IMU offset: median=%.3fms max_abs=%.3fms"
              % (im["median_ms"], im["max_abs_ms"]))

    imu_stamps = np.asarray(stamps[args.imu], float)
    color_stamps = np.asarray(stamps[args.color], float)
    if len(imu_stamps) and len(color_stamps):
        inside = (color_stamps >= imu_stamps[0]) & (color_stamps <= imu_stamps[-1])
        print("color frames outside IMU coverage: %d / %d"
              % (int((~inside).sum()), len(color_stamps)))

    print("extrinsics:")
    for t in DEFAULTS["extrinsics"]:
        print("  %-32s %d" % (t, ext_counts[t]))


if __name__ == "__main__":
    main()
