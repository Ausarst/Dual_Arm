#!/usr/bin/env python3
"""量化彩色图像亮度和过曝比例。"""
from __future__ import annotations

import argparse

import numpy as np
import rosbag
from cv_bridge import CvBridge


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bag")
    p.add_argument("--topic", default="/camera/color/image_raw")
    p.add_argument("--max-frames", type=int, default=120)
    args = p.parse_args()

    bridge = CvBridge()
    means, p95s, p99s, clips, darks = [], [], [], [], []
    ch_clips = []
    with rosbag.Bag(args.bag, "r") as bag:
        for i, (_, msg, _) in enumerate(bag.read_messages(topics=[args.topic])):
            if i >= args.max_frames:
                break
            img = bridge.imgmsg_to_cv2(msg, "passthrough")
            if img.ndim == 3:
                rgb = img.astype(np.float32)
                gray = rgb.mean(axis=2)
                # 任一通道饱和都算过曝；灰度均值可能掩盖单通道饱和
                clips.append(float((rgb.max(axis=2) >= 250).mean()))
                ch_clips.append([
                    float((rgb[:, :, 0] >= 250).mean()),
                    float((rgb[:, :, 1] >= 250).mean()),
                    float((rgb[:, :, 2] >= 250).mean()),
                ])
            else:
                gray = img.astype(np.float32)
                clips.append(float((gray >= 250).mean()))
            means.append(float(gray.mean()))
            p95s.append(float(np.percentile(gray, 95)))
            p99s.append(float(np.percentile(gray, 99)))
            darks.append(float((gray <= 5).mean()))

    if not means:
        raise SystemExit("no frames")
    print("topic:", args.topic)
    print("frames:", len(means))
    print("mean gray: %.2f" % np.mean(means))
    print("p95 gray:  %.2f" % np.mean(p95s))
    print("p99 gray:  %.2f" % np.mean(p99s))
    print("any channel >=250 ratio: %.4f" % np.mean(clips))
    if ch_clips:
        arr = np.asarray(ch_clips)
        print("R/G/B >=250 ratio: %.4f / %.4f / %.4f" %
              tuple(arr.mean(axis=0)))
    print("dark <=5 ratio:      %.4f" % np.mean(darks))
    print("提示：clipped > 0.02 基本可判过曝；mean 80~150 通常较合适。")


if __name__ == "__main__":
    main()
