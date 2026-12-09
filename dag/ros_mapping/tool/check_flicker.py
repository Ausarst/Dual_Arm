#!/usr/bin/env python3
"""粗略量化图像横纹/频闪：行亮度不均匀度和帧间亮度波动。"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
import rosbag
from cv_bridge import CvBridge


def to_gray(msg, bridge):
    img = bridge.imgmsg_to_cv2(msg, "passthrough")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bag")
    p.add_argument("--topic", default="/camera/color/image_raw")
    p.add_argument("--max-frames", type=int, default=120)
    p.add_argument("--save-dir", default="")
    args = p.parse_args()

    bridge = CvBridge()
    band_scores, frame_means, stamps = [], [], []
    saved = 0
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
    with rosbag.Bag(args.bag, "r") as bag:
        for i, (_, msg, _) in enumerate(bag.read_messages(topics=[args.topic])):
            if i >= args.max_frames:
                break
            g = to_gray(msg, bridge)
            rows = g.mean(axis=1)
            # remove global brightness; horizontal bands remain
            band = rows - rows.mean()
            band_scores.append(float(np.std(band) / max(rows.mean(), 1.0)))
            frame_means.append(float(g.mean()))
            stamps.append(msg.header.stamp.to_sec())
            if args.save_dir and i in (0, len(frame_means) // 2):
                cv2.imwrite(os.path.join(args.save_dir, "frame_%03d.png" % i), g)
                saved += 1

    if not band_scores:
        raise SystemExit("no frames")
    band_scores = np.asarray(band_scores)
    frame_means = np.asarray(frame_means)
    print("topic:", args.topic)
    print("frames:", len(frame_means))
    print("mean brightness: %.2f" % frame_means.mean())
    print("temporal brightness std: %.3f" % frame_means.std())
    print("band score median: %.4f" % np.median(band_scores))
    print("band score p95:    %.4f" % np.percentile(band_scores, 95))
    print("band score max:    %.4f" % band_scores.max())

    if len(frame_means) >= 8:
        dt = np.median(np.diff(stamps))
        x = frame_means - frame_means.mean()
        spec = np.abs(np.fft.rfft(x))
        freqs = np.fft.rfftfreq(len(x), d=dt)
        k = int(np.argmax(spec[1:]) + 1)
        print("temporal peak: %.2f Hz" % freqs[k])
    if args.save_dir:
        print("saved frames:", args.save_dir, saved)


if __name__ == "__main__":
    main()
