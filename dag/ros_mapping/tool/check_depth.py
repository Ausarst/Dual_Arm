#!/usr/bin/env python3
"""深度图中心 ROI 的精度/噪声检查。"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import rosbag
from cv_bridge import CvBridge


def depth_to_m(msg, bridge):
    d = bridge.imgmsg_to_cv2(msg, "passthrough")
    if msg.encoding == "16UC1":
        return d.astype(np.float32) * 0.001
    return d.astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bag")
    p.add_argument("--topic", default="/camera/depth/image_raw")
    p.add_argument("--distance", type=float, default=None,
                   help="可选的真实距离，米")
    p.add_argument("--roi-frac", type=float, default=0.2,
                   help="中心 ROI 占图像宽高的比例")
    p.add_argument("--max-frames", type=int, default=300)
    args = p.parse_args()

    bridge = CvBridge()
    medians, valid_ratios = [], []
    with rosbag.Bag(args.bag, "r") as bag:
        for i, (_, msg, _) in enumerate(bag.read_messages(topics=[args.topic])):
            if i >= args.max_frames:
                break
            d = depth_to_m(msg, bridge)
            h, w = d.shape
            rh = max(1, int(h * args.roi_frac))
            rw = max(1, int(w * args.roi_frac))
            y0, y1 = h // 2 - rh // 2, h // 2 + rh // 2
            x0, x1 = w // 2 - rw // 2, w // 2 + rw // 2
            roi = d[y0:y1, x0:x1]
            valid = roi[np.isfinite(roi) & (roi > 0)]
            valid_ratios.append(len(valid) / max(roi.size, 1))
            if len(valid):
                medians.append(float(np.median(valid)))

    if not medians:
        raise SystemExit("没有有效深度")
    med = np.asarray(medians)
    print("frames:", len(med))
    print("ROI valid ratio median: %.3f" % np.median(valid_ratios))
    print("ROI depth median: %.4f m" % np.median(med))
    print("ROI depth mean:   %.4f m" % np.mean(med))
    print("ROI depth std:    %.4f m" % np.std(med))
    print("ROI depth p5/p95: %.4f / %.4f m" %
          (np.percentile(med, 5), np.percentile(med, 95)))
    if args.distance is not None:
        err = med - args.distance
        print("ground truth: %.4f m" % args.distance)
        print("median error: %.4f m" % np.median(err))
        print("mean error:   %.4f m" % np.mean(err))
        print("abs error p95: %.4f m" % np.percentile(np.abs(err), 95))


if __name__ == "__main__":
    main()
