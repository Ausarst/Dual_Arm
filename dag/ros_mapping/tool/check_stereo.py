#!/usr/bin/env python3
"""双目左/右 IR 的同步和视差有效性粗检。"""
from __future__ import annotations

import argparse
import bisect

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
    p.add_argument("--left", default="/camera/left_ir/image_raw")
    p.add_argument("--right", default="/camera/right_ir/image_raw")
    p.add_argument("--max-pairs", type=int, default=30)
    args = p.parse_args()

    bridge = CvBridge()
    left, right = [], []
    with rosbag.Bag(args.bag, "r") as bag:
        for topic, msg, _ in bag.read_messages(topics=[args.left, args.right]):
            if topic == args.left:
                left.append(msg)
            else:
                right.append(msg)
    left.sort(key=lambda m: m.header.stamp.to_sec())
    right.sort(key=lambda m: m.header.stamp.to_sec())
    rs = [m.header.stamp.to_sec() for m in right]

    sgbm = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=64, blockSize=5,
        P1=8 * 5 * 5, P2=32 * 5 * 5, uniquenessRatio=10,
        speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    pairs = 0
    valid_ratios, medians = [], []
    for lm in left:
        t = lm.header.stamp.to_sec()
        j = bisect.bisect_left(rs, t)
        cands = [k for k in (j - 1, j) if 0 <= k < len(right)]
        if not cands:
            continue
        k = min(cands, key=lambda q: abs(rs[q] - t))
        if abs(rs[k] - t) > 0.01:
            continue
        L = to_gray(lm, bridge)
        R = to_gray(right[k], bridge)
        if L.shape != R.shape:
            continue
        disp = sgbm.compute(L, R).astype(np.float32) / 16.0
        valid = disp[disp > 0]
        valid_ratios.append(len(valid) / max(disp.size, 1))
        if len(valid):
            medians.append(float(np.median(valid)))
        pairs += 1
        if pairs >= args.max_pairs:
            break

    print("left messages:", len(left), "right messages:", len(right))
    print("paired:", pairs)
    if valid_ratios:
        print("disparity valid ratio median: %.3f" % np.median(valid_ratios))
        print("disparity median: %.3f px" % np.median(medians))
    print("注意：这是未校正图像的粗检；正式结果要用 stereoRectify 后计算。")


if __name__ == "__main__":
    main()
