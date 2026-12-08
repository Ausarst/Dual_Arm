#!/usr/bin/env python3
"""检查 Orbbec 外参话题，估计双目的基线。"""
from __future__ import annotations

import argparse

import numpy as np
import rosbag


TOPICS = [
    "/camera/depth_to_color",
    "/camera/depth_to_left_ir",
    "/camera/depth_to_right_ir",
    "/camera/depth_to_gyro",
    "/camera/depth_to_accel",
]


def T_from_msg(msg):
    T = np.eye(4)
    T[:3, :3] = np.asarray(msg.rotation, float).reshape(3, 3)
    T[:3, 3] = np.asarray(msg.translation, float).reshape(3)
    return T


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bag")
    args = p.parse_args()
    found = {}
    with rosbag.Bag(args.bag, "r") as bag:
        for topic, msg, _ in bag.read_messages(topics=TOPICS):
            found[topic] = msg
    for topic in TOPICS:
        if topic not in found:
            print(topic, "MISSING")
            continue
        T = T_from_msg(found[topic])
        print("\n" + topic)
        print("translation [m]:", np.round(T[:3, 3], 6))
        print("rotation:\n", np.round(T[:3, :3], 6))
    if ("/camera/depth_to_left_ir" in found and
            "/camera/depth_to_right_ir" in found):
        Tl = T_from_msg(found["/camera/depth_to_left_ir"])
        Tr = T_from_msg(found["/camera/depth_to_right_ir"])
        # both are depth->ir; left->right = T_right * inv(T_left)
        T_lr = Tr @ np.linalg.inv(Tl)
        print("\nleft->right baseline: %.6f m" %
              np.linalg.norm(T_lr[:3, 3]))


if __name__ == "__main__":
    main()
