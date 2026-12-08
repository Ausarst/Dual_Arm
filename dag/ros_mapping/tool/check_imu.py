#!/usr/bin/env python3
"""静态 IMU：频率、零偏、噪声、重力模长。"""
from __future__ import annotations

import argparse

import numpy as np
import rosbag


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bag")
    p.add_argument("--topic", default="/camera/gyro_accel/sample")
    p.add_argument("--warmup", type=float, default=0.0,
                   help="丢弃开头多少秒")
    args = p.parse_args()

    stamps, gyro, accel = [], [], []
    with rosbag.Bag(args.bag, "r") as bag:
        for _, msg, _ in bag.read_messages(topics=[args.topic]):
            stamps.append(msg.header.stamp.to_sec())
            gyro.append([msg.angular_velocity.x,
                         msg.angular_velocity.y,
                         msg.angular_velocity.z])
            accel.append([msg.linear_acceleration.x,
                          msg.linear_acceleration.y,
                          msg.linear_acceleration.z])
    if len(stamps) < 3:
        raise SystemExit("IMU 消息太少")
    stamps = np.asarray(stamps)
    gyro = np.asarray(gyro)
    accel = np.asarray(accel)
    mask = stamps >= stamps[0] + args.warmup
    stamps, gyro, accel = stamps[mask], gyro[mask], accel[mask]
    dt = np.diff(stamps)

    print("samples:", len(stamps))
    print("duration: %.3fs" % (stamps[-1] - stamps[0]))
    print("rate: %.2f Hz" % (1.0 / np.median(dt)))
    print("max gap: %.3f ms" % (np.max(dt) * 1000))
    print("gyro mean [rad/s]:", np.round(gyro.mean(axis=0), 6))
    print("gyro std  [rad/s]:", np.round(gyro.std(axis=0), 6))
    print("accel mean [m/s^2]:", np.round(accel.mean(axis=0), 6))
    print("accel std  [m/s^2]:", np.round(accel.std(axis=0), 6))
    print("gravity norm: %.4f m/s^2" % np.linalg.norm(accel.mean(axis=0)))


if __name__ == "__main__":
    main()
