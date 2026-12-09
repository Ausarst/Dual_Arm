#!/usr/bin/env python3
"""在运行中的 Orbbec ROS 节点上自动扫描一个曝光/增益参数。

流程：
  设置参数 -> 等待稳定 -> 订阅图像 -> 计算亮度和过曝 -> 记录 -> 下一档
"""
from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import numpy as np
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

try:
    from orbbec_camera.srv import SetBool, SetInt32
except ImportError as e:
    SetBool = None
    SetInt32 = None
    _SRV_IMPORT_ERROR = e


DEFAULT_VALUES = {
    "gain": [16, 24, 32, 48, 64, 96, 128],
    "exposure_color": [100, 200],
    "exposure_ir": [10000, 20000],
}


class Collector:
    def __init__(self, topic, timeout=3.0):
        self.bridge = CvBridge()
        self.frames = []
        self.timeout = timeout
        self.sub = rospy.Subscriber(topic, Image, self.cb, queue_size=1)

    def cb(self, msg):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, "passthrough")
        except Exception:
            return
        self.frames.append(img)
        if len(self.frames) > 60:
            self.frames.pop(0)

    def clear(self):
        self.frames = []

    def wait_frames(self, n):
        deadline = time.time() + self.timeout
        while len(self.frames) < n and time.time() < deadline:
            rospy.sleep(0.02)
        return list(self.frames[-n:])


def gray_of(img):
    if img.ndim == 3:
        return img.mean(axis=2)
    return img.astype(np.float32)


def metrics(frames):
    means, clips, darks, bands = [], [], [], []
    for img in frames:
        g = gray_of(img)
        means.append(float(g.mean()))
        if img.ndim == 3:
            clips.append(float((img.max(axis=2) >= 250).mean()))
        else:
            clips.append(float((g >= 250).mean()))
        darks.append(float((g <= 5).mean()))
        rows = g.mean(axis=1)
        bands.append(float(np.std(rows - rows.mean()) / max(rows.mean(), 1.0)))
    return {
        "mean": float(np.mean(means)),
        "p95": float(np.percentile(np.concatenate([gray_of(x).ravel() for x in frames]), 95)),
        "clip": float(np.mean(clips)),
        "dark": float(np.mean(darks)),
        "band": float(np.median(bands)),
    }


def stream_names(stream):
    if stream == "left_ir":
        return ["left_ir"]
    if stream == "right_ir":
        return ["right_ir"]
    if stream == "ir":
        return ["left_ir", "right_ir"]
    return [stream]


def call_int(service, value):
    proxy = rospy.ServiceProxy(service, SetInt32)
    resp = proxy(int(value))
    return bool(getattr(resp, "success", True))


def call_bool(service, value):
    proxy = rospy.ServiceProxy(service, SetBool)
    resp = proxy(bool(value))
    return bool(getattr(resp, "success", True))


def service_available(name):
    try:
        rospy.wait_for_service(name, timeout=0.5)
        return True
    except rospy.ROSException:
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stream", default="left_ir",
                   choices=["left_ir", "right_ir", "ir", "color", "depth"])
    p.add_argument("--param", default="gain", choices=["gain", "exposure"])
    p.add_argument("--values", default="",
                   help="逗号分隔；不填用默认档位")
    p.add_argument("--topic", default="")
    p.add_argument("--service-prefix", default="/camera")
    p.add_argument("--fixed-exposure", type=int, default=None,
                   help="先固定曝光值；IR 用 us，color 用 100us")
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--settle", type=float, default=0.8)
    p.add_argument("--target-mean", type=float, nargs=2, default=[80.0, 150.0])
    p.add_argument("--max-clip", type=float, default=0.02)
    p.add_argument("--max-band", type=float, default=0.35)
    p.add_argument("--out", default="")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    if args.param == "exposure":
        default = (DEFAULT_VALUES["exposure_ir"] if "ir" in args.stream
                   else DEFAULT_VALUES["exposure_color"])
    else:
        default = DEFAULT_VALUES["gain"]
    values = ([int(x) for x in args.values.split(",") if x.strip()]
              if args.values else default)

    if args.stream in ("left_ir", "right_ir", "ir"):
        topic = args.topic or "/camera/left_ir/image_raw"
    elif args.stream == "color":
        topic = args.topic or "/camera/color/image_raw"
    else:
        topic = args.topic or "/camera/depth/image_raw"

    streams = stream_names(args.stream)
    if args.dry_run:
        print("streams:", streams)
        print("topic:", topic)
        print("param:", args.param, "values:", values)
        return

    if SetInt32 is None:
        raise SystemExit("无法导入 orbbec_camera/srv/SetInt32: %s" % _SRV_IMPORT_ERROR)

    rospy.init_node("orbbec_auto_tune", anonymous=True)
    collector = Collector(topic)
    rospy.sleep(0.3)

    # 先关闭自动曝光
    for s in streams:
        svc = "%s/set_%s_auto_exposure" % (args.service_prefix, s)
        if service_available(svc):
            try:
                call_bool(svc, False)
                print("auto exposure off:", svc)
            except Exception as e:
                print("auto exposure off failed:", svc, e)

    if args.fixed_exposure is not None:
        for s in streams:
            svc = "%s/set_%s_exposure" % (args.service_prefix, s)
            if service_available(svc):
                call_int(svc, args.fixed_exposure)
                print("fixed exposure %s=%d" % (svc, args.fixed_exposure))

    results = []
    for v in values:
        ok = True
        for s in streams:
            svc = "%s/set_%s_%s" % (args.service_prefix, s, args.param)
            if not service_available(svc):
                print("missing service:", svc)
                ok = False
                break
            try:
                if not call_int(svc, v):
                    print("set failed:", svc, v)
            except Exception as e:
                print("set failed:", svc, e)
                ok = False
                break
        if not ok:
            continue
        rospy.sleep(args.settle)
        collector.clear()
        frames = collector.wait_frames(args.frames)
        if len(frames) < max(3, args.frames // 2):
            print("not enough frames for", v, len(frames))
            continue
        m = metrics(frames)
        m["value"] = v
        results.append(m)
        print("value=%5d mean=%6.2f p95=%6.1f clip=%.4f dark=%.4f band=%.3f"
              % (v, m["mean"], m["p95"], m["clip"], m["dark"], m["band"]))

    if not results:
        raise SystemExit("no valid result")

    # 优先满足 clip/mean/band，再按 mean 接近目标中心排序
    lo, hi = args.target_mean
    mid = (lo + hi) / 2.0

    def valid(m):
        return (m["clip"] <= args.max_clip and lo <= m["mean"] <= hi
                and m["band"] <= args.max_band)

    good = [m for m in results if valid(m)]
    if good:
        best = min(good, key=lambda m: (m["band"], abs(m["mean"] - mid)))
        status = "PASS"
    else:
        best = min(results, key=lambda m: (m["clip"], abs(m["mean"] - mid)))
        status = "NO_PASS"

    print("\nbest:", json.dumps(best, ensure_ascii=False))
    print("status:", status)
    if status == "NO_PASS" and best["clip"] > args.max_clip:
        print("提示：最低档仍然过曝时，继续降 exposure 可能重新引入频闪；")
        print("      优先降低 laser_energy_level / 环境光 / 加 ND。")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"topic": topic, "param": args.param,
                       "fixed_exposure": args.fixed_exposure,
                       "target_mean": args.target_mean,
                       "max_clip": args.max_clip,
                       "max_band": args.max_band,
                       "results": results, "best": best,
                       "status": status}, f, indent=2, ensure_ascii=False)
        print("saved:", args.out)


if __name__ == "__main__":
    main()
