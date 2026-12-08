"""RGB-D 数据源：实时 ROS 话题，或离线 rosbag。"""
from __future__ import annotations

import bisect
import queue
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import rospy
import rosbag
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from sensor_msgs.msg import CameraInfo, Image

from frame_types import Frame


@dataclass
class SourceConfig:
    color_topic: str = "/camera/color/image_raw"
    depth_topic: str = "/camera/aligned_depth_to_color/image_raw"
    info_topic: str = "/camera/color/camera_info"
    depth_scale: float = 0.001
    sync_slop: float = 0.03


class TopicRGBDSource:
    """实时订阅；也可以直接配合 rosbag play 使用。"""

    def __init__(self, cfg: SourceConfig):
        self.cfg = cfg
        self.bridge = CvBridge()
        self.q = queue.Queue(maxsize=1)

        rgb_sub = Subscriber(cfg.color_topic, Image)
        depth_sub = Subscriber(cfg.depth_topic, Image)
        info_sub = Subscriber(cfg.info_topic, CameraInfo)
        self.sync = ApproximateTimeSynchronizer(
            [rgb_sub, depth_sub, info_sub],
            queue_size=10,
            slop=cfg.sync_slop,
        )
        self.sync.registerCallback(self._cb)

    def _cb(self, rgb_msg, depth_msg, info_msg):
        try:
            rgb = self.bridge.imgmsg_to_cv2(rgb_msg, "rgb8")
            depth_raw = self.bridge.imgmsg_to_cv2(depth_msg, "passthrough")
            depth = depth_raw.astype(np.float32) * self.cfg.depth_scale
            K = np.array(info_msg.K, dtype=np.float64).reshape(3, 3)
            frame = Frame(
                rgb=rgb,
                depth=depth,
                K=K,
                stamp=rgb_msg.header.stamp.to_sec(),
                frame_id=rgb_msg.header.frame_id,
            )
            if self.q.full():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
            self.q.put_nowait(frame)
        except Exception as exc:
            rospy.logwarn("RGB-D frame conversion failed: %s", exc)

    def next_frame(self, timeout: float = 1.0) -> Optional[Frame]:
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None


class BagRGBDSource:
    """离线 rosbag：一次性读取并做近似时间同步。

    注意：会把消息留在内存里；大 bag 建议用 rosbag play + TopicRGBDSource。
    """

    def __init__(self, bag_path: str, cfg: SourceConfig,
                 candidate_hz: float = 0.0,
                 sample_hz: float = None):
        self.cfg = cfg
        # candidate_hz 是候选帧频率，不是 VO/TSDF 处理频率。
        # 保留 sample_hz 关键字只是为了兼容旧调用。
        self.candidate_hz = float(
            candidate_hz if candidate_hz is not None else (sample_hz or 0.0))
        self.bridge = CvBridge()
        self.frames = []
        self._load(bag_path)
        if self.candidate_hz > 0:
            before = len(self.frames)
            self.frames = self._uniform_sample(self.frames, self.candidate_hz)
            rospy.loginfo(
                "candidate sampling: %.2f Hz, %d -> %d frames",
                self.candidate_hz, before, len(self.frames))

    def _msg_to_frame(self, rgb_msg, depth_msg, info_msg) -> Frame:
        rgb = self.bridge.imgmsg_to_cv2(rgb_msg, "rgb8")
        depth_raw = self.bridge.imgmsg_to_cv2(depth_msg, "passthrough")
        depth = depth_raw.astype(np.float32) * self.cfg.depth_scale
        K = np.array(info_msg.K, dtype=np.float64).reshape(3, 3)
        return Frame(
            rgb=rgb,
            depth=depth,
            K=K,
            stamp=rgb_msg.header.stamp.to_sec(),
            frame_id=rgb_msg.header.frame_id,
        )

    def _load(self, bag_path: str):
        colors, depths, infos = [], [], []
        with rosbag.Bag(bag_path, "r") as bag:
            for topic, msg, _ in bag.read_messages(
                    topics=[self.cfg.color_topic,
                            self.cfg.depth_topic,
                            self.cfg.info_topic]):
                if topic == self.cfg.color_topic:
                    colors.append(msg)
                elif topic == self.cfg.depth_topic:
                    depths.append(msg)
                else:
                    infos.append(msg)

        if not colors or not depths or not infos:
            raise RuntimeError("rosbag 中缺少 color/depth/camera_info")

        colors.sort(key=lambda m: m.header.stamp.to_sec())
        depths.sort(key=lambda m: m.header.stamp.to_sec())
        infos.sort(key=lambda m: m.header.stamp.to_sec())

        d_stamps = [m.header.stamp.to_sec() for m in depths]
        i_stamps = [m.header.stamp.to_sec() for m in infos]

        for c in colors:
            t = c.header.stamp.to_sec()
            j = bisect.bisect_left(d_stamps, t)
            candidates = [k for k in (j - 1, j) if 0 <= k < len(depths)]
            if not candidates:
                continue
            kd = min(candidates, key=lambda k: abs(d_stamps[k] - t))
            if abs(d_stamps[kd] - t) > self.cfg.sync_slop:
                continue
            ki = bisect.bisect_left(i_stamps, t)
            icands = [k for k in (ki - 1, ki) if 0 <= k < len(infos)]
            if not icands:
                continue
            ki = min(icands, key=lambda k: abs(i_stamps[k] - t))
            try:
                self.frames.append(self._msg_to_frame(c, depths[kd], infos[ki]))
            except Exception:
                continue

    @staticmethod
    def _uniform_sample(frames, hz: float):
        """按固定时间网格取最近帧，避免按消息序号抽帧。"""
        if hz <= 0 or len(frames) < 2:
            return frames
        frames = sorted(frames, key=lambda f: f.stamp)
        stamps = [f.stamp for f in frames]
        period = 1.0 / hz
        t0 = stamps[0]
        t_last = stamps[-1]
        selected = []
        last_idx = -1
        n = 0
        while True:
            target = t0 + n * period
            if target > t_last + 1e-9:
                break
            j = bisect.bisect_left(stamps, target)
            candidates = [k for k in (j - 1, j) if 0 <= k < len(frames)]
            if candidates:
                k = min(candidates, key=lambda q: abs(stamps[q] - target))
                # 离网格太远的帧不要，避免把 jitter 当成采样点。
                if abs(stamps[k] - target) <= 0.5 * period and k != last_idx:
                    selected.append(frames[k])
                    last_idx = k
            n += 1
        return selected

    def next_frame(self, timeout: float = 0.0) -> Optional[Frame]:
        if not self.frames:
            return None
        return self.frames.pop(0)
