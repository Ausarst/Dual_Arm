"""按时间戳保存 RGB-D 帧的滑动缓冲。"""
from __future__ import annotations

from typing import Iterable, Optional

from frame_types import Frame


class FrameBuffer:
    def __init__(self, frames: Optional[Iterable[Frame]] = None,
                 max_window_sec: float = 1.0):
        self.frames = sorted(list(frames or []), key=lambda f: f.stamp)
        self.max_window_sec = float(max_window_sec)

    def extend(self, frames: Iterable[Frame]):
        self.frames.extend(frames)
        self.frames.sort(key=lambda f: f.stamp)

    def append(self, frame: Frame):
        self.frames.append(frame)
        self.frames.sort(key=lambda f: f.stamp)

    def prune(self, center_stamp: float):
        lo = center_stamp - 0.5 * self.max_window_sec
        self.frames = [f for f in self.frames if f.stamp >= lo]

    def nearest(self, stamp: float,
                lo: Optional[float] = None,
                hi: Optional[float] = None,
                max_dt: Optional[float] = None) -> Optional[Frame]:
        """返回时间上最接近 stamp 且落在 [lo, hi] 内的帧。"""
        best = None
        best_dt = None
        for f in self.frames:
            if lo is not None and f.stamp <= lo:
                continue
            if hi is not None and f.stamp > hi:
                continue
            dt = abs(f.stamp - stamp)
            if max_dt is not None and dt > max_dt:
                continue
            if best_dt is None or dt < best_dt:
                best = f
                best_dt = dt
        return best

    def last_stamp(self) -> float:
        if not self.frames:
            return 0.0
        return self.frames[-1].stamp

    def __len__(self):
        return len(self.frames)
