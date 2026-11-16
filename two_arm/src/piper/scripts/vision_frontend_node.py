#!/usr/bin/env python3
"""rosrun wrapper: HGGD/vision_frontend_node.py.

rosrun 只在 piper 包内找可执行文件；这个 wrapper 把 HGGD 目录加入
sys.path，再执行 HGGD 下的同名脚本。可用 HGGD_DIR 覆盖路径。
"""
import os
import runpy
import sys

HGGD = os.environ.get("HGGD_DIR", "/home/smart/Dual_Arm/HGGD")
if not os.path.isdir(HGGD):
    raise SystemExit("HGGD_DIR not found: %s" % HGGD)
# ROS Noetic python3 包（在 conda 环境里运行时需要）
ROS_PY = "/opt/ros/noetic/lib/python3/dist-packages"
if ROS_PY not in sys.path:
    sys.path.append(ROS_PY)
if HGGD not in sys.path:
    sys.path.insert(0, HGGD)
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
os.chdir(HGGD)
runpy.run_path(os.path.join(HGGD, "vision_frontend_node.py"), run_name="__main__")
