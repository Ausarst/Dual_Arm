#!/usr/bin/env python3
"""rosrun wrapper: HGGD/object_serv.py.

默认用当前 python；如果当前环境没有 torch，自动切到 hggd_env。
可用 HGGD_PYTHON 覆盖解释器，HGGD_DIR 覆盖 HGGD 路径。
"""
import os
import runpy
import sys

HGGD = os.environ.get("HGGD_DIR", "/home/smart/Dual_Arm/HGGD")
if not os.path.isdir(HGGD):
    raise SystemExit("HGGD_DIR not found: %s" % HGGD)

# 默认切到 hggd_env（HGGD 的 torch/cupoch/pinocchio 都在这里）；
# 设置 HGGD_PYTHON 可覆盖，设置 HGGD_NO_REEXEC=1 可禁用。
py = os.environ.get("HGGD_PYTHON", "/home/smart/miniconda3/envs/hggd_env/bin/python")
if (os.environ.get("HGGD_NO_REEXEC", "") != "1" and os.path.exists(py)
        and os.path.realpath(py) != os.path.realpath(sys.executable)):
    env = dict(os.environ)
    ros_py = "/opt/ros/noetic/lib/python3/dist-packages"
    # pinocchio / pinocchio.casadi 在 ROS 的 3.8 site-packages 里，
    # 不在 /opt/ros/noetic/lib/python3/dist-packages。
    ros_site = "/opt/ros/noetic/lib/python3.8/site-packages"
    env_site = os.path.join(os.path.dirname(os.path.dirname(py)),
                            "lib", "python3.8", "site-packages")
    user_site = "/home/smart/.local/lib/python3.8/site-packages"
    # 让 hggd_env 的 torch 1.11+cu113 优先于 ~/.local 的 torch 2.4.1；
    # 同时保留 user site 里的 typing_extensions 等依赖。
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = ":".join([
        env_site, user_site, ros_py, ros_site, HGGD, env.get("PYTHONPATH", "")
    ])
    os.execve(py, [py, os.path.abspath(__file__)] + sys.argv[1:], env)

ROS_PY = "/opt/ros/noetic/lib/python3/dist-packages"
if ROS_PY not in sys.path:
    sys.path.append(ROS_PY)
if HGGD not in sys.path:
    sys.path.insert(0, HGGD)
os.chdir(HGGD)
runpy.run_path(os.path.join(HGGD, "object_serv.py"), run_name="__main__")
