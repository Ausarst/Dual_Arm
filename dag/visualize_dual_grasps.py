#!/usr/bin/env python3
"""把 DAGDiff 的 temp/ 输出画成一张 PNG。

用法:
    python3 visualize_dual_grasps.py --temp temp --topk 8 --out temp/dual_grasps.png

不需要 GPU，也不需要 Jupyter。
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def load_pt(path, default=None):
    if not os.path.exists(path):
        return default
    try:
        return torch.load(path, map_location="cpu")
    except TypeError:
        return torch.load(path, map_location="cpu")


def as_numpy(x):
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    return np.asarray(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temp", default="temp")
    ap.add_argument("--topk", type=int, default=8,
                    help="按 energy 从小到大显示多少对，-1 表示全部")
    ap.add_argument("--out", default=None)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    temp = args.temp
    P = as_numpy(load_pt(os.path.join(temp, "point_cloud.pt")))
    H = as_numpy(load_pt(os.path.join(temp, "ouput_dual_grasps.pt")))
    E = as_numpy(load_pt(os.path.join(temp, "output_energy.pt")))
    FC = as_numpy(load_pt(os.path.join(temp, "grasp_scores.pt")))
    COL = as_numpy(load_pt(os.path.join(temp, "collision_scores.pt")))

    if P is None or H is None:
        raise SystemExit("缺少 temp/point_cloud.pt 或 temp/ouput_dual_grasps.pt")

    H = H.reshape(-1, 2, 4, 4)
    E = np.asarray(E).reshape(-1) if E is not None else np.zeros(len(H))
    FC = np.asarray(FC).reshape(-1) if FC is not None else np.ones(len(H))
    COL = np.asarray(COL).reshape(-1) if COL is not None else np.zeros(len(H))

    order = np.argsort(E)
    if args.topk > 0:
        order = order[:args.topk]

    out = args.out or os.path.join(temp, "dual_grasps.png")
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # 点云
    ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=2, c="lightgray", alpha=0.45,
               label="object point cloud")

    # 每对左右抓取：画坐标轴，长度按点云尺度
    axis_len = 0.045
    colors = ["tab:blue", "tab:red"]
    for rank, i in enumerate(order):
        for j in range(2):
            T = H[i, j]
            o = T[:3, 3]
            R = T[:3, :3]
            c = colors[j]
            # x/y/z 轴
            ax.quiver(o[0], o[1], o[2], R[0, 0], R[1, 0], R[2, 0],
                      length=axis_len, color=c, arrow_length_ratio=0.25,
                      linewidth=1.2)
            ax.quiver(o[0], o[1], o[2], R[0, 1], R[1, 1], R[2, 1],
                      length=axis_len, color=c, arrow_length_ratio=0.25,
                      linewidth=1.2, alpha=0.65)
            ax.quiver(o[0], o[1], o[2], R[0, 2], R[1, 2], R[2, 2],
                      length=axis_len, color=c, arrow_length_ratio=0.25,
                      linewidth=1.2, alpha=0.35)
        # 连接一对中心
        o0, o1 = H[i, 0, :3, 3], H[i, 1, :3, 3]
        ax.plot([o0[0], o1[0]], [o0[1], o1[1]], [o0[2], o1[2]],
                color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.text(o0[0], o0[1], o0[2], " %d" % i, fontsize=7, color="black")

    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_zlabel("z / m")
    ax.set_title("DAGDiff dual-arm grasps (top %d by energy)" % len(order))
    ax.legend(loc="upper right")
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    print("saved:", out)
    print("displayed pairs:")
    for i in order:
        print("  pair %2d  energy=%8.3f  fc=%6.3f" %
              (i, E[i], FC[i]))
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
