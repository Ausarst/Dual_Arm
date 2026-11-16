"""合成盒子场景: 演示 HGGD 单臂候选 -> 双臂配对 -> 力闭合筛选。

运行::

    cd HGGD
    python3 -m bimanual.demo_pairing

输出 ``bimanual/demo_pairs.json``。这个 demo 不依赖相机/ROS, 用来验证
配对与 QP 链路; 真实数据把 ``--input/--points`` 换成 HGGD JSON 与物体点云
即可 (见 pairing.py 的 CLI)。
"""

from __future__ import annotations

import json
import os

import numpy as np

from .geometry import GraspGeometry
from .pairing import PairingConfig, generate_pairs


def make_box_points(size=(0.16, 0.06, 0.06), per_face=120, seed=0):
    rng = np.random.RandomState(seed)
    sx, sy, sz = size
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    pts, nrm = [], []
    for x in (-hx, hx):
        for _ in range(per_face):
            pts.append([x, rng.uniform(-hy, hy), rng.uniform(-hz, hz)])
            nrm.append([np.sign(x), 0, 0])
    for y in (-hy, hy):
        for _ in range(per_face):
            pts.append([rng.uniform(-hx, hx), y, rng.uniform(-hz, hz)])
            nrm.append([0, np.sign(y), 0])
    for z in (-hz, hz):
        for _ in range(per_face):
            pts.append([rng.uniform(-hx, hx), rng.uniform(-hy, hy), z])
            nrm.append([0, 0, np.sign(z)])
    return np.asarray(pts), np.asarray(nrm)


def make_grasps(size=(0.16, 0.06, 0.06)):
    """在盒子左右两个面各放 5 个平行夹爪候选。

    左臂: approach +x, closing +y, height +z -> R=I
    右臂: approach -x, closing +y, height -z -> R=diag(-1,1,-1)
    """
    sx, sy, sz = size
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    Rl = np.eye(3)
    Rr = np.diag([-1.0, 1.0, -1.0])
    offsets = [(0, 0), (0.01, 0), (-0.01, 0), (0, 0.01), (0, -0.01)]
    grasps = []
    for i, (dy, dz) in enumerate(offsets):
        T = np.eye(4)
        T[:3, :3] = Rl
        T[:3, 3] = [-hx, dy, dz]
        grasps.append(GraspGeometry(T=T, width=sy, score=0.90 - 0.01 * i, index=i))
    for i, (dy, dz) in enumerate(offsets):
        T = np.eye(4)
        T[:3, :3] = Rr
        T[:3, 3] = [hx, dy, dz]
        grasps.append(GraspGeometry(T=T, width=sy, score=0.88 - 0.01 * i, index=5 + i))
    return grasps


def main():
    points, normals = make_box_points()
    com = np.zeros(3)
    grasps = make_grasps()
    cfg = PairingConfig(
        mass=1.0,
        mu=0.5,
        gravity=(0, 0, -9.81),
        min_sep=0.08,
        max_sep=0.25,
        top_single=50,
        top_pairs=5,
        diversity_dist=0.01,
    )
    pairs = generate_pairs(grasps, points=points, normals=normals, com=com, cfg=cfg)
    out = {
        "scene": "synthetic_box_0.16x0.06x0.06",
        "mass": cfg.mass,
        "mu": cfg.mu,
        "num_grasps": len(grasps),
        "num_pairs": len(pairs),
        "pairs": [p.to_dict() for p in pairs],
    }
    path = os.path.join(os.path.dirname(__file__), "demo_pairs.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("grasps=%d pairs=%d -> %s" % (len(grasps), len(pairs), path))
    for rank, p in enumerate(pairs):
        print(
            "#%d score=%.3f  g(%d,%d)  FC=%s  resid=%.3e  sigma_min=%.4f  "
            "friction=%.3f  load_balance=%.3f"
            % (
                rank + 1,
                p.score,
                p.i,
                p.j,
                p.force.force_closure,
                p.force.residual,
                p.force.sigma_min,
                p.force.friction_margin,
                p.force.load_balance,
            )
        )
    return out


if __name__ == "__main__":
    main()
