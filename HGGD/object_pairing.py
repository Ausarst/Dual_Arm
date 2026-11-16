"""把 HGGD 每个物体的左右两组候选配成双臂对，并做力闭合 QP。

输入是 `object_pipeline.HGGDObjectPipeline.infer()` 输出的候选字典
（translation/rotation/width/score + side），以及该物体的点云。
输出是 `bimanual.pairing.PairResult` 列表。

坐标：候选和点云都在同一个相机光学系（HGGD 的输出系）。
重力默认 [0, 9.81, 0]（RealSense 光学系 y 向下）；如果你已经变到臂基系，
改成 [0,0,-9.81]。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from bimanual.force_closure import ForceClosureConfig, solve_force_closure
from bimanual.geometry import GraspGeometry
from bimanual.pairing import (PairResult, PairingConfig, _build_contacts,
                              _pair_geometry_ok, _score_pair)


def _to_geometry(c: dict, index: int) -> GraspGeometry:
    T = np.eye(4)
    T[:3, :3] = np.asarray(c["rotation"], dtype=float)
    T[:3, 3] = np.asarray(c["translation"], dtype=float)
    return GraspGeometry(T=T, width=float(c["width"]),
                         score=float(c.get("score", 0.0)),
                         depth=float(c.get("depth", 0.02)),
                         height=float(c.get("height", 0.02)),
                         index=index)


def _grasp_dict(g: GraspGeometry) -> dict:
    return {
        "index": int(g.index),
        "translation": g.center.tolist(),
        "rotation": g.T[:3, :3].tolist(),
        "width": float(g.width),
        "height": float(g.height),
        "depth": float(g.depth),
        "score": float(g.score),
    }


def pair_object_candidates(left: Sequence[dict],
                           right: Sequence[dict],
                           object_points: np.ndarray,
                           mass: float = 1.0,
                           mu: float = 0.5,
                           gravity: Sequence[float] = (0.0, 9.81, 0.0),
                           f_max: float = 70.0,
                           com: Optional[np.ndarray] = None,
                           max_pairs: int = 5,
                           max_surface_dist: float = 0.03,
                           contact_mode: str = "point",
                           finger_length: float = 0.07,
                           finger_height: float = 0.02,
                           finger_back: float = 0.0,
                           max_approach_angle_deg: float = 180.0,
                           max_axis_angle_deg: float = 180.0,
                           return_stats: bool = False,
                           return_debug: bool = False):
    """左右两组候选两两组合 -> OBB/间距预筛 -> 力闭合 QP -> 评分。

    不硬筛接近轴/开合轴（单视角下不可靠），只保留 OBB + 间距 + QP。
    """
    points = np.asarray(object_points, dtype=float).reshape(-1, 3)
    if com is None:
        com = points.mean(axis=0)

    # 物体尺度 -> 间距范围
    if len(points):
        extent = points.max(axis=0) - points.min(axis=0)
        diag = float(np.linalg.norm(extent))
    else:
        diag = 0.3
    widths = [float(c.get("width", 0.06)) for c in list(left) + list(right)]
    min_sep = max(0.06, 0.5 * max(widths or [0.06]) + 0.02)
    max_sep = max(min_sep + 0.01, 1.2 * diag)

    cfg = PairingConfig(
        mass=mass, mu=mu, gravity=tuple(gravity), f_max=f_max,
        min_sep=min_sep, max_sep=max_sep,
        max_surface_dist=float(max_surface_dist),
        max_approach_angle_deg=float(max_approach_angle_deg),
        max_axis_angle_deg=float(max_axis_angle_deg),
        require_force_closure=True, use_kinematics=False,
        top_pairs=max_pairs, diversity_dist=0.01,
    )
    fcfg = ForceClosureConfig(mu=mu, f_max=f_max, w_bal=1e-3)

    left_g = [_to_geometry(c, i) for i, c in enumerate(left)]
    right_g = [_to_geometry(c, 1000 + i) for i, c in enumerate(right)]

    out: List[PairResult] = []
    stats = {"left": len(left_g), "right": len(right_g), "geometry_ok": 0,
             "contacts_ok": 0, "force_closure_ok": 0, "pairs": 0,
             "contact_mode": contact_mode, "finger_length": finger_length,
             "finger_height": finger_height}
    surface_dists = []
    debug_pairs = []
    # ================= 双臂配对流程 =================
    # 1) 几何预筛：间距 + 质心两侧 + OBB（opp/axis 已移除）
    # 2) 接触点：face 模式下用 7cm x 2cm 指面找最近物体点
    # 3) QP：solve_force_closure 判断力闭合
    # 4) 打分：_score_pair，排序后取 top max_pairs
    for g1 in left_g:
        for g2 in right_g:
            ok, geom = _pair_geometry_ok(g1, g2, com, cfg)
            if not ok:
                if return_debug:
                    debug_pairs.append({
                        "status": "geometry_fail",
                        "reason": {k: v for k, v in geom.items() if k != "sep"},
                        "g1": _grasp_dict(g1), "g2": _grasp_dict(g2),
                    })
                continue
            stats["geometry_ok"] += 1
            contacts, norms, dists = _build_contacts(
                g1, g2, points, None, com, cfg,
                contact_mode=contact_mode, finger_length=finger_length,
                finger_height=finger_height, finger_back=finger_back)
            md = float(np.max(dists))
            surface_dists.append(md)
            if md > cfg.max_surface_dist:
                if return_debug:
                    debug_pairs.append({
                        "status": "contact_fail", "surface_dist": md,
                        "g1": _grasp_dict(g1), "g2": _grasp_dict(g2),
                    })
                continue
            stats["contacts_ok"] += 1
            # 真正的 QP 在 bimanual/force_closure.py：
            # 变量 12 个接触力 + 6 个 slack；约束摩擦锥/法向力/力平衡。
            force = solve_force_closure(contacts - com, norms, mass, gravity, fcfg)
            if not force.ok or not force.force_closure:
                if return_debug:
                    debug_pairs.append({
                        "status": "qp_fail",
                        "surface_dist": md,
                        "force_closure": bool(force.force_closure),
                        "residual": float(force.residual),
                        "message": str(force.message),
                        "g1": _grasp_dict(g1), "g2": _grasp_dict(g2),
                    })
                continue
            stats["force_closure_ok"] += 1
            if return_debug:
                debug_pairs.append({
                    "status": "force_closure",
                    "surface_dist": md,
                    "score": float(force.force_closure),
                    "g1": _grasp_dict(g1), "g2": _grasp_dict(g2),
                })
            # QP 打分：bimanual/pairing.py:_score_pair；
            # 当前权重 quality/force/com/sep，不再含 opp/axis。
            score, metrics = _score_pair(g1, g2, force, geom, com, cfg)
            metrics["surface_dist_max"] = float(np.max(dists))
            out.append(PairResult(
                i=int(g1.index), j=int(g2.index), g1=g1, g2=g2,
                contacts=contacts, normals=norms, force=force,
                score=float(score), metrics=metrics, kinematics=None,
                swapped=False,
            ))
    out.sort(key=lambda p: p.score, reverse=True)
    out = out[:max_pairs]
    stats["pairs"] = len(out)
    if surface_dists:
        stats["surface_dist_min"] = float(np.min(surface_dists))
        stats["surface_dist_max"] = float(np.max(surface_dists))
        stats["surface_dist_mean"] = float(np.mean(surface_dists))
    if return_debug:
        return out, stats, debug_pairs
    if return_stats:
        return out, stats
    return out
