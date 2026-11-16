"""把 HGGD 的单臂抓取候选配对成双臂抓取对，并用 QP 做力平衡筛选。

这个模块是**后处理**，不改 HGGD 网络、不需要重新训练:

    HGGD 单臂候选 (top-K)
        -> 几何配对 (对侧、接近轴相对、开合轴平行、间距、OBB 不碰撞)
        -> 4 接触点 + 法向
        -> 力闭合 QP (重力平衡 + 摩擦锥 + 左右力分配)
        -> 抓取矩阵 MSV / 条件数 / 质心支撑 / 可选 IK 可操作度
        -> 排序、去重、输出 JSON

它解决的是"给定单臂候选，能不能挑出物理上站得住的双臂对"，而不是
"网络能不能一次生成所有对"。后者需要 PairNet / BiGraspFormer 这类
学习式配对，见文档。

用法::

    cd HGGD
    python3 -m bimanual.pairing \
        --input hggd_pose.json --points object_points.npy \
        --mass 2.0 --mu 0.5 --gravity 0 0 -9.81 \
        --output pairs.json --topk 10

输入 JSON 支持两种::

    {"camera": "arm1_cam", "grasps": [{score,width,height,depth,translation,rotation}, ...]}
    [{...}, {...}]

``rotation`` 可以是 3x3 嵌套列表或 9 个数 (行优先)，与 HGGD 输出一致。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .force_closure import ForceClosureConfig, ForceClosureResult, pair_force_quality, solve_force_closure
from .geometry import (
    GraspGeometry,
    com_projection,
    estimate_normals,
    grasp_nominal_contacts,
    gripper_obb,
    load_points,
    obb_overlap,
    refine_contacts,
    refine_contacts_face,
    support_margin,
    T_from_xyz_rpy,
    inv_T,
)

EPS = 1e-9
_KIN_CACHE = None


# ---------------------------------------------------------------------------
# 输入
# ---------------------------------------------------------------------------
def _as_rotation(r) -> np.ndarray:
    a = np.asarray(r, dtype=float)
    if a.shape == (3, 3):
        return a
    if a.size == 9:
        return a.reshape(3, 3)
    raise ValueError("rotation 必须是 3x3 或 9 个数, 得到 shape=%s" % (a.shape,))


def parse_grasps(obj) -> List[GraspGeometry]:
    if isinstance(obj, dict):
        raw = obj.get("grasps") or obj.get("data") or []
    elif isinstance(obj, list):
        raw = obj
    else:
        raise ValueError("JSON 顶层必须是 dict 或 list")
    out = []
    for i, g in enumerate(raw):
        if not isinstance(g, dict):
            continue
        try:
            t = np.asarray(g["translation"], dtype=float).reshape(3)
            R = _as_rotation(g["rotation"])
        except Exception:
            continue
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        out.append(
            GraspGeometry(
                T=T,
                width=float(g.get("width", 0.07)),
                score=float(g.get("score", 0.0)),
                depth=float(g.get("depth", 0.02)),
                height=float(g.get("height", 0.02)),
                index=i,
            )
        )
    return out


def load_grasp_json(path: str):
    """读 HGGD json; 对 rostopic echo 的日志格式做一次尽力而为的清洗。"""
    text = open(path, "r", encoding="utf-8", errors="ignore").read()
    try:
        return json.loads(text)
    except Exception:
        pass
    # 典型日志:  data: \n\n"[{ \"score\": ... }]"
    m = re.search(r'"(\[\s*\{.*\}\s*\])"', text, re.S)
    if not m:
        raise ValueError("无法解析 %s, 请传合法 JSON ({\"grasps\":[...]})" % path)
    s = m.group(1)
    # rostopic echo 会把换行/引号转义, 还会插入续行反斜杠+空格
    s = s.replace("\\\n", "").replace("\\\r\n", "")
    s = s.replace('\\"', '"')
    s = re.sub(r"\\\s+", " ", s)
    s = s.replace("\\\\", "\\")
    return json.loads(s)


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
@dataclass
class PairingConfig:
    mass: float = 1.0
    mu: float = 0.5
    gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81)
    f_max: float = 70.0
    min_width: float = 0.005
    max_width: float = 0.075
    min_sep: float = 0.10
    max_sep: float = 1.20
    # 两只抓取接近轴与"完全相对"的最大偏差角; 50° 表示夹角 >= 130°
    max_approach_angle_deg: float = 50.0
    # 两只抓取开合轴与"平行/反平行"的最大偏差角
    max_axis_angle_deg: float = 45.0
    max_surface_dist: float = 0.03
    top_single: int = 120
    top_pairs: int = 20
    min_score: float = 0.0
    balance_weight: float = 1e-3
    # 评分权重
    w_quality: float = 0.20
    w_force: float = 0.35
    w_com: float = 0.15
    w_opp: float = 0.10
    w_axis: float = 0.05
    w_sep: float = 0.05
    w_kin: float = 0.20
    # 可选 IK
    use_kinematics: bool = False
    require_kinematics: bool = False
    require_force_closure: bool = True
    ik_seeds: int = 4
    # 去重
    diversity_dist: float = 0.03


@dataclass
class PairResult:
    i: int
    j: int
    g1: GraspGeometry
    g2: GraspGeometry
    contacts: np.ndarray
    normals: np.ndarray
    force: ForceClosureResult
    score: float
    metrics: Dict[str, float] = field(default_factory=dict)
    kinematics: Optional[dict] = None
    swapped: bool = False

    def to_dict(self, pre_dist: float = 0.08) -> dict:
        def gd(g: GraspGeometry):
            pre = np.eye(4)
            pre[:3, :3] = g.T[:3, :3]
            pre[:3, 3] = g.center - g.approach * float(pre_dist)
            return {
                "index": int(g.index),
                "score": float(g.score),
                "width": float(g.width),
                "height": float(g.height),
                "depth": float(g.depth),
                "translation": g.center.tolist(),
                "rotation": g.T[:3, :3].tolist(),
                "pre_grasp_translation": pre[:3, 3].tolist(),
                "pre_grasp_rotation": pre[:3, :3].tolist(),
            }

        swapped = bool(self.swapped or (self.kinematics and self.kinematics.get("swapped")))
        return {
            "pair": [int(self.i), int(self.j)],
            "score": float(self.score),
            "assignment": {"arm1": 1 if swapped else 0, "arm2": 0 if swapped else 1},
            "grasps": [gd(self.g1), gd(self.g2)],
            "contacts": self.contacts.tolist(),
            "normals": self.normals.tolist(),
            "force_frame": "object_com",
            "quality": {
                "force_closure": bool(self.force.force_closure),
                "residual": float(self.force.residual),
                "sigma_min": float(self.force.sigma_min),
                "sigma_max": float(self.force.sigma_max),
                "condition": float(self.force.condition),
                "wrench_volume": float(self.force.wrench_volume),
                "friction_margin": float(self.force.friction_margin),
                "load_balance": float(self.force.load_balance),
                "wrench_share": float(self.force.wrench_share),
            },
            "forces": {
                "contact_forces": self.force.forces.tolist(),
                "normal_forces": self.force.normal_forces.tolist(),
                "tangential_forces": self.force.tangential_forces.tolist(),
                "wrench_left": self.force.w_left.tolist(),
                "wrench_right": self.force.w_right.tolist(),
            },
            "metrics": {k: float(v) for k, v in self.metrics.items()},
            "kinematics": self.kinematics,
        }


# ---------------------------------------------------------------------------
# 配对
# ---------------------------------------------------------------------------
def _cos_deg(deg: float) -> float:
    return float(math.cos(math.radians(deg)))


def _pair_geometry_ok(
    g1: GraspGeometry,
    g2: GraspGeometry,
    com: Optional[np.ndarray],
    cfg: PairingConfig,
) -> Tuple[bool, Dict[str, float]]:
    c1, c2 = g1.center, g2.center
    d = float(np.linalg.norm(c1 - c2))
    if d < cfg.min_sep or d > cfg.max_sep:
        return False, {"sep": d}

    # NOTE: 不再用 opp/axis 做硬筛。
    # 双臂 V 字抓取的两个接近轴可以同向朝下，opp=-a1·a2 会错误地把它删掉；
    # 开合轴也不一定平行。这里只保留间距、质心两侧、OBB，朝向交给 QP/评分。
    # 旧逻辑保留在注释里，避免以后又误加回来。
    # a1, a2 = g1.approach, g2.approach
    # b1, b2 = g1.closing, g2.closing
    # opp = float(-np.dot(a1, a2))
    # if opp < _cos_deg(cfg.max_approach_angle_deg):
    #     return False, {"sep": d, "opp": opp}
    # axis = float(abs(np.dot(b1, b2)))
    # if axis < _cos_deg(cfg.max_axis_angle_deg):
    #     return False, {"sep": d, "opp": opp, "axis": axis}

    if com is not None:
        # 两个抓取点应在质心两侧, 否则是一侧"抱"而不是对夹
        if float(np.dot(c1 - com, c2 - com)) >= 0.0:
            return False, {"sep": d, "same_side": 1.0}

    # 夹爪 OBB 粗碰撞
    cen1, R1, h1 = gripper_obb(g1)
    cen2, R2, h2 = gripper_obb(g2)
    if obb_overlap(cen1, R1, h1, cen2, R2, h2, margin=0.01):
        return False, {"sep": d, "obb_collision": 1.0}

    return True, {"sep": d}


def _sep_score(d: float, com: Optional[np.ndarray], g1, g2, cfg: PairingConfig) -> float:
    # 目标间距: 物体尺度的一半左右; 没有点云时退化为 0.35 m
    pref = 0.35
    if com is not None:
        span = float(np.linalg.norm(g1.center - g2.center))
        pref = float(np.clip(0.9 * span, cfg.min_sep, cfg.max_sep))
    return float(np.exp(-((d - pref) / 0.18) ** 2))


def _build_contacts(
    g1: GraspGeometry,
    g2: GraspGeometry,
    points: Optional[np.ndarray],
    normals: Optional[np.ndarray],
    com: Optional[np.ndarray],
    cfg: PairingConfig,
    contact_mode: str = "point",
    finger_length: float = 0.07,
    finger_height: float = 0.02,
    finger_back: float = 0.0,
):
    if contact_mode == "face":
        p1, n1, d1 = refine_contacts_face(
            points, normals, g1, com=com, max_snap=cfg.max_surface_dist,
            finger_length=finger_length, finger_height=finger_height,
            finger_back=finger_back)
        p2, n2, d2 = refine_contacts_face(
            points, normals, g2, com=com, max_snap=cfg.max_surface_dist,
            finger_length=finger_length, finger_height=finger_height,
            finger_back=finger_back)
    else:
        p1, n1, d1 = refine_contacts(points, normals, g1, com=com, max_snap=cfg.max_surface_dist)
        p2, n2, d2 = refine_contacts(points, normals, g2, com=com, max_snap=cfg.max_surface_dist)
    contacts = np.vstack([p1, p2])
    norms = np.vstack([n1, n2])
    dists = np.concatenate([d1, d2])
    return contacts, norms, dists


def _score_pair(
    g1: GraspGeometry,
    g2: GraspGeometry,
    force: ForceClosureResult,
    geom: Dict[str, float],
    com: Optional[np.ndarray],
    cfg: PairingConfig,
) -> Tuple[float, Dict[str, float]]:
    # QP 打分入口：输入 QP 结果 force + 几何指标 geom。
    # 这里不再使用 opp/axis；V 字抓取不会被这两个先验压低。
    quality = 0.5 * (float(g1.score) + float(g2.score))
    fc = pair_force_quality(force)
    # opp/axis 不再参与评分（V 字会被这两个先验错误压低）。
    if com is not None:
        com_score = float(np.clip(2.0 * support_margin(com, g1.center, g2.center), 0.0, 1.0))
    else:
        com_score = 0.5  # 没有质心信息时给中性分
    sep_score = _sep_score(float(geom.get("sep", 0.0)), com, g1, g2, cfg)

    total = (
        cfg.w_quality * quality
        + cfg.w_force * fc
        + cfg.w_com * com_score
        + cfg.w_sep * sep_score
    )
    metrics = {
        "quality": quality,
        "force_score": fc,
        "com_score": com_score,
        "separation": geom.get("sep", 0.0),
        "sep_score": sep_score,
    }
    return float(total), metrics


def _kinematics_score(
    T1_world: np.ndarray,
    T2_world: np.ndarray,
    T_base1: np.ndarray,
    T_base2: np.ndarray,
    cfg: PairingConfig,
):
    """可选: 两条 Piper 臂各做 IK, 返回 (score, detail, feasible)。"""
    try:
        from .kinematics import ArmKinematics, score_pair, tool_fixup
    except Exception as exc:
        return 0.0, {"error": str(exc)}, False
    try:
        global _KIN_CACHE
        if _KIN_CACHE is None:
            _KIN_CACHE = ArmKinematics()
        k1 = k2 = _KIN_CACHE
        fix = tool_fixup()
        T1 = inv_T(T_base1) @ T1_world @ fix
        T2 = inv_T(T_base2) @ T2_world @ fix
        # 多初值: 零位 + 若干随机
        rng = np.random.RandomState(0)
        seeds1 = [np.zeros(6)] + [rng.uniform(k1.q_lo + 0.05, k1.q_hi - 0.05)
                                  for _ in range(max(1, cfg.ik_seeds))]
        seeds2 = [np.zeros(6)] + [rng.uniform(k2.q_lo + 0.05, k2.q_hi - 0.05)
                                  for _ in range(max(1, cfg.ik_seeds))]
        pair = score_pair(k1, k2, T1, T2, seeds1=seeds1, seeds2=seeds2)
        detail = {
            "feasible": bool(pair.feasible),
            "swapped": bool(pair.swapped),
            "score": float(pair.score),
            "arm1": {
                "ok": bool(pair.arm1.ok),
                "pos_err": float(pair.arm1.pos_err),
                "ori_err": float(pair.arm1.ori_err),
                "manipulability": float(pair.arm1.manipulability),
                "condition": float(pair.arm1.condition),
                "joint_margin": float(pair.arm1.joint_margin),
                "self_collision": bool(pair.arm1.self_collision),
                "score": float(pair.arm1.score),
            },
            "arm2": {
                "ok": bool(pair.arm2.ok),
                "pos_err": float(pair.arm2.pos_err),
                "ori_err": float(pair.arm2.ori_err),
                "manipulability": float(pair.arm2.manipulability),
                "condition": float(pair.arm2.condition),
                "joint_margin": float(pair.arm2.joint_margin),
                "self_collision": bool(pair.arm2.self_collision),
                "score": float(pair.arm2.score),
            },
        }
        return float(pair.score), detail, bool(pair.feasible)
    except Exception as exc:
        return 0.0, {"error": str(exc)}, False


def generate_pairs(
    grasps: Sequence[GraspGeometry],
    points: Optional[np.ndarray] = None,
    normals: Optional[np.ndarray] = None,
    com: Optional[np.ndarray] = None,
    cfg: Optional[PairingConfig] = None,
    T_base1: Optional[np.ndarray] = None,
    T_base2: Optional[np.ndarray] = None,
) -> List[PairResult]:
    cfg = cfg or PairingConfig()
    if points is not None and normals is None:
        normals = estimate_normals(points)
    if com is None and points is not None and len(points):
        com = points.mean(axis=0)
    if com is None and len(grasps):
        # 没有点云时退化为抓取中心均值; 只适合快速冒烟, 真实力平衡必须给物体质心
        com = np.mean([g.center for g in grasps], axis=0)
        print("[bimanual] WARNING: 没有物体点云/质心, 用抓取中心均值 %s 代替; "
              "力闭合结果仅供冒烟" % np.round(com, 3).tolist())

    # 单臂候选按分数截断, 控制 O(K^2)
    order = sorted(range(len(grasps)), key=lambda k: grasps[k].score, reverse=True)
    cand = [grasps[k] for k in order
            if cfg.min_width <= float(grasps[k].width) <= cfg.max_width][: max(2, cfg.top_single)]

    fcfg = ForceClosureConfig(mu=cfg.mu, f_max=cfg.f_max, w_bal=cfg.balance_weight)
    out: List[PairResult] = []
    for a in range(len(cand)):
        for b in range(a + 1, len(cand)):
            g1, g2 = cand[a], cand[b]
            ok, geom = _pair_geometry_ok(g1, g2, com, cfg)
            if not ok:
                continue
            contacts, norms, dists = _build_contacts(g1, g2, points, normals, com, cfg)
            if points is not None and float(np.max(dists)) > cfg.max_surface_dist:
                continue
            # 抓取矩阵的力矩必须以物体质心为原点; 把接触点平移到质心系
            contacts_com = contacts - com
            force = solve_force_closure(contacts_com, norms, cfg.mass, cfg.gravity, fcfg)
            if not force.ok:
                continue
            if cfg.require_force_closure and not force.force_closure:
                continue
            score, metrics = _score_pair(g1, g2, force, geom, com, cfg)
            metrics["surface_dist_max"] = float(np.max(dists))
            metrics["kin_score"] = 0.0
            out.append(
                PairResult(
                    i=int(g1.index),
                    j=int(g2.index),
                    g1=g1,
                    g2=g2,
                    contacts=contacts,
                    normals=norms,
                    force=force,
                    score=float(score),
                    metrics=metrics,
                    kinematics=None,
                    swapped=False,
                )
            )

    out.sort(key=lambda p: p.score, reverse=True)

    # IK 很贵: 只对力闭合后的前若干个对做, 避免 O(K^2) 次 IK
    if cfg.use_kinematics and T_base1 is not None and T_base2 is not None:
        n_kin = min(len(out), max(5 * int(cfg.top_pairs), 10))
        for p in out[:n_kin]:
            kscore, kin_detail, feasible = _kinematics_score(
                p.g1.T, p.g2.T, T_base1, T_base2, cfg
            )
            p.metrics["kin_score"] = float(kscore)
            p.score += cfg.w_kin * float(kscore)
            p.kinematics = kin_detail
            if kin_detail:
                p.swapped = bool(kin_detail.get("swapped", False))
            if cfg.require_kinematics and not feasible:
                p.metrics["_kin_reject"] = 1.0
        if cfg.require_kinematics:
            out = [p for p in out if not p.metrics.get("_kin_reject")]
        out.sort(key=lambda p: p.score, reverse=True)
    elif T_base1 is not None and T_base2 is not None:
        # 没有 IK 时, 用"抓取中心到各自基座的距离"做粗略左右分配
        Tb1i = inv_T(T_base1)
        Tb2i = inv_T(T_base2)
        for p in out:
            d11 = float(np.linalg.norm(Tb1i[:3, :3] @ p.g1.center + Tb1i[:3, 3]))
            d22 = float(np.linalg.norm(Tb2i[:3, :3] @ p.g2.center + Tb2i[:3, 3]))
            d12 = float(np.linalg.norm(Tb1i[:3, :3] @ p.g2.center + Tb1i[:3, 3]))
            d21 = float(np.linalg.norm(Tb2i[:3, :3] @ p.g1.center + Tb2i[:3, 3]))
            p.swapped = (d12 + d21) < (d11 + d22)

    out.sort(key=lambda p: p.score, reverse=True)
    return _select_diverse(out, cfg)


def _select_diverse(pairs: List[PairResult], cfg: PairingConfig) -> List[PairResult]:
    """简单去重: 抓取中心距离太近的对只保留分最高的。"""
    kept: List[PairResult] = []
    for p in pairs:
        c = 0.5 * (p.g1.center + p.g2.center)
        if any(np.linalg.norm(c - 0.5 * (q.g1.center + q.g2.center)) < cfg.diversity_dist
               for q in kept):
            continue
        kept.append(p)
        if len(kept) >= cfg.top_pairs:
            break
    return kept


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_vec(s: Optional[str], n: int) -> Optional[np.ndarray]:
    if s is None:
        return None
    a = np.asarray([float(x) for x in s.replace(",", " ").split()], dtype=float)
    if a.size != n:
        raise ValueError("需要 %d 个数, 得到 %d" % (n, a.size))
    return a


def _T_cli(xyzrpy: Optional[str]) -> Optional[np.ndarray]:
    if xyzrpy is None:
        return None
    a = _parse_vec(xyzrpy, 6)
    return T_from_xyz_rpy(a[:3], a[3:])


def main(argv=None):
    ap = argparse.ArgumentParser(description="HGGD 单臂候选 -> 双臂配对 + 力闭合筛选")
    ap.add_argument("--input", required=True, help="HGGD 抓取 JSON")
    ap.add_argument("--output", default="bimanual_pairs.json")
    ap.add_argument("--points", default=None, help="物体点云 npy/txt/ply/pcd")
    ap.add_argument("--com", default=None, help="物体质心 x y z; 默认点云均值")
    ap.add_argument("--mass", type=float, default=1.0, help="物体质量 kg")
    ap.add_argument("--mu", type=float, default=0.5, help="摩擦系数")
    ap.add_argument("--gravity", default="0 0 -9.81", help="重力加速度向量 (与点云同系)")
    ap.add_argument("--f-max", type=float, default=70.0, help="单指最大法向力 N")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--top-single", type=int, default=120)
    ap.add_argument("--min-width", type=float, default=0.005)
    ap.add_argument("--max-width", type=float, default=0.075)
    ap.add_argument("--min-sep", type=float, default=0.10)
    ap.add_argument("--diversity-dist", type=float, default=0.03,
                    help="配对去重: 两个对的抓取中点距离小于该值只留高分")
    ap.add_argument("--max-sep", type=float, default=1.20)
    ap.add_argument("--use-kinematics", action="store_true", help="启用 Piper IK/可操作度评分 (较慢, 只对前 5*topk 个对做)")
    ap.add_argument("--require-kinematics", action="store_true", help="IK 不可达的对直接丢弃")
    ap.add_argument("--arm1-base", default=None, help="arm1 基座 x y z r p y (默认单位阵)")
    ap.add_argument("--arm2-base", default=None, help="arm2 基座 x y z r p y (默认 0 -0.4 0 0 0 1.5708)")
    ap.add_argument("--camera-to-world", default=None, help="相机->世界 16 个数 (行优先), 默认单位阵")
    ap.add_argument("--allow-non-fc", action="store_true",
                    help="保留不满足力闭合的配对(默认丢弃)")
    ap.add_argument("--pretty", action="store_true")
    args = ap.parse_args(argv)

    raw = load_grasp_json(args.input)
    grasps = parse_grasps(raw)
    if not grasps:
        raise SystemExit("输入里没有可用抓取")

    points = load_points(args.points) if args.points else None
    com = _parse_vec(args.com, 3)
    gravity = _parse_vec(args.gravity, 3)
    T_base1 = _T_cli(args.arm1_base) or np.eye(4)
    T_base2 = _T_cli(args.arm2_base) or T_from_xyz_rpy([0, -0.4, 0], [0, 0, math.pi / 2])
    T_cw = None
    if args.camera_to_world:
        a = _parse_vec(args.camera_to_world, 16)
        T_cw = a.reshape(4, 4)

    if T_cw is not None:
        # 把抓取从相机系变换到世界系; 点云也假设在相机系
        for g in grasps:
            g.T = T_cw @ g.T
        if points is not None:
            points = (points @ T_cw[:3, :3].T) + T_cw[:3, 3]
        if com is not None:
            com = T_cw[:3, :3] @ com + T_cw[:3, 3]
        # 重力也变到世界系
        gravity = T_cw[:3, :3] @ gravity

    cfg = PairingConfig(
        mass=args.mass,
        mu=args.mu,
        gravity=tuple(float(x) for x in gravity),
        f_max=args.f_max,
        min_width=args.min_width,
        max_width=args.max_width,
        min_sep=args.min_sep,
        max_sep=args.max_sep,
        top_single=args.top_single,
        top_pairs=args.topk,
        diversity_dist=args.diversity_dist,
        use_kinematics=bool(args.use_kinematics or args.require_kinematics),
        require_kinematics=bool(args.require_kinematics),
        require_force_closure=not bool(args.allow_non_fc),
    )
    pairs = generate_pairs(
        grasps,
        points=points,
        com=com,
        cfg=cfg,
        T_base1=T_base1,
        T_base2=T_base2,
    )

    out = {
        "config": {
            "mass": cfg.mass,
            "mu": cfg.mu,
            "gravity": list(cfg.gravity),
            "num_grasps": len(grasps),
            "num_pairs": len(pairs),
            "frame": "world" if T_cw is not None else "input",
        },
        "object": {
            "com": None if com is None else com.tolist(),
            "num_points": None if points is None else int(len(points)),
        },
        "pairs": [p.to_dict() for p in pairs],
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2 if args.pretty else None, ensure_ascii=False)

    print("grasps=%d pairs=%d -> %s" % (len(grasps), len(pairs), args.output))
    for r, p in enumerate(pairs[: min(10, len(pairs))]):
        print(
            "#%d score=%.3f  g(%d,%d)  FC=%s  resid=%.2e  sigma_min=%.4f  "
            "bal=%.3f  fn=[%.1f, %.1f, %.1f, %.1f]"
            % (
                r + 1,
                p.score,
                p.i,
                p.j,
                p.force.force_closure,
                p.force.residual,
                p.force.sigma_min,
                p.force.load_balance,
                *p.force.normal_forces,
            )
        )
    return out


if __name__ == "__main__":
    main()
