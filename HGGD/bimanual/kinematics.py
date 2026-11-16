"""Piper 单臂 IK / 可操作度评分（可选模块）。

只依赖 pinocchio + scipy；不依赖 ROS。抓取配对阶段用它回答两个问题:

1. 这个抓取位姿对某条臂是否可达 (位置/姿态误差、关节限位、自碰撞)?
2. 到达后是否接近奇异 (雅可比可操作度、条件数、关节限位余量)?

注意
----
- 这里只做**单臂**自碰撞检查。双臂之间的碰撞需要把两条臂放进同一个
  pinocchio 模型，或者用 MoveIt/Tesseract 的 scene 做。配对阶段先用
  夹爪 OBB + 基座布局做粗筛，最终执行前仍要在 MoveIt 里做双臂碰撞检查。
- HGGD 的抓取系是 (approach, closing, height) 三轴；Piper 的 link6 工具系
  与其差一个常量旋转。仓库里的约定是 ``T_tool = T_grasp @ Ry(90deg)``
  （见 hggd_endpose_dual_arm.py 的 TOOL_FIXUP）。本模块不擅自加，
  由调用方传入已经对齐到工具系的 ``T_target``。
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np

EPS = 1e-9

_SCRIPTS = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "two_arm", "src", "piper", "scripts")
)


def _as_T(T) -> np.ndarray:
    if hasattr(T, "homogeneous"):
        return np.asarray(T.homogeneous, dtype=float)
    return np.asarray(T, dtype=float).reshape(4, 4)


def tool_fixup() -> np.ndarray:
    """HGGD 抓取系 -> Piper link6 工具系的常量旋转 Ry(90deg)。"""
    T = np.eye(4)
    T[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    return T


@dataclass
class IKResult:
    ok: bool
    q: Optional[np.ndarray] = None
    pos_err: float = float("inf")
    ori_err: float = float("inf")
    manipulability: float = 0.0
    condition: float = float("inf")
    joint_margin: float = 0.0
    self_collision: bool = False
    score: float = 0.0
    message: str = ""


class ArmKinematics:
    """对一条 Piper 臂做数值 IK + 局部可操作度评估。"""

    def __init__(self, urdf: Optional[str] = None):
        if _SCRIPTS not in sys.path:
            sys.path.insert(0, _SCRIPTS)
        try:
            from piper_kin import PiperKin  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("无法导入 piper_kin (需要 pinocchio): %s" % exc)
        self.pk = PiperKin(urdf) if urdf else PiperKin()
        self.q_lo = np.asarray(self.pk.q_lo, dtype=float)
        self.q_hi = np.asarray(self.pk.q_hi, dtype=float)

    # ------------------------------------------------------------------
    def _residual(self, q, T_target):
        import pinocchio as pin

        T = self.pk.fk(q)
        e_pos = T.translation - T_target[:3, 3]
        e_rot = pin.log3(T_target[:3, :3] @ T.rotation.T)
        return np.concatenate([e_pos, e_rot])

    def solve(
        self,
        T_target: np.ndarray,
        seeds: Optional[Sequence[np.ndarray]] = None,
        max_nfev: int = 120,
        pos_tol: float = 0.01,
        ori_tol: float = 0.10,
    ) -> IKResult:
        from scipy.optimize import least_squares

        T_target = _as_T(T_target)
        if seeds is None:
            rng = np.random.RandomState(0)
            seeds = [np.zeros(6)]
            for _ in range(4):
                seeds.append(rng.uniform(self.q_lo + 0.05, self.q_hi - 0.05))
        best = None
        for q0 in seeds:
            try:
                sol = least_squares(
                    self._residual,
                    np.clip(np.asarray(q0, dtype=float), self.q_lo + 1e-4, self.q_hi - 1e-4),
                    args=(T_target,),
                    bounds=(self.q_lo, self.q_hi),
                    max_nfev=max_nfev,
                    xtol=1e-9,
                    ftol=1e-9,
                    gtol=1e-9,
                )
            except Exception:
                continue
            q = np.asarray(sol.x, dtype=float)
            r = self._residual(q, T_target)
            pos_err = float(np.linalg.norm(r[:3]))
            ori_err = float(np.linalg.norm(r[3:]))
            cost = pos_err + 0.1 * ori_err
            if best is None or cost < best[0]:
                best = (cost, q, pos_err, ori_err)

        if best is None:
            return IKResult(ok=False, message="least_squares 全部失败")

        _, q, pos_err, ori_err = best
        J = np.asarray(self.pk.jac_local(q), dtype=float)
        manip = float(np.sqrt(max(abs(np.linalg.det(J @ J.T)), 0.0)))
        try:
            cond = float(np.linalg.cond(J))
        except Exception:
            cond = float("inf")
        span = np.maximum(self.q_hi - self.q_lo, EPS)
        margin = float(np.min(np.minimum((q - self.q_lo) / span, (self.q_hi - q) / span)))
        collision = bool(self.pk.self_collision(q))
        ok = (pos_err <= pos_tol) and (ori_err <= ori_tol) and (not collision)

        # 经验归一化: Piper 臂长 ~0.3 m, 典型可操作度 1e-5 ~ 1e-2
        manip_score = float(np.clip((np.log10(max(manip, 1e-12)) - (-5.0)) / 3.0, 0.0, 1.0))
        margin_score = float(np.clip(margin / 0.25, 0.0, 1.0))
        cond_score = float(np.clip(1.0 - (cond - 1.0) / 60.0, 0.0, 1.0))
        score = 0.40 * manip_score + 0.40 * margin_score + 0.20 * cond_score
        if collision:
            score = 0.0
        if not ok:
            score *= 0.3
        return IKResult(
            ok=ok,
            q=q,
            pos_err=pos_err,
            ori_err=ori_err,
            manipulability=manip,
            condition=cond,
            joint_margin=margin,
            self_collision=collision,
            score=score,
        )

    # ------------------------------------------------------------------
    def solve_pair(
        self,
        T_a: np.ndarray,
        T_b: np.ndarray,
        seeds_a: Optional[Sequence[np.ndarray]] = None,
        seeds_b: Optional[Sequence[np.ndarray]] = None,
    ) -> Tuple[IKResult, IKResult, bool]:
        """尝试 (a->臂A, b->臂B) 与交换, 返回分高的一种及是否交换。"""
        ra1 = self.solve(T_a, seeds=seeds_a)
        rb1 = self.solve(T_b, seeds=seeds_b)
        ra2 = self.solve(T_b, seeds=seeds_a)
        rb2 = self.solve(T_a, seeds=seeds_b)
        s1 = ra1.score + rb1.score if (ra1.ok and rb1.ok) else -1.0
        s2 = ra2.score + rb2.score if (ra2.ok and rb2.ok) else -1.0
        if s2 > s1:
            return ra2, rb2, True
        return ra1, rb1, False


@dataclass
class PairKinematics:
    arm1: IKResult = field(default_factory=lambda: IKResult(ok=False))
    arm2: IKResult = field(default_factory=lambda: IKResult(ok=False))
    swapped: bool = False
    score: float = 0.0
    feasible: bool = False


def score_pair(
    kin1: ArmKinematics,
    kin2: ArmKinematics,
    T_arm1: np.ndarray,
    T_arm2: np.ndarray,
    seeds1: Optional[Sequence[np.ndarray]] = None,
    seeds2: Optional[Sequence[np.ndarray]] = None,
) -> PairKinematics:
    """两臂各做 IK, 取较优的左右分配。"""
    # 方案 A: 抓取1->arm1, 抓取2->arm2
    a1 = kin1.solve(T_arm1, seeds=seeds1)
    b1 = kin2.solve(T_arm2, seeds=seeds2)
    # 方案 B: 交换
    a2 = kin1.solve(T_arm2, seeds=seeds1)
    b2 = kin2.solve(T_arm1, seeds=seeds2)
    s1 = (a1.score + b1.score) if (a1.ok and b1.ok) else -1.0
    s2 = (a2.score + b2.score) if (a2.ok and b2.ok) else -1.0
    if s2 > s1:
        return PairKinematics(arm1=a2, arm2=b2, swapped=True, score=max(s2, 0.0) / 2.0,
                              feasible=bool(a2.ok and b2.ok))
    return PairKinematics(arm1=a1, arm2=b1, swapped=False, score=max(s1, 0.0) / 2.0,
                          feasible=bool(a1.ok and b1.ok))
