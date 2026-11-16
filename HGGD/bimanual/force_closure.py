"""双抓取力闭合 / 力平衡 QP。

物理模型
--------
物体受到 4 个点接触力 (每个夹爪 2 指)::

    G f + w_ext = 0

其中 ``G`` 是 6x12 抓取矩阵, ``f`` 是 12 维接触力, ``w_ext`` 是外力旋量
(重力 + 惯性力, 在物体质心系)。每个接触点用 PCWF (point contact with
friction) 模型::

    f_i = f_n,i * n_i + f_t,i
    f_n,i >= 0
    ||f_t,i|| <= mu * f_n,i

为了写成线性约束, 这里用内接多边形锥: 在切平面两个正交方向 t1,t2 上::

    |t1 . f_i| <= mu/sqrt(2) * f_n,i
    |t2 . f_i| <= mu/sqrt(2) * f_n,i

这是真实摩擦锥的内接正方形, 偏保守; 对抓取筛选足够, 且保证 QP 是凸的。

目标函数
--------
::

    min  w_res ||G f + w_ext||^2
       + w_reg ||f||^2
       + w_bal ||w_L[:3] - w_R[:3]||^2   (只约束力的分担, 不惩罚几何力臂)

``w_res`` 把力平衡残差压到 0; ``w_reg`` 避免不必要的巨大内力;
``w_bal`` 让左右臂分担的外部**力**尽量均衡 (权重应很小: 质心偏移时
"均分"反而不是力矩最优)。这里刻意只取旋量的前三维:
两个抓取点天然有相反的力臂, 若直接惩罚整个 6 维旋量差, 会把几何力臂
误当成"不平衡"。左右臂各自的*内力* (squeezing) 符号相反, 不进入物体
合力, 因此也不能靠臂力矩观测, 需要夹爪电流/effort 单独估计。

输出指标
--------
- ``residual``: 力平衡残差 (N / N·m), 越小越好
- ``sigma_min``: 抓取矩阵最小奇异值, 对应 DA2 的 MSV, 衡量抗扰/非奇异
- ``force_closure``: 残差、法向力、摩擦裕度都通过
- ``load_balance``: 0=完全均分, 1=完全由一侧承担
- ``friction_margin``: 最小 (mu*fn - |ft|)/(mu*fn)
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

EPS = 1e-9


def skew(p: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(p, dtype=float).reshape(3)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def build_grasp_matrix(contacts: np.ndarray) -> np.ndarray:
    """contacts: (n,3) -> G: (6, 3n), wrench = [force; torque about origin]."""
    contacts = np.asarray(contacts, dtype=float).reshape(-1, 3)
    G = np.zeros((6, 3 * len(contacts)))
    for i, p in enumerate(contacts):
        G[:3, 3 * i:3 * i + 3] = np.eye(3)
        G[3:, 3 * i:3 * i + 3] = skew(p)
    return G


def gravity_wrench(mass: float, gravity: Sequence[float]) -> np.ndarray:
    """质心处重力旋量 [m*g; 0]。gravity 是重力加速度向量, 例如 [0,0,-9.81]。"""
    g = np.asarray(gravity, dtype=float).reshape(3)
    return np.concatenate([mass * g, np.zeros(3)])


def _tangent_basis(n: np.ndarray):
    n = np.asarray(n, dtype=float)
    n = n / (np.linalg.norm(n) + EPS)
    # 选一个与 n 不平行的参考轴
    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(n, ref)) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, ref)
    t1 /= np.linalg.norm(t1) + EPS
    t2 = np.cross(n, t1)
    t2 /= np.linalg.norm(t2) + EPS
    return t1, t2


@dataclass
class ForceClosureConfig:
    mu: float = 0.5
    f_max: float = 70.0          # 单指最大法向力 N (Piper 夹爪量级, 可按实测改)
    f_min_metric: float = 0.2    # 判定"有接触"的最小法向力
    w_res: float = 1.0
    w_reg: float = 1e-4
    w_bal: float = 1e-3
    residual_tol: float = 1e-3   # 力平衡判定阈值
    friction_tol: float = 0.02   # 摩擦裕度容差 (允许 -2%)
    max_iter: int = 300
    print_level: int = 0


@dataclass
class ForceClosureResult:
    ok: bool
    forces: np.ndarray = field(default_factory=lambda: np.zeros((4, 3)))
    residual: float = float("inf")
    normal_forces: np.ndarray = field(default_factory=lambda: np.zeros(4))
    tangential_forces: np.ndarray = field(default_factory=lambda: np.zeros(4))
    friction_margin: float = -1.0
    sigma_min: float = 0.0
    sigma_max: float = 0.0
    condition: float = float("inf")
    wrench_volume: float = 0.0
    load_balance: float = 1.0
    wrench_share: float = 0.5
    w_left: np.ndarray = field(default_factory=lambda: np.zeros(6))
    w_right: np.ndarray = field(default_factory=lambda: np.zeros(6))
    force_closure: bool = False
    solver_status: str = ""
    message: str = ""


def solve_force_closure(
    contacts: np.ndarray,
    normals: np.ndarray,
    mass: float,
    gravity: Sequence[float] = (0.0, 0.0, -9.81),
    cfg: Optional[ForceClosureConfig] = None,
) -> ForceClosureResult:
    """求解 4 接触点力闭合 QP。contacts/normals 形状 (4,3)。"""
    cfg = cfg or ForceClosureConfig()
    contacts = np.asarray(contacts, dtype=float).reshape(-1, 3)
    normals = np.asarray(normals, dtype=float).reshape(-1, 3)
    n = len(contacts)
    if n != 4 or len(normals) != 4:
        raise ValueError("当前实现假定 4 个接触点 (双臂各 2 指)")

    G = build_grasp_matrix(contacts)
    w_ext = gravity_wrench(mass, gravity)

    # 先算不依赖求解器的指标
    sv = np.linalg.svd(G, compute_uv=False)
    sigma_min = float(sv[-1])
    sigma_max = float(sv[0])
    cond = float(sigma_max / (sigma_min + EPS))
    volume = float(np.prod(sv))
    base = ForceClosureResult(
        ok=False,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        condition=cond,
        wrench_volume=volume,
    )

    try:
        import casadi as ca
    except Exception as exc:  # pragma: no cover
        base.message = "casadi 不可用, 无法求解 QP: %s" % exc
        return base

    opti = ca.Opti()
    f = opti.variable(3 * n)
    s = opti.variable(6)

    Gd = ca.DM(G)
    wext = ca.DM(w_ext)
    w_left = Gd[:, :6] @ f[:6]
    w_right = Gd[:, 6:] @ f[6:]

    obj = (cfg.w_res * ca.sumsqr(s)
           + cfg.w_reg * ca.sumsqr(f)
           + cfg.w_bal * ca.sumsqr(w_left[:3] - w_right[:3]))
    opti.minimize(obj)
    opti.subject_to(Gd @ f + wext == s)

    mu_pyr = float(cfg.mu) / np.sqrt(2.0)
    for i in range(n):
        ni = np.asarray(normals[i], dtype=float)
        ni = ni / (np.linalg.norm(ni) + EPS)
        t1, t2 = _tangent_basis(ni)
        fi = f[3 * i:3 * i + 3]
        fn = ca.dot(ca.DM(ni), fi)
        opti.subject_to(fn >= 0.0)
        opti.subject_to(fn <= float(cfg.f_max))
        for t in (t1, t2):
            ft = ca.dot(ca.DM(t), fi)
            opti.subject_to(opti.bounded(-mu_pyr * fn, ft, mu_pyr * fn))

    # 初值: 按重力平均分到 4 个接触点, 沿各自法向
    f0 = np.zeros(3 * n)
    gdir = np.asarray(gravity, dtype=float)
    gnorm = np.linalg.norm(gdir)
    if gnorm > EPS:
        ghat = gdir / gnorm
        # 每个接触点承担的"抗重力"法向力
        for i in range(n):
            ni = np.asarray(normals[i], dtype=float)
            ni = ni / (np.linalg.norm(ni) + EPS)
            share = max(float(np.dot(ni, -ghat)), 0.15)
            fn0 = np.clip(mass * gnorm / (n * share), 0.1, cfg.f_max)
            f0[3 * i:3 * i + 3] = ni * fn0
    opti.set_initial(f, f0)
    opti.set_initial(s, np.zeros(6))

    opts = {
        "ipopt": {
            "print_level": int(cfg.print_level),
            "max_iter": int(cfg.max_iter),
            "tol": 1e-8,
            "acceptable_tol": 1e-6,
            "sb": "yes",
        },
        "print_time": False,
    }
    opti.solver("ipopt", opts)

    try:
        # IPOPT 的 C 层会往 stdout 打 banner; 用 Python 层重定向尽量压掉
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            sol = opti.solve()
        fval = np.asarray(sol.value(f), dtype=float).reshape(n, 3)
        sval = np.asarray(sol.value(s), dtype=float).reshape(6)
        base.ok = True
        base.solver_status = "optimal"
    except Exception as exc:
        # 求解失败时, 尝试拿当前可行点 (可能仍可用)
        try:
            fval = np.asarray(opti.debug.value(f), dtype=float).reshape(n, 3)
        except Exception:
            base.solver_status = "failed"
            base.message = str(exc)
            return base
        sval = G @ fval.reshape(-1) + w_ext
        base.solver_status = "infeasible"
        base.message = str(exc)

    base.forces = fval
    f_flat = fval.reshape(-1)
    w_left = G[:, :6] @ f_flat[:6]
    w_right = G[:, 6:] @ f_flat[6:]
    w_obj = w_left + w_right
    base.residual = float(np.linalg.norm(w_obj + w_ext))
    base.w_left = w_left.copy()
    base.w_right = w_right.copy()

    fn = np.einsum("ij,ij->i", fval, normals)
    ft = np.sqrt(np.maximum(np.sum(fval ** 2, axis=1) - fn ** 2, 0.0))
    base.normal_forces = fn
    base.tangential_forces = ft
    if np.any(fn > EPS):
        margins = (cfg.mu * fn - ft) / (cfg.mu * fn + EPS)
        base.friction_margin = float(np.min(margins))
    else:
        base.friction_margin = -1.0

    nl = np.linalg.norm(base.w_left[:3])
    nr = np.linalg.norm(base.w_right[:3])
    base.load_balance = float(abs(nl - nr) / (nl + nr + EPS))
    base.wrench_share = float(nl / (nl + nr + EPS))

    base.force_closure = (
        base.residual <= max(cfg.residual_tol, 0.01 * np.linalg.norm(w_ext))
        and np.all(fn >= cfg.f_min_metric)
        and base.friction_margin >= -cfg.friction_tol
    )
    # 求解器失败但残差很小时也接受
    if base.residual <= cfg.residual_tol and base.solver_status == "infeasible":
        base.force_closure = base.force_closure or (
            np.all(fn > 0.0) and base.friction_margin >= -cfg.friction_tol
        )
    return base


def pair_force_quality(result: ForceClosureResult, sigma_ref: float = 0.10) -> float:
    """把力闭合结果压成 0~1 的分数, 供配对排序。"""
    if not result.ok:
        return 0.0
    res_score = 1.0 / (1.0 + result.residual / 0.5)
    fc_score = 1.0 if result.force_closure else 0.0
    sigma_score = float(np.clip(result.sigma_min / max(sigma_ref, EPS), 0.0, 1.0))
    balance_score = 1.0 - float(np.clip(result.load_balance, 0.0, 1.0))
    friction_score = float(np.clip((result.friction_margin + 0.1) / 0.6, 0.0, 1.0))
    return float(
        0.30 * fc_score
        + 0.20 * res_score
        + 0.20 * sigma_score
        + 0.15 * balance_score
        + 0.15 * friction_score
    )
