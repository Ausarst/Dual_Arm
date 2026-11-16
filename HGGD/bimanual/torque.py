"""无六维力传感器时，用关节电机力矩估计末端外力 / 双臂负载分配。

Piper 的反馈
------------
``piper_ctrl_single_node.py`` 已经把 SDK 的 HighSpd 电机反馈写进
``sensor_msgs/JointState.effort``::

    effort_0..5 = motor_1..6.effort / 1000     # 单位 N·m (SDK 原始为 0.001 N·m)
    effort_6    = gripper.effort / 1000        # 夹爪力矩, 同样 0.001 N·m

所以不需要额外的力传感器，至少有 6 个关节力矩 + 1 个夹爪力矩可用。

能观测到什么、不能观测到什么
----------------------------
机械臂动力学::

    M(q) qdd + C(q,qd) qd + g(q) = tau + J^T F_ext

``F_ext`` 是环境作用在末端工具上的六维旋量。关节力矩残差只能观测到
``J^T F_ext``，也就是末端**外部负载**; 对于双臂夹持同一物体:

- 两臂各自的外部负载可以估计，从而做负载分配、重力辨识、滑移检测;
- 物体受到的**内部挤压力** (squeezing) 在物体合力中互相抵消，不进入
  ``J^T F_ext``，因此**不能**由臂关节力矩观测。它需要夹爪电机 effort/
  电流，或者指面接触模型/柔顺机构来估计。这是本模块最重要的边界。

动量观测器
----------
::

    p = M(q) qd
    r = K (p - p_int)
    p_int_dot = tau + C^T qd - g + r

若 ``F_ext`` 为常值，则 ``r -> J^T F_ext``，且不需要 qdd。证明::

    r_dot = K (p_dot - p_int_dot)
          = K (tau + C^T qd - g + J^T F - tau - C^T qd + g - r)
          = K (J^T F - r)

静态时 ``tau = g - J^T F``，所以 ``p_int_dot = -J^T F + r -> 0``，不会漂移。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

EPS = 1e-9


# ---------------------------------------------------------------------------
# 基础映射
# ---------------------------------------------------------------------------
def damped_pinv(A: np.ndarray, damping: float = 1e-3) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    if A.ndim != 2:
        raise ValueError("A 必须是二维矩阵")
    return A.T @ np.linalg.inv(A @ A.T + (damping ** 2) * np.eye(A.shape[0]))


def joint_torque_from_wrench(J: np.ndarray, wrench: Sequence[float]) -> np.ndarray:
    """tau_ext = J^T F_ext (6 维关节力矩)。"""
    return np.asarray(J, dtype=float).T @ np.asarray(wrench, dtype=float).reshape(6)


def wrench_from_joint_torque(J: np.ndarray, tau_ext: Sequence[float], damping: float = 1e-3) -> np.ndarray:
    """由 J^T F = tau_ext 反解 F (阻尼最小二乘)。"""
    J = np.asarray(J, dtype=float)
    tau = np.asarray(tau_ext, dtype=float).reshape(-1)
    return damped_pinv(J.T, damping=damping) @ tau


def quasi_static_wrench(g: np.ndarray, tau_meas: np.ndarray, J: np.ndarray,
                        damping: float = 1e-3) -> np.ndarray:
    """准静态近似: F_ext = pinv(J^T) (g - tau_meas)。

    适用于低速/静止夹持。运动时请用 MomentumObserver。
    """
    return wrench_from_joint_torque(J, np.asarray(g, dtype=float) - np.asarray(tau_meas, dtype=float),
                                    damping=damping)


def load_share(w1: np.ndarray, w2: np.ndarray) -> dict:
    """两臂外力旋量的负载分配 (只对力部分做归一化)。"""
    w1 = np.asarray(w1, dtype=float).reshape(6)
    w2 = np.asarray(w2, dtype=float).reshape(6)
    f1, f2 = np.linalg.norm(w1[:3]), np.linalg.norm(w2[:3])
    return {
        "share1": float(f1 / (f1 + f2 + EPS)),
        "share2": float(f2 / (f1 + f2 + EPS)),
        "imbalance": float(abs(f1 - f2) / (f1 + f2 + EPS)),
        "sum_force": (w1[:3] + w2[:3]).tolist(),
    }


def estimate_payload_mass(w1: np.ndarray, w2: np.ndarray, gravity: float = 9.81) -> float:
    """两臂都托住物体且准静态时, 物体重力 = 两臂外力之和。"""
    f = np.asarray(w1, dtype=float).reshape(6)[:3] + np.asarray(w2, dtype=float).reshape(6)[:3]
    return float(np.linalg.norm(f) / max(gravity, EPS))


def required_normal_force(tangential_load: float, mu: float, n_contacts: int = 4,
                          safety: float = 1.5) -> float:
    """抵抗给定切向负载所需的总法向力 (平均分到 n_contacts)。"""
    return float(safety * abs(tangential_load) / (max(mu, EPS) * max(n_contacts, 1)))


def squeeze_force_from_gripper_effort(effort_nm: float, k_force_per_nm: float) -> float:
    """夹爪 effort -> 指面法向力。

    ``k_force_per_nm`` 必须用测力计/砝码标定: 夹住一个已知重量的物体,
    逐步增大 effort 直到不下滑, 记录临界 effort, 由 ``f = m g / mu`` 反推。
    不要直接把 SDK 的 effort 当成牛顿。
    """
    return float(abs(effort_nm) * k_force_per_nm)


# ---------------------------------------------------------------------------
# 动量观测器
# ---------------------------------------------------------------------------
@dataclass
class ObserverState:
    p_int: np.ndarray
    r: np.ndarray
    initialized: bool = False


class MomentumObserver:
    """基于 pinocchio 的关节力矩动量观测器。

    用法::

        obs = MomentumObserver(model, K=80.0)
        for q, dq, tau in stream:
            r = obs.update(q, dq, tau, dt=0.005)
            F_ext = wrench_from_joint_torque(J, r)
    """

    def __init__(self, model, K: float = 80.0):
        import pinocchio as pin  # noqa: F401

        self.model = model
        self.data = model.createData()
        self.K = float(K)
        self.state = ObserverState(p_int=np.zeros(model.nv), r=np.zeros(model.nv))

    def reset(self):
        self.state = ObserverState(p_int=np.zeros(self.model.nv), r=np.zeros(self.model.nv))

    def update(self, q, dq, tau, dt: float) -> np.ndarray:
        import pinocchio as pin

        q = np.asarray(q, dtype=float).reshape(-1)
        dq = np.asarray(dq, dtype=float).reshape(-1)
        tau = np.asarray(tau, dtype=float).reshape(-1)

        M = pin.crba(self.model, self.data, q)
        C = pin.computeCoriolisMatrix(self.model, self.data, q, dq)
        g = pin.computeGeneralizedGravity(self.model, self.data, q)

        p = M @ dq
        if not self.state.initialized:
            self.state.p_int = p.copy()
            self.state.initialized = True
        r = self.K * (p - self.state.p_int)
        p_int_dot = tau + C.T @ dq - g + r
        self.state.p_int = self.state.p_int + dt * p_int_dot
        self.state.r = r
        return r

    @property
    def residual(self) -> np.ndarray:
        return self.state.r.copy()


# ---------------------------------------------------------------------------
# 测试/标定辅助
# ---------------------------------------------------------------------------
def simulate_observer_check(model, q, dq, F_ext, dt=1e-3, steps=3000, K=120.0):
    """用已知 F_ext 生成力矩, 检查观测器是否收敛到 J^T F_ext。

    仅用于单元测试/标定, 不参与实机。
    """
    import pinocchio as pin

    data = model.createData()
    q = np.asarray(q, dtype=float)
    dq = np.asarray(dq, dtype=float)
    # 末端 frame: 最后一个 frame (测试时可用 model.getFrameId)
    fid = model.nframes - 1
    J = pin.computeFrameJacobian(model, data, q, fid, pin.LOCAL_WORLD_ALIGNED)
    tau_ext = J.T @ np.asarray(F_ext, dtype=float)
    tau = pin.rnea(model, data, q, dq, np.zeros(model.nv)) - tau_ext
    obs = MomentumObserver(model, K=K)
    for _ in range(steps):
        obs.update(q, dq, tau, dt)
    return obs.residual, tau_ext
