"""HGGD 双臂扩展: 单臂候选配对 + 力闭合 QP + 可选 IK 评分。

最小示例::

    from bimanual.demo_pairing import main
    main()
"""

from .force_closure import (
    ForceClosureConfig,
    ForceClosureResult,
    build_grasp_matrix,
    gravity_wrench,
    pair_force_quality,
    solve_force_closure,
)
from .geometry import GraspGeometry, grasp_nominal_contacts, gripper_obb, obb_overlap
from .pairing import PairingConfig, PairResult, generate_pairs, parse_grasps

__all__ = [
    "ForceClosureConfig",
    "ForceClosureResult",
    "build_grasp_matrix",
    "gravity_wrench",
    "pair_force_quality",
    "solve_force_closure",
    "GraspGeometry",
    "grasp_nominal_contacts",
    "gripper_obb",
    "obb_overlap",
    "PairingConfig",
    "PairResult",
    "generate_pairs",
    "parse_grasps",
]
