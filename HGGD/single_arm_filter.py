"""单臂抓取筛选器。

这个模块的筛选逻辑来自 piper/scripts/hggd_endpose_dual_arm.py 的
select_grasp()，顺序和注释尽量原样保留；区别是：
  - 不在这里发运动指令，只返回选中的 PoseStamped；
  - 由 object_serv.py 在 arm_mode == "single" 时调用。

单臂和双臂的调用关系是对称的：
    object_serv
      ├── single: select_single_grasp(...)      # 本文件
      └── dual:   pair_object_candidates(...)   # object_pairing.py
"""

from dataclasses import dataclass
from typing import List, Optional
import os
import sys

import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as SR

from bimanual.geometry import GraspGeometry, refine_contacts_face

# HGGD 抓取系 -> Piper 工具系：tool z = HGGD 第 0 列（接近轴）。
TOOL_FIXUP = SR.from_euler("y", np.pi / 2)


@dataclass
class SingleArmFilterConfig:
    # 只筛选不执行：这里保留字段，执行动作由外部脚本决定
    filter_only: bool = True
    use_ik: bool = True
    ik_max_candidates: int = 3

    # 相机侧 ROI
    roi_left: float = 0.25
    roi_right: float = 0.25
    roi_top: float = 0.02
    roi_bottom: float = 0.02
    width_max: float = 0.12
    z_min: float = 0.05

    # 桌面/朝向
    body_clearance: float = 0.10
    link5_clearance: float = 0.03
    table_z: float = 0.0
    L_body: float = 0.2268
    yaw_max_deg: float = 80.0
    horizontal_min: float = 0.20
    relay_backdist: float = 0.15

    # 单臂加权评分权重（二次型最小二乘，不是力平衡 QP）
    w_view: float = 0.30
    w_score: float = 0.25
    w_center: float = 0.15
    w_normal: float = 0.25
    # 两侧法向残差权重：单视角有系统误差，权重不宜大。
    w_parallel: float = 0.05

    # 指面/法向软评分参数
    finger_length: float = 0.07
    finger_height: float = 0.02
    contact_max_snap: float = 0.02
    sep_min: float = 0.02
    normal_k: int = 20
    debug_all_candidates: bool = False

    # 臂基系工作空间
    ws_r_min: float = 0.10
    ws_r_max: float = 0.60
    ws_z_min: float = 0.00
    ws_z_max: float = 0.50


@dataclass
class SingleArmResult:
    ok: bool
    pose: Optional[PoseStamped]
    width: float
    score: float
    index: int
    message: str


def format_config_table(cfg: SingleArmFilterConfig) -> str:
    """打印单臂筛选参数表（中文名 + 值 + 解释）。"""
    rows = [
        ("J_view", "视角朝向约束", "(1-a·r)^2", "接近轴 a 与相机→物体中心 r 的偏差"),
        ("J_score", "HGGD 分数约束", "(1-score)^2", "HGGD 原始分数的偏差"),
        ("J_center", "中心距离约束", "(d/d0)^2", "抓取中心到物体中心距离的归一化平方"),
        ("J_normal", "两侧法向约束", "0.5[(1-s0)^2+(1-s1)^2]", "两个指面法向与 ±b 的带符号对齐度"),
        ("J_parallel", "两侧法向残差", "(1+n0·n1)^2", "两个接触面法向是否反向平行"),
        ("width_max", "最大开度", cfg.width_max, "HGGD 全开度上限，米"),
        ("z_min", "最小深度", cfg.z_min, "相机系 z 下限，米"),
        ("contact_max_snap", "指面吸附距离上限", cfg.contact_max_snap, "指面到最近点的最大允许距离，米"),
        ("sep_min", "两侧接触点最小间距", cfg.sep_min, "两接触点在开合轴上的最小距离，米"),
        ("finger_length", "指面长度", cfg.finger_length, "沿接近轴方向的指面长度，米"),
        ("finger_height", "指面高度", cfg.finger_height, "沿高度轴方向的指面高度，米"),
        ("normal_k", "法向邻域点数", cfg.normal_k, "PCA 估计表面法向的 kNN 点数"),
        ("body_clearance", "本体安全高度", cfg.body_clearance, "a2>0 时要求 body_z 高于该值，米"),
        ("link5_clearance", "Link5 桌面安全高度", cfg.link5_clearance, "IK 后 link5 距桌面的最小高度，米"),
        ("table_z", "桌面高度", cfg.table_z, "臂基系桌面 z，米"),
        ("yaw_max_deg", "接近方向 yaw 上限", cfg.yaw_max_deg, "臂基系水平接近角的绝对值上限，度"),
        ("horizontal_min", "水平分量阈值", cfg.horizontal_min, "a0/a1 水平分量超过该值才检查 yaw"),
        ("ws_r_min", "工作空间最小半径", cfg.ws_r_min, "臂基系水平半径下限，米"),
        ("ws_r_max", "工作空间最大半径", cfg.ws_r_max, "臂基系水平半径上限，米"),
        ("ws_z_min", "工作空间最小高度", cfg.ws_z_min, "臂基系 z 下限，米"),
        ("ws_z_max", "工作空间最大高度", cfg.ws_z_max, "臂基系 z 上限，米"),
        ("ik_max_candidates", "IK 最多尝试数", cfg.ik_max_candidates, "最多对多少个候选做 IK"),
        ("grid_center_max", "mask-grid 最大中心数", 256, "object_serv 限制的网格中心数"),
        ("center_num", "heatmap 最大中心数", 64, "heatmap 模式的中心数"),
    ]
    lines = ["单臂筛选参数表:"]
    for key, cn, val, desc in rows:
        lines.append("  %-22s %-18s = %-8s  # %s" % (key, cn, val, desc))
    return "\n".join(lines)


class SingleArmFilter:
    """单臂 HGGD 候选筛选器。

    输入是 object_pipeline 生成的 candidate dict 列表：
        {translation, rotation, width, height, depth, score, ...}
    输出是第一个通过 ROI/TF/工作空间/IK 检查的位姿。
    """

    def __init__(self, cfg: SingleArmFilterConfig, cam_frame: str,
                 arm_base_frame: str, tf_buffer, cam_K: Optional[np.ndarray],
                 cam_width: int = 0, cam_height: int = 0):
        self.cfg = cfg
        self.cam_frame = cam_frame
        self.arm_base_frame = arm_base_frame
        self.tf_buffer = tf_buffer
        self.cam_K = cam_K
        self.cam_width = int(cam_width)
        self.cam_height = int(cam_height)
        self._ik_checker = None
        self._cam_info_logged = False

    # ------------------------------------------------------------------
    # 懒加载 IKCheck：casadi/pinocchio 比较重，不要每个候选都重建。
    # ------------------------------------------------------------------
    def get_ik_checker(self):
        if self._ik_checker is None:
            try:
                # ik_check.py 在 piper/scripts 下；object_serv 从 HGGD 启动时
                # 可能没把这个目录放进 sys.path。
                piper_scripts = os.path.abspath(os.path.join(
                    os.path.dirname(__file__), "..", "two_arm", "src",
                    "piper", "scripts"))
                if piper_scripts not in sys.path:
                    sys.path.insert(0, piper_scripts)
                from ik_check import IKCheck
                self._ik_checker = IKCheck()
                rospy.loginfo("[single_arm_filter] IKCheck 初始化完成")
            except Exception as exc:
                rospy.logerr("[single_arm_filter] IKCheck 初始化失败: %s", exc)
                self._ik_checker = False
        return self._ik_checker if self._ik_checker is not False else None

    def check_workspace(self, name: str, pos_cmd: List[float]) -> bool:
        """臂基系工作空间粗检：半径 + z 范围。"""
        c = self.cfg
        r = float(np.sqrt(pos_cmd[0] ** 2 + pos_cmd[1] ** 2))
        ok = (c.ws_r_min <= r <= c.ws_r_max and
              c.ws_z_min <= pos_cmd[2] <= c.ws_z_max)
        if not ok:
            rospy.loginfo("[single_arm_filter][%s] out of workspace: "
                          "r=%.3f z=%.3f", name, r, pos_cmd[2])
        return bool(ok)

    @staticmethod
    def _pca_normal(pts):
        if len(pts) < 4:
            return np.zeros(3)
        q = pts - pts.mean(axis=0)
        cov = q.T @ q / max(len(pts) - 1, 1)
        _, v = np.linalg.eigh(cov)
        return v[:, 0]

    def _normal_score(self, g, points, tree, object_center):
        """两侧指面法向校验。

        返回:
          s_mean: 两侧带符号 align 的均值，仅用于日志/兼容；
          aligns: 两侧带符号 align；
          d: 两侧指面吸附距离；
          s0, s1: 两侧带符号 align；
          parallel: 1 + n1·n2，理想为 0；
          sep: 两接触点在开合轴方向的距离；
          pdist: 两接触点欧氏距离。

        带符号约定（表面法向朝外）:
          +b 侧期望 n_s ≈ +b -> s0 = n_s·(+b)
          -b 侧期望 n_s ≈ -b -> s1 = n_s·(-b)
        """
        if points is None or len(points) < 8 or tree is None:
            flags = {"cd_ok": False, "side_ok": False, "sep_ok": False,
                     "width_ok": False, "contact_ok": False,
                     "reason": "no_points"}
            return (0.5, np.array([0.5, 0.5]), np.array([np.inf, np.inf]),
                    0.5, 0.5, 0.0, 0.0, 0.0, flags)
        T = np.eye(4)
        T[:3, :3] = np.asarray(g.get("rotation", np.eye(3)), float)
        T[:3, 3] = np.asarray(g.get("translation", [0, 0, 0]), float)
        gg = GraspGeometry(
            T=T, width=float(g.get("width", 0.06)),
            height=float(g.get("height", 0.02)),
            depth=float(g.get("depth", 0.02)),
            score=float(g.get("score", 0.0)))
        p, n0, d = refine_contacts_face(
            points, None, gg, com=object_center,
            finger_length=self.cfg.finger_length,
            finger_height=self.cfg.finger_height,
            max_snap=self.cfg.contact_max_snap)
        b = gg.closing
        # 表面法向朝外时：+b 侧期望 +b，-b 侧期望 -b。
        expected = np.stack([b, -b], axis=0)
        normals_s, aligns = [], []
        for i in range(2):
            k = int(min(max(4, self.cfg.normal_k), len(points)))
            _, idx = tree.query(p[i], k=k)
            neigh = np.asarray(points)[np.atleast_1d(idx)]
            n_s = self._pca_normal(neigh)
            if np.linalg.norm(n_s) < 1e-9:
                n_s = expected[i]
            else:
                n_s = n_s / np.linalg.norm(n_s)
                # 朝物体外侧
                if object_center is not None:
                    if np.dot(n_s, p[i] - np.asarray(object_center, float)) < 0:
                        n_s = -n_s
            normals_s.append(n_s)
            aligns.append(float(np.dot(n_s, expected[i])))
        aligns = np.asarray(aligns, float)
        s0, s1 = float(aligns[0]), float(aligns[1])
        parallel = float(1.0 + np.dot(normals_s[0], normals_s[1]))
        sep = float(abs(np.dot(p[0] - p[1], b)))
        pdist = float(np.linalg.norm(p[0] - p[1]))

        # 接触有效性：两侧都吸附、两侧符号相反、间距足够、宽度能容纳间距。
        cd_ok = bool(d[0] <= self.cfg.contact_max_snap and
                     d[1] <= self.cfg.contact_max_snap)
        y0 = float(np.dot(p[0] - gg.center, b))
        y1 = float(np.dot(p[1] - gg.center, b))
        side_ok = bool(y0 > 0.0 and y1 < 0.0)
        sep_ok = bool(sep >= self.cfg.sep_min)
        width_ok = bool(float(gg.width) >= sep - 1e-6)
        reasons = []
        if not cd_ok:
            reasons.append("cd")
        if not side_ok:
            reasons.append("side")
        if not sep_ok:
            reasons.append("sep")
        if not width_ok:
            reasons.append("width<sep")
        flags = {"cd_ok": cd_ok, "side_ok": side_ok, "sep_ok": sep_ok,
                 "width_ok": width_ok,
                 "contact_ok": bool(cd_ok and side_ok and sep_ok and width_ok),
                 "reason": "ok" if not reasons else ",".join(reasons)}
        return (float(np.mean(aligns)), aligns, d,
                s0, s1, parallel, sep, pdist, flags)

    def score_candidate(self, g, object_center=None, object_scale=None,
                        object_points=None, tree=None):
        """单臂二次型加权评分，越小越好。

        J = w_view * (1 - a·r)^2
          + w_score * (1 - score)^2
          + w_center * (d / d0)^2
          + w_normal * (1 - s_normal)^2

        s_normal = mean(|cos(点云表面法向, 指面名义法向)|)，
        越接近 1 表示开合轴越贴合表面法向。
        """
        cfg = self.cfg
        R = np.asarray(g.get("rotation", np.eye(3)), float)
        a = R[:, 0]  # HGGD 接近轴，相机系

        # 单视角可信方向 r：相机中心 -> 物体几何中心。
        # 注意：不是相机光轴 z_cam，也不是当前夹爪姿态。
        if object_center is not None and np.linalg.norm(object_center) > 1e-9:
            r = np.asarray(object_center, float)
            r = r / np.linalg.norm(r)
            ray_dot = float(np.dot(a, r))
        else:
            # 没有物体中心时退回光轴，仅作兜底
            r = np.array([0.0, 0.0, 1.0])
            ray_dot = float(a[2])
        # 接近轴应指向物体中心；负值表示朝反方向，直接记 0。
        s_view = float(np.clip(ray_dot, 0.0, 1.0))
        j_view = (1.0 - s_view) ** 2

        score = float(np.clip(g.get("score", 0.0), 0.0, 1.0))
        j_score = (1.0 - score) ** 2

        if object_center is not None and object_scale is not None and object_scale > 1e-6:
            c = np.asarray(g.get("translation", [0, 0, 0]), float)
            d = float(np.linalg.norm(c - np.asarray(object_center, float)))
            # 不做截断：抓取中心越远，中心代价应持续增大。
            j_center = (d / float(object_scale)) ** 2
        else:
            j_center = 0.0

        (s_normal, aligns, cdist, s0, s1,
         parallel, sep, pdist, contact_flags) = self._normal_score(
            g, object_points, tree, object_center)

        # 两侧分别参与，不再用平均后的单个 s_normal 掩盖单面接触。
        j_normal = 0.5 * ((1.0 - s0) ** 2 + (1.0 - s1) ** 2)
        # 两侧法向残差：理想 n1·n2 ≈ -1，即 parallel ≈ 0。
        # 权重默认 0，只记录，不参与排序。
        j_parallel = parallel ** 2

        cost = (cfg.w_view * j_view +
                cfg.w_score * j_score +
                cfg.w_center * j_center +
                cfg.w_normal * j_normal +
                cfg.w_parallel * j_parallel)
        return float(cost), {
            "j_view": j_view, "j_score": j_score, "j_center": j_center,
            "j_normal": j_normal, "s_normal": s_normal,
            "s0": s0, "s1": s1, "parallel": parallel,
            "j_parallel": j_parallel, "sep": sep, "pdist": pdist,
            "normal_align": aligns, "contact_dist": cdist,
            "contact_ok": contact_flags["contact_ok"],
            "contact_reason": contact_flags["reason"],
            "cd_ok": contact_flags["cd_ok"],
            "side_ok": contact_flags["side_ok"],
            "sep_ok": contact_flags["sep_ok"],
            "width_ok": contact_flags["width_ok"],
            "s_view": s_view, "ray_dot": ray_dot, "r": r.tolist(),
            "score": score,
        }

    def select_grasp(self, grasps, object_center=None,
                     object_scale=None, object_points=None) -> SingleArmResult:
        """按 score 从高到低筛选候选。

        筛选顺序和原 hggd_endpose_dual_arm.select_grasp() 保持一致：
          1. 相机侧预筛：z、width、u/v ROI（不查 TF、不做 IK）
          2. 只查一次 T_base_cam
          3. a2<0 直接保留；a2==0 查 p_z；a2>0 查 body_z
          4. 接近轴有水平分量时检查 a0/yaw；近竖直顶抓跳过左右
          5. grip/upper workspace
          6. grip/upper IKCheck；a2>=0 再用 link5 实际 FK z 复核
          7. 第一个通过者返回
        """
        cfg = self.cfg
        if not grasps:
            return SingleArmResult(False, None, 0.0, 0.0, -1,
                                   "HGGD 没有候选，单臂筛选无法开始")
        # 单臂不使用力平衡 QP；先按二次型加权代价从小到大排序。
        tree = cKDTree(object_points) if object_points is not None and len(object_points) >= 8 else None
        scored = []
        for g in grasps:
            cost, parts = self.score_candidate(
                g, object_center, object_scale, object_points, tree)
            scored.append((cost, g, parts))
        scored.sort(key=lambda x: x[0])
        costs_list = [c for c, _, _ in scored]
        candidates = [g for _, g, _ in scored]
        parts_list = [p for _, _, p in scored]
        if self.cfg.debug_all_candidates:
            for j, (g, parts, cost) in enumerate(zip(candidates, parts_list, costs_list)):
                Rj = np.asarray(g.get("rotation", np.eye(3)), float)
                rospy.loginfo(
                    "CAND %02d J=%.3f score=%.3f s_n=%.3f ray=%.3f "
                    "center=%.3f width=%.4f bz_cam=%.3f "
                    "sn0=%.3f sn1=%.3f par=%.3f cd0=%.3f cd1=%.3f "
                    "sep=%.3f ok=%s az=%.3f t=%s",
                    j, cost, float(g.get("score", 0.0)),
                    float(parts.get("s_normal", 0.0)),
                    float(parts.get("ray_dot", 0.0)),
                    float(parts.get("j_center", 0.0)),
                    float(g.get("width", 0.0)), float(Rj[2, 1]),
                    float(parts.get("s0", 0.0)), float(parts.get("s1", 0.0)),
                    float(parts.get("parallel", 0.0)),
                    float(parts.get("contact_dist", [0, 0])[0]),
                    float(parts.get("contact_dist", [0, 0])[1]),
                    float(parts.get("sep", 0.0)),
                    str(parts.get("contact_reason", "?")), float(Rj[2, 0]),
                    np.round(np.asarray(g.get("translation", [0, 0, 0])), 3))
        pre = []
        n_z = n_width = n_roi = n_bad_rot = n_contact = 0
        for idx, (g, parts, cost) in enumerate(zip(candidates, parts_list, costs_list)):
            score = float(g.get("score", 0.0))
            width = float(g.get("width", 0.0))
            p_cam = np.array(g.get("translation", [0, 0, 0]), dtype=float)
            try:
                R_cam = np.array(g.get("rotation", np.eye(3)), dtype=float)
                if R_cam.shape != (3, 3):
                    raise ValueError("rotation shape %s" % (R_cam.shape,))
            except Exception as exc:
                n_bad_rot += 1
                rospy.logwarn("[single_arm_filter][%02d] rotation invalid: %s", idx, exc)
                continue
            z = float(p_cam[2])
            b_cam = R_cam[:, 1]
            # cost 由 score_candidate 一次算好，这里只用于日志/后续筛选。
            # tag 只保留筛选需要的量：J/score/s_n/ray/center/width/bz。
            # z 仍用于 z_min 硬筛，但不再打印。
            tag = ("[%02d J=%.3f score=%.3f s_n=%.3f ray=%.3f "
                   "center=%.3f width=%.4f bz_cam=%.3f "
                   "sn0=%.3f sn1=%.3f par=%.3f "
                   "cd0=%.3f cd1=%.3f sep=%.3f]") % (
                idx, cost, score, parts.get("s_normal", 0.0),
                parts.get("ray_dot", 0.0), parts.get("j_center", 0.0),
                width, float(b_cam[2]),
                parts.get("s0", 0.0), parts.get("s1", 0.0),
                parts.get("parallel", 0.0),
                float(parts.get("contact_dist", [0, 0])[0]),
                float(parts.get("contact_dist", [0, 0])[1]),
                parts.get("sep", 0.0))
            if not parts.get("contact_ok", True):
                n_contact += 1
                rospy.loginfo("%s reject: contact=%s", tag,
                              parts.get("contact_reason", "invalid"))
                continue
            if z <= cfg.z_min:
                n_z += 1
                rospy.loginfo("%s reject: z<=%.3f", tag, cfg.z_min)
                continue
            if width > cfg.width_max:
                n_width += 1
                rospy.loginfo("%s reject: width>%.3f", tag, cfg.width_max)
                continue
            # ROI 预筛已移除：物体已经由实例分割 mask + HGGD heatmap 限定，单臂这里不再按图像左右 25% / 上下 2% 切 ROI，避免把靠边但有效的候选删掉。
            # 原 ROI 逻辑保留在下面注释里，方便以后需要时恢复。
            # if self.cam_K is not None and self.cam_width > 0 and self.cam_height > 0:
            #     fx, fy = self.cam_K[0, 0], self.cam_K[1, 1]
            #     cx, cy = self.cam_K[0, 2], self.cam_K[1, 2]
            #     u = fx * p_cam[0] / z + cx
            #     v = fy * p_cam[1] / z + cy
            #     u_min = cfg.roi_left * self.cam_width
            #     u_max = (1.0 - cfg.roi_right) * self.cam_width
            #     v_min = cfg.roi_top * self.cam_height
            #     v_max = (1.0 - cfg.roi_bottom) * self.cam_height
            #     if not (u_min < u < u_max and v_min < v < v_max):
            #         n_roi += 1
            #         rospy.loginfo("%s reject: ROI u=%.1f v=%.1f", tag, u, v)
            #         continue
            # elif not self._cam_info_logged:
            #     rospy.logwarn("[single_arm_filter] 没有 camera_info，跳过 ROI 预筛")
            #     self._cam_info_logged = True
            pre.append((idx, score, width, p_cam, R_cam, cost, parts, tag))

        if not pre:
            msg = ("相机侧预筛后没有候选: input=%d, z<=%.3f=%d, "
                   "width>%.3f=%d, ROI=%d, rot=%d, contact=%d"
                   % (len(candidates), cfg.z_min, n_z, cfg.width_max,
                      n_width, n_roi, n_bad_rot, n_contact))
            rospy.logwarn("[single_arm_filter] %s", msg)
            return SingleArmResult(False, None, 0.0, 0.0, -1, msg)

        # 只查一次 TF；后面所有候选共用 R_bc/t_bc。
        try:
            tf = self.tf_buffer.lookup_transform(
                self.arm_base_frame, self.cam_frame, rospy.Time(0),
                rospy.Duration(1.0))
        except Exception as exc:
            rospy.logerr("[single_arm_filter] TF %s -> %s failed: %s",
                         self.cam_frame, self.arm_base_frame, exc)
            return SingleArmResult(False, None, 0.0, 0.0, -1,
                                   "TF failed: %s" % exc)

        q_tf = tf.transform.rotation
        R_bc = SR.from_quat([q_tf.x, q_tf.y, q_tf.z, q_tf.w]).as_matrix()
        t_bc = np.array([tf.transform.translation.x,
                         tf.transform.translation.y,
                         tf.transform.translation.z], dtype=float)

        ik_tried = 0
        for idx, score, width, p_cam, R_cam, cost, parts, tag in pre:
            # 1) 变到臂基系，并应用 HGGD -> Piper 工具系的 Ry(+90)
            R_tool = R_bc @ R_cam @ TOOL_FIXUP.as_matrix()
            b_tool = R_tool[:, 1]
            p = R_bc @ p_cam + t_bc
            a = R_tool[:, 2]  # 工具接近轴
            a0, a1, a2 = float(a[0]), float(a[1]), float(a[2])

            # 2) 桌面/朝向：a2<0 自上而下；a2>=0 检查 body_z
            if a2 < 0.0:
                body_z = None
                body_ok = True
            elif abs(a2) < 1e-9:
                body_z = float(p[2])
                body_ok = body_z >= cfg.body_clearance
            else:
                body_z = float(p[2] - cfg.L_body * a2)
                body_ok = body_z >= cfg.body_clearance
            if not body_ok:
                rospy.loginfo("%s reject: a2=%.3f body_z=%.3f < %.3f",
                              tag, a2, body_z, cfg.body_clearance)
                continue

            # # 3) 接近轴左右：近竖直顶抓时 a0/a1 很小，跳过左右检查
            # h = float(np.hypot(a0, a1))
            # if h >= cfg.horizontal_min:
            #     if a0 <= 0.0:
            #         rospy.loginfo("%s reject: a0=%.3f <=0", tag, a0)
            #         continue
            #     yaw_deg = float(np.degrees(np.arctan2(a1, a0)))
            #     if abs(yaw_deg) > cfg.yaw_max_deg:
            #         rospy.loginfo("%s reject: yaw=%.1f > %.1f",
            #                       tag, yaw_deg, cfg.yaw_max_deg)
            #         continue
            # else:
            #     yaw_deg = 0.0

            # 4) workspace：grip + upper（沿 -a 后退 relay_backdist）
            rpy = SR.from_matrix(R_tool).as_euler("xyz")
            grip_cmd = list(p) + list(rpy)
            upper_p = p - cfg.relay_backdist * a
            upper_cmd = list(upper_p) + list(rpy)
            if not self.check_workspace("grip", grip_cmd):
                continue
            if not self.check_workspace("upper", upper_cmd):
                continue

            # 5) IKCheck
            if cfg.use_ik:
                if ik_tried >= cfg.ik_max_candidates:
                    rospy.logwarn("[single_arm_filter] 达到 ik_max_candidates=%d",
                                  cfg.ik_max_candidates)
                    break
                checker = self.get_ik_checker()
                if checker is None:
                    return SingleArmResult(False, None, 0.0, 0.0, -1,
                                           "IKCheck unavailable")
                ik_tried += 1
                ok_g, q_g, pe_g, oe_g, col_g = checker.check(*grip_cmd)
                ok_u, q_u, pe_u, oe_u, col_u = checker.check(*upper_cmd)
                if not (ok_g and ok_u):
                    rospy.loginfo("%s reject: IK grip=%s upper=%s",
                                  tag, ok_g, ok_u)
                    continue
                if a2 >= 0.0:
                    l5_g = checker.link5_z(q_g)
                    l5_u = checker.link5_z(q_u)
                    if min(l5_g, l5_u) < cfg.table_z + cfg.link5_clearance:
                        rospy.loginfo("%s reject: link5_z grip=%.3f upper=%.3f",
                                      tag, l5_g, l5_u)
                        continue

            # 6) 选中，转成 PoseStamped
            pose = PoseStamped()
            pose.header.stamp = rospy.Time.now()
            pose.header.frame_id = self.arm_base_frame
            pose.pose.position.x = float(p[0])
            pose.pose.position.y = float(p[1])
            pose.pose.position.z = float(p[2])
            quat = SR.from_matrix(R_tool).as_quat()
            pose.pose.orientation.x = float(quat[0])
            pose.pose.orientation.y = float(quat[1])
            pose.pose.orientation.z = float(quat[2])
            pose.pose.orientation.w = float(quat[3])
            b_tool = R_tool[:, 1]
            rospy.loginfo("%s SELECT: p=[%.3f,%.3f,%.3f] a=[%.3f,%.3f,%.3f] "
                          "b=[%.3f,%.3f,%.3f] bz_base=%.3f J=%.3f "
                          "(view=%.3f score=%.3f center=%.3f normal=%.3f "
                          "s_n=%.3f sn0=%.3f sn1=%.3f par=%.3f "
                          "cd=[%.3f,%.3f] sep=%.3f pdist=%.3f)",
                          tag, p[0], p[1], p[2], a0, a1, a2,
                          b_tool[0], b_tool[1], b_tool[2],
                          float(b_tool[2]), cost,
                          parts.get("j_view", 0), parts.get("j_score", 0),
                          parts.get("j_center", 0), parts.get("j_normal", 0),
                          parts.get("s_normal", 0), parts.get("s0", 0),
                          parts.get("s1", 0), parts.get("parallel", 0),
                          float(parts.get("contact_dist", [0, 0])[0]),
                          float(parts.get("contact_dist", [0, 0])[1]),
                          parts.get("sep", 0), parts.get("pdist", 0))
            return SingleArmResult(True, pose, width, score, idx, "ok")

        return SingleArmResult(False, None, 0.0, 0.0, -1,
                               "没有候选通过筛选")


def select_single_grasp(candidates, cfg: SingleArmFilterConfig,
                        cam_frame: str, arm_base_frame: str, tf_buffer,
                        cam_K: Optional[np.ndarray],
                        cam_width: int, cam_height: int,
                        object_center=None, object_scale=None,
                        object_points=None) -> SingleArmResult:
    """object_serv 调用的单臂筛选入口；和 pair_object_candidates 对称。"""
    selector = SingleArmFilter(cfg, cam_frame, arm_base_frame, tf_buffer,
                               cam_K, cam_width, cam_height)
    return selector.select_grasp(candidates, object_center=object_center,
                                 object_scale=object_scale,
                                 object_points=object_points)
