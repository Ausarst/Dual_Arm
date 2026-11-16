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
from scipy.spatial.transform import Rotation as SR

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
    width_max: float = 0.07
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
    w_view: float = 0.35
    w_score: float = 0.35
    w_center: float = 0.30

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

    def score_candidate(self, g, object_center=None, object_scale=None):
        """单臂二次型加权评分，越小越好。

        J = w_view * (1 - a_z)^2
          + w_score * (1 - score)^2
          + w_center * (d / d0)^2

        a_z: HGGD 接近轴在相机光学系 +z 的分量；
        d0: 物体尺度，当前取点云包围盒对角线的一半；
        d : 抓取中心到物体几何中心的距离。
        """
        cfg = self.cfg
        R = np.asarray(g.get("rotation", np.eye(3)), float)
        a_z = float(np.clip(R[2, 0], -1.0, 1.0))
        # 相机 +z 进入场景；接近轴越接近 +z，view 代价越小。
        j_view = (1.0 - max(0.0, a_z)) ** 2

        score = float(np.clip(g.get("score", 0.0), 0.0, 1.0))
        j_score = (1.0 - score) ** 2

        if object_center is not None and object_scale is not None and object_scale > 1e-6:
            c = np.asarray(g.get("translation", [0, 0, 0]), float)
            d = float(np.linalg.norm(c - np.asarray(object_center, float)))
            j_center = min(1.0, d / float(object_scale)) ** 2
        else:
            j_center = 0.0

        cost = (cfg.w_view * j_view +
                cfg.w_score * j_score +
                cfg.w_center * j_center)
        return float(cost), {
            "j_view": j_view, "j_score": j_score, "j_center": j_center,
            "a_z": a_z, "score": score,
        }

    def select_grasp(self, grasps, object_center=None,
                     object_scale=None) -> SingleArmResult:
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
        scored = []
        for g in grasps:
            cost, parts = self.score_candidate(g, object_center, object_scale)
            scored.append((cost, g, parts))
        scored.sort(key=lambda x: x[0])
        candidates = [g for _, g, _ in scored]
        score_parts = {id(g): p for _, g, p in scored}
        pre = []
        n_z = n_width = n_roi = n_bad_rot = 0
        for idx, g in enumerate(candidates):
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
            parts = score_parts.get(id(g), {})
            j_total = (self.cfg.w_view * parts.get("j_view", 0.0) +
                       self.cfg.w_score * parts.get("j_score", 0.0) +
                       self.cfg.w_center * parts.get("j_center", 0.0))
            tag = "[%02d J=%.3f score=%.3f width=%.4f z=%.3f]" % (
                idx, j_total, score, width, z)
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
            pre.append((idx, score, width, p_cam, R_cam, tag))

        if not pre:
            msg = ("相机侧预筛后没有候选: input=%d, z<=%.3f=%d, "
                   "width>%.3f=%d, ROI=%d, rot=%d"
                   % (len(candidates), cfg.z_min, n_z, cfg.width_max,
                      n_width, n_roi, n_bad_rot))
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
        for idx, score, width, p_cam, R_cam, tag in pre:
            # 1) 变到臂基系，并应用 HGGD -> Piper 工具系的 Ry(+90)
            R_tool = R_bc @ R_cam @ TOOL_FIXUP.as_matrix()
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

            # 3) 接近轴左右：近竖直顶抓时 a0/a1 很小，跳过左右检查
            h = float(np.hypot(a0, a1))
            if h >= cfg.horizontal_min:
                if a0 <= 0.0:
                    rospy.loginfo("%s reject: a0=%.3f <=0", tag, a0)
                    continue
                yaw_deg = float(np.degrees(np.arctan2(a1, a0)))
                if abs(yaw_deg) > cfg.yaw_max_deg:
                    rospy.loginfo("%s reject: yaw=%.1f > %.1f",
                                  tag, yaw_deg, cfg.yaw_max_deg)
                    continue
            else:
                yaw_deg = 0.0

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
            parts = score_parts.get(id(g), {})
            cost = (self.cfg.w_view * parts.get("j_view", 0.0) +
                    self.cfg.w_score * parts.get("j_score", 0.0) +
                    self.cfg.w_center * parts.get("j_center", 0.0))
            rospy.loginfo("%s SELECT: p=[%.3f,%.3f,%.3f] a=[%.3f,%.3f,%.3f] "
                          "J=%.3f (view=%.3f score=%.3f center=%.3f)",
                          tag, p[0], p[1], p[2], a0, a1, a2, cost,
                          parts.get("j_view", 0), parts.get("j_score", 0),
                          parts.get("j_center", 0))
            return SingleArmResult(True, pose, width, score, idx, "ok")

        return SingleArmResult(False, None, 0.0, 0.0, -1,
                               "没有候选通过筛选")


def select_single_grasp(candidates, cfg: SingleArmFilterConfig,
                        cam_frame: str, arm_base_frame: str, tf_buffer,
                        cam_K: Optional[np.ndarray],
                        cam_width: int, cam_height: int,
                        object_center=None, object_scale=None) -> SingleArmResult:
    """object_serv 调用的单臂筛选入口；和 pair_object_candidates 对称。"""
    selector = SingleArmFilter(cfg, cam_frame, arm_base_frame, tf_buffer,
                               cam_K, cam_width, cam_height)
    return selector.select_grasp(candidates, object_center=object_center,
                                 object_scale=object_scale)
