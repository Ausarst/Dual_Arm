#!/usr/bin/env python3
"""ROS 相机节点：订阅 RGB-D + 物体 ID mask，触发后跑 HGGD 物体级推理。

和离线 `demo_objects.py` 的区别：这里直接接相机话题，不需要先存图片。

话题（假设相机 ns=arm1_cam）：
  订阅:
    /{cam_ns}/color/image_raw                 sensor_msgs/Image (bgr8)
    /{cam_ns}/aligned_depth_to_color/image_raw sensor_msgs/Image (16UC1, mm)
    /{cam_ns}/color/camera_info               sensor_msgs/CameraInfo
    /{cam_ns}/object_id_mask                  sensor_msgs/Image (mono16/mono8)
        0=背景，1..N=物体 id；由 YOLO+SAM2 前端发布
    /{cam_ns}/object_labels                   std_msgs/String, optional
        JSON: {"1":"cup","2":"box"}
  服务:
    /{cam_ns}/trigger_object_inference        piper/TriggerObject
        request:  arm_mode ("single"/"dual"), label, id
        response: success, message, result_json
        单行调用示例（不用换行）:
          rosservice call /arm1_cam/trigger_object_inference \
            "{arm_mode: 'single', label: 'cup', id: 1}"
  发布:
    /{cam_ns}/object_grasps_raw               std_msgs/String (JSON)
    /{cam_ns}/hggd_pose_raw                    std_msgs/String (JSON，给执行脚本)

启动:
  rosrun piper object_serv.py _cam_ns:=arm1_cam \
      _checkpoint:=/home/.../HGGD_realsense_checkpoint

注意:
- 需要 CUDA；HGGDObjectPipeline 会加载 AnchorGraspNet/PointMultiGraspNet。
- 物体级 6D 推理在服务回调里同步执行，单帧约数百 ms~数秒；
  正式用建议放到独立线程/队列。
- single 模式：HGGD 全图候选 -> single_arm_filter.select_single_grasp。
- dual 模式：HGGD 左右候选 -> object_pairing.pair_object_candidates + QP。
- 这里只做筛选/发布，不直接发运动指令。
"""

import json
import os
import struct
import threading
import time

import cv2
import numpy as np
import rospy
import tf2_ros
from scipy.spatial.transform import Rotation as SR
from cv_bridge import CvBridge
from geometry_msgs.msg import Point
from sensor_msgs import point_cloud2
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import ColorRGBA, Header, String
from std_srvs.srv import Trigger, TriggerResponse
from visualization_msgs.msg import Marker, MarkerArray

# 自定义服务：TriggerObject.srv
#   string arm_mode, string label, int32 id
#   ---
#   bool success, string message, string result_json
from piper.srv import TriggerObject, TriggerObjectResponse

from object_pairing import pair_object_candidates
from object_pipeline import (HGGDObjectPipeline, ObjectMask,
                             ObjectPipelineConfig)
from single_arm_filter import (TOOL_FIXUP, SingleArmFilterConfig,
                               format_config_table, select_single_grasp)


def points_from_mask(depth, K, mask):
    v, u = np.nonzero(mask)
    if len(u) == 0:
        return np.zeros((0, 3))
    z = depth[v, u].astype(np.float32) / 1000.0
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], axis=1)


def make_cloud(points, colors, frame_id, stamp):
    """points N×3, colors N×3 (0..255) -> PointCloud2 with rgb field."""
    fields = [PointField("x", 0, PointField.FLOAT32, 1),
              PointField("y", 4, PointField.FLOAT32, 1),
              PointField("z", 8, PointField.FLOAT32, 1),
              PointField("rgb", 12, PointField.FLOAT32, 1)]
    data = []
    for p, c in zip(points, colors):
        r, g, b = [int(max(0, min(255, v))) for v in c]
        rgb = struct.unpack("f", struct.pack("I", (r << 16) | (g << 8) | b))[0]
        data.append((float(p[0]), float(p[1]), float(p[2]), rgb))
    header = Header()
    header.stamp = stamp
    header.frame_id = frame_id
    return point_cloud2.create_cloud(header, fields, data)


def _marker_T(rot, trans):
    T = np.eye(4)
    T[:3, :3] = np.asarray(rot, float)
    T[:3, 3] = np.asarray(trans, float)
    return T


def _body_sign(a, center, object_com, approach_sign=0.0):
    if float(approach_sign) != 0.0:
        return 1.0 if float(approach_sign) > 0 else -1.0
    if object_com is None:
        return -1.0
    outward = center - np.asarray(object_com, float)
    n = np.linalg.norm(outward)
    if n < 1e-6:
        return -1.0
    return 1.0 if float(np.dot(a, outward / n)) >= 0 else -1.0


def make_markers(candidates, frame_id, stamp, max_per_side=40, object_coms=None,
                 approach_sign=0.0):
    """全部候选的夹爪线框 + 接近轴箭头 + 文本。"""
    arr = MarkerArray()
    for i, c in enumerate(candidates[:max_per_side * 2]):
        side = c.get("side", "left")
        if side == "left":
            color = ColorRGBA(0.1, 0.3, 1.0, 0.9)       # 左蓝
        elif side == "right":
            color = ColorRGBA(1.0, 0.25, 0.1, 0.9)      # 右红
        else:
            color = ColorRGBA(1.0, 0.55, 0.0, 0.9)      # single/all 橙
        T = _marker_T(c["rotation"], c["translation"])
        a = T[:3, 0]
        b = T[:3, 1]
        w = float(c.get("width", 0.06))
        center = T[:3, 3]
        sign = _body_sign(a, center,
                          (object_coms or {}).get(int(c.get("object_id", -1))),
                          approach_sign)
        back = center + sign * a * 0.06
        arrow_end = center - sign * a * 0.08
        pts = [
            center + b * w / 2, back + b * w / 2,
            center - b * w / 2, back - b * w / 2,
            center + b * w / 2, center - b * w / 2,
            center, arrow_end,
        ]
        m = Marker()
        m.header.stamp = stamp
        m.header.frame_id = frame_id
        m.ns = "grasp_%s" % side
        m.id = i
        m.type = Marker.LINE_LIST
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x = 0.004
        m.color = color
        m.points = [Point(*q) for q in pts]
        arr.markers.append(m)

        t = Marker()
        t.header = m.header
        t.ns = "label_%s" % side
        t.id = i
        t.type = Marker.TEXT_VIEW_FACING
        t.action = Marker.ADD
        t.pose.position.x = float(center[0])
        t.pose.position.y = float(center[1])
        t.pose.position.z = float(center[2] + 0.03)
        t.pose.orientation.w = 1.0
        t.scale.z = 0.012
        t.color = color
        t.text = "%s %.2f" % (side, float(c.get("score", 0.0)))
        arr.markers.append(t)
    return arr


def make_pair_markers(pairs, frame_id, stamp, object_coms=None, approach_sign=0.0):
    """成功配对用绿色 MarkerArray 单独发一个话题。"""
    arr = MarkerArray()
    if not pairs:
        clear = Marker()
        clear.header.stamp = stamp
        clear.header.frame_id = frame_id
        clear.action = Marker.DELETEALL
        clear.pose.orientation.w = 1.0
        arr.markers.append(clear)
        return arr

    for k, p in enumerate(pairs):
        oid = int(p.get("object_id", -1))
        com = object_coms.get(oid) if object_coms else None
        for j, g in enumerate(p.get("grasps", [])):
            T = _marker_T(g["rotation"], g["translation"])
            a = T[:3, 0]
            b = T[:3, 1]
            center = T[:3, 3]
            w = float(g.get("width", 0.06))
            sign = _body_sign(a, center, com, approach_sign)
            back = center + sign * a * 0.06
            arrow_end = center - sign * a * 0.08
            pts = [
                center + b * w / 2, back + b * w / 2,
                center - b * w / 2, back - b * w / 2,
                center + b * w / 2, center - b * w / 2,
                center, arrow_end,
            ]
            m = Marker()
            m.header.stamp = stamp
            m.header.frame_id = frame_id
            m.ns = "pair_%d_arm%d" % (k, j + 1)
            m.id = k * 2 + j
            m.type = Marker.LINE_LIST
            m.action = Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x = 0.007
            m.color = ColorRGBA(0.1, 1.0, 0.2, 1.0)
            m.points = [Point(*q) for q in pts]
            arr.markers.append(m)

            t = Marker()
            t.header = m.header
            t.ns = "pair_label_%d" % k
            t.id = 1000 + k * 2 + j
            t.type = Marker.TEXT_VIEW_FACING
            t.action = Marker.ADD
            t.pose.position.x = float(center[0])
            t.pose.position.y = float(center[1])
            t.pose.position.z = float(center[2] + 0.04)
            t.pose.orientation.w = 1.0
            t.scale.z = 0.014
            t.color = ColorRGBA(0.1, 1.0, 0.2, 1.0)
            t.text = "PAIR %d arm%d score=%.3f" % (
                k + 1, j + 1, float(p.get("score", 0.0)))
            arr.markers.append(t)

        contacts = np.asarray(p.get("contacts", []), float).reshape(-1, 3)
        if len(contacts):
            c = Marker()
            c.header.stamp = stamp
            c.header.frame_id = frame_id
            c.ns = "pair_contacts_%d" % k
            c.id = 2000 + k
            c.type = Marker.SPHERE_LIST
            c.action = Marker.ADD
            c.pose.orientation.w = 1.0
            c.scale.x = c.scale.y = c.scale.z = 0.012
            c.color = ColorRGBA(1.0, 1.0, 0.0, 1.0)
            c.points = [Point(*q) for q in contacts]
            arr.markers.append(c)
    return arr


class ObjectServ:
    def __init__(self):
        self.cam_ns = rospy.get_param("~cam_ns", "arm1_cam")
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.rgb = None
        self.depth = None
        self.K = None
        self.id_mask = None
        self.labels = {}
        self.stamp = None
        self.depth_stamp = None
        self.mask_stamp = None
        self.cam_width = 0
        self.cam_height = 0
        self.cam_frame = rospy.get_param(
            "~cam_frame", "%s_color_optical_frame" % self.cam_ns)
        self.arm_base_frame = rospy.get_param(
            "~arm_base_frame", "arm1/arm_base")
        # TF：单臂筛选里要把相机系位姿变到臂基系
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        self.debug = bool(rospy.get_param("~debug", True))
        self._last_debug_fn = None
        self.debug_dir = rospy.get_param("~debug_dir", "/tmp/object_debug")
        self.marker_approach_sign = float(rospy.get_param("~marker_approach_sign", 0.0))
        self.max_surface_dist = float(rospy.get_param("~max_surface_dist", 0.03))
        self.contact_mode = str(rospy.get_param("~contact_mode", "face")).lower()
        self.finger_length = float(rospy.get_param("~finger_length", 0.07))
        self.finger_height = float(rospy.get_param("~finger_height", 0.02))
        self.finger_back = float(rospy.get_param("~finger_back", 0.0))
        self.pair_display_topk = int(rospy.get_param("~pair_display_topk", 1))
        self.max_approach_angle_deg = float(rospy.get_param("~max_approach_angle_deg", 180.0))
        self.max_axis_angle_deg = float(rospy.get_param("~max_axis_angle_deg", 180.0))
        self.show_candidates = bool(rospy.get_param("~show_candidates", False))
        # 目标选择流程里不做自动分割/超时；用户看图后再调用本服务。
        self.auto_vision = bool(rospy.get_param("~auto_vision", False))
        self.rgb_order = str(rospy.get_param("~rgb_order", "bgr")).lower()
        self.vision_srv_name = "/%s/trigger_vision" % self.cam_ns

        cfg = ObjectPipelineConfig(
            checkpoint_path=rospy.get_param("~checkpoint"),
            center_num=int(rospy.get_param("~center_num", 64)),
            local_k=int(rospy.get_param("~local_k", 10)),
            grid_size=int(rospy.get_param("~grid_size", 2)),
            grasp_nms=int(rospy.get_param("~grasp_nms", 6)),
            min_object_pixels=int(rospy.get_param("~min_object_pixels", 200)),
            min_points=int(rospy.get_param("~min_points", 32)),
            single_center_mode=str(rospy.get_param("~single_center_mode", "heatmap")),
            grid_center_max=int(rospy.get_param("~grid_center_max", 256)),
            heatmap_thres=float(rospy.get_param("~heatmap_thres", 0.001)),
            local_thres=float(rospy.get_param("~local_thres", 0.001)),
            device=rospy.get_param("~device", "cuda"),
        )
        rospy.loginfo("loading HGGD object pipeline...")
        self.pipe = HGGDObjectPipeline(cfg)
        rospy.loginfo("HGGD object pipeline loaded")

        # 单臂筛选参数：从 hggd_endpose_dual_arm.py 搬过来的同一组参数。
        self.single_cfg = SingleArmFilterConfig(
            filter_only=bool(rospy.get_param("~filter_only", True)),
            use_ik=bool(rospy.get_param("~use_ik", True)),
            ik_max_candidates=int(rospy.get_param("~ik_max_candidates", 3)),
            roi_left=float(rospy.get_param("~roi_left", 0.25)),
            roi_right=float(rospy.get_param("~roi_right", 0.25)),
            roi_top=float(rospy.get_param("~roi_top", 0.02)),
            roi_bottom=float(rospy.get_param("~roi_bottom", 0.02)),
            width_max=float(rospy.get_param("~width_max", 0.07)),
            z_min=float(rospy.get_param("~z_min", 0.05)),
            body_clearance=float(rospy.get_param("~body_clearance", 0.10)),
            link5_clearance=float(rospy.get_param("~link5_clearance", 0.03)),
            table_z=float(rospy.get_param("~table_z", 0.0)),
            L_body=float(rospy.get_param("~L_body", 0.2268)),
            yaw_max_deg=float(rospy.get_param("~yaw_max_deg", 80.0)),
            horizontal_min=float(rospy.get_param("~horizontal_min", 0.20)),
            relay_backdist=float(rospy.get_param("~relay_backdist", 0.15)),
            w_view=float(rospy.get_param("~w_view", 0.30)),
            w_score=float(rospy.get_param("~w_score", 0.25)),
            w_center=float(rospy.get_param("~w_center", 0.15)),
            w_normal=float(rospy.get_param("~w_normal", 0.25)),
            w_parallel=float(rospy.get_param("~w_parallel", 0.05)),
            finger_length=float(rospy.get_param("~finger_length", 0.07)),
            finger_height=float(rospy.get_param("~finger_height", 0.02)),
            contact_max_snap=float(rospy.get_param("~max_surface_dist", 0.02)),
            sep_min=float(rospy.get_param("~sep_min", 0.02)),
            normal_k=int(rospy.get_param("~normal_k", 20)),
            debug_all_candidates=bool(rospy.get_param("~debug_all_candidates", False)),
            ws_r_min=float(rospy.get_param("~ws_r_min", 0.10)),
            ws_r_max=float(rospy.get_param("~ws_r_max", 0.60)),
            ws_z_min=float(rospy.get_param("~ws_z_min", 0.00)),
            ws_z_max=float(rospy.get_param("~ws_z_max", 0.50)),
        )
        print(format_config_table(self.single_cfg))

        self.pub = rospy.Publisher("/%s/object_grasps_raw" % self.cam_ns,
                                   String, queue_size=1)
        # 执行脚本订阅这个话题；object_serv 已经把筛选做完。
        self.hggd_pub = rospy.Publisher("/%s/hggd_pose_raw" % self.cam_ns,
                                        String, queue_size=1)
        self.cloud_pub = rospy.Publisher("/%s/object_debug/points" % self.cam_ns,
                                         PointCloud2, queue_size=1, latch=True)
        self.marker_pub = rospy.Publisher("/%s/object_debug/grasps" % self.cam_ns,
                                          MarkerArray, queue_size=1, latch=True)
        self.pair_pub = rospy.Publisher("/%s/object_debug/pairs" % self.cam_ns,
                                        MarkerArray, queue_size=1, latch=True)
        rospy.Subscriber("/%s/color/image_raw" % self.cam_ns, Image,
                         self.rgb_cb, queue_size=1, buff_size=2**24)
        rospy.Subscriber("/%s/aligned_depth_to_color/image_raw" % self.cam_ns,
                         Image, self.depth_cb, queue_size=1, buff_size=2**24)
        rospy.Subscriber("/%s/color/camera_info" % self.cam_ns, CameraInfo,
                         self.info_cb, queue_size=1)
        rospy.Subscriber("/%s/object_id_mask" % self.cam_ns, Image,
                         self.mask_cb, queue_size=1, buff_size=2**24)
        rospy.Subscriber("/%s/object_labels" % self.cam_ns, String,
                         self.labels_cb, queue_size=1)
        rospy.Service("/%s/trigger_object_inference" % self.cam_ns,
                      TriggerObject, self.handle)

    def rgb_cb(self, msg):
        with self.lock:
            self.rgb = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            self.stamp = msg.header.stamp
            self.rgb_stamp = msg.header.stamp

    def depth_cb(self, msg):
        with self.lock:
            self.depth = self.bridge.imgmsg_to_cv2(msg, "passthrough")
            self.depth_stamp = msg.header.stamp

    def info_cb(self, msg):
        with self.lock:
            self.K = np.array(msg.K, dtype=float).reshape(3, 3)
            self.cam_width = int(msg.width)
            self.cam_height = int(msg.height)

    def mask_cb(self, msg):
        with self.lock:
            self.id_mask = self.bridge.imgmsg_to_cv2(msg, "passthrough")
            self.mask_stamp = msg.header.stamp

    def labels_cb(self, msg):
        try:
            self.labels = json.loads(msg.data)
        except Exception:
            self.labels = {}

    def _ready(self):
        return (self.rgb is not None and self.depth is not None and
                self.K is not None and self.id_mask is not None)

    def _mask_age(self):
        with self.lock:
            if self.mask_stamp is None:
                return 1e9
            return (rospy.Time.now() - self.mask_stamp).to_sec()

    def _refresh_mask_if_stale(self):
        max_age = float(rospy.get_param("~max_mask_age", 0.0))
        if max_age <= 0:
            return True, ""
        age = self._mask_age()
        if age <= max_age:
            return True, ""
        if not self.auto_vision:
            return False, ("stale object mask: %.2fs > %.2fs; call trigger_vision first"
                           % (age, max_age))

        rospy.loginfo("mask age %.2fs > %.2fs, calling %s ...",
                      age, max_age, self.vision_srv_name)
        try:
            rospy.wait_for_service(self.vision_srv_name, timeout=3.0)
            resp = rospy.ServiceProxy(self.vision_srv_name, Trigger)()
        except Exception as exc:
            return False, "trigger_vision failed: %s" % exc
        if not resp.success:
            return False, "trigger_vision rejected: %s" % resp.message

        # 等 mask_cb 收到新 stamp；最多等 15s（SAM 可能较慢）
        old_stamp = self.mask_stamp
        deadline = time.time() + 15.0
        while time.time() < deadline:
            with self.lock:
                st = self.mask_stamp
            if st is not None and st != old_stamp and (rospy.Time.now() - st).to_sec() <= max_age:
                rospy.loginfo("mask refreshed, age %.2fs", (rospy.Time.now() - st).to_sec())
                return True, ""
            rospy.sleep(0.05)
        return False, "trigger_vision returned but no fresh mask within 15s"

    def handle(self, req):
        ok, msg = self._refresh_mask_if_stale()
        if not ok:
            return TriggerObjectResponse(False, msg, "")
        with self.lock:
            if not self._ready():
                return TriggerObjectResponse(False, "no rgb/depth/K/mask yet", "")
            rgb = self.rgb.copy()
            depth = self.depth.copy()
            K = self.K.copy()
            id_mask = self.id_mask.copy()
            labels = dict(self.labels)
            now = rospy.Time.now()
            ages = []
            for name, st in (("rgb", getattr(self, "rgb_stamp", None)),
                             ("depth", self.depth_stamp), ("mask", self.mask_stamp)):
                ages.append("%s=%.3fs" % (name, (now - st).to_sec() if st else -1))
            rospy.loginfo("frame ages: %s", " ".join(ages))
            max_mask_age = float(rospy.get_param("~max_mask_age", 0.0))
            if max_mask_age > 0 and self.mask_stamp is not None:
                mask_age = (now - self.mask_stamp).to_sec()
                if mask_age > max_mask_age:
                    return TriggerObjectResponse(
                        False, "stale object mask: %.2fs > %.2fs"
                        % (mask_age, max_mask_age), "")
        try:
            # HGGD 的颜色顺序需要用实验确认：bgr 对应 demo_serv 的 cv_bridge，
            # rgb 对应 demo.py 的 PIL。用 ~rgb_order 切换，不要靠猜。
            if self.rgb_order == "rgb":
                rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            elif self.rgb_order == "bgr":
                pass
            else:
                return TriggerObjectResponse(False, "~rgb_order must be bgr or rgb", "")
            rospy.loginfo("rgb_order=%s", self.rgb_order)
            if depth.ndim == 3:
                depth = depth[..., 0]
            if id_mask.shape[:2] != depth.shape[:2]:
                id_mask = cv2.resize(id_mask, (depth.shape[1], depth.shape[0]),
                                     interpolation=cv2.INTER_NEAREST)

            objects = []
            for oid in np.unique(id_mask):
                oid = int(oid)
                if oid <= 0:
                    continue
                mask = (id_mask == oid)
                if int(mask.sum()) < 20:
                    continue
                objects.append(ObjectMask(
                    object_id=oid, mask=mask,
                    class_name=str(labels.get(str(oid), "object"))))
            if not objects:
                return TriggerObjectResponse(False, "no object in id mask", "")

            # ---------- 按 label / id 过滤目标 ----------
            arm_mode = str(getattr(req, "arm_mode", "single") or "single").lower()
            if arm_mode not in ("single", "dual"):
                return TriggerObjectResponse(False, "arm_mode must be single/dual", "")
            label_filter = str(getattr(req, "label", "") or "").strip()
            oid_filter = int(getattr(req, "id", 0) or 0)

            if oid_filter > 0:
                target_objs = [o for o in objects if int(o.object_id) == oid_filter]
                if label_filter:
                    target_objs = [o for o in target_objs
                                   if str(o.class_name) == label_filter]
            elif label_filter:
                target_objs = [o for o in objects
                               if str(o.class_name) == label_filter]
            else:
                return TriggerObjectResponse(
                    False, "must provide label and/or id", "")

            if not target_objs:
                return TriggerObjectResponse(
                    False, "target not found: label=%r id=%d" % (label_filter, oid_filter), "")
            if len(target_objs) > 1:
                return TriggerObjectResponse(
                    False, "ambiguous target: %d objects match label=%r; specify id"
                    % (len(target_objs), label_filter), "")
            objects = target_objs
            rospy.loginfo("target: id=%d class=%s arm_mode=%s",
                          objects[0].object_id, objects[0].class_name, arm_mode)

            # 单臂走全图；双臂保留左右切分。
            result = self.pipe.infer(rgb, depth, K, objects, arm_mode=arm_mode)
            rospy.loginfo("candidates per object: %s",
                          [(o.get("object_id"), o.get("num_candidates"), o.get("skipped"))
                           for o in result.get("objects", [])])
            pairs = []
            by_obj = {}
            for c in result["candidates"]:
                by_obj.setdefault(int(c["object_id"]), []).append(c)
            gravity = rospy.get_param("~gravity", [0.0, 9.81, 0.0])
            mass = float(rospy.get_param("~mass", 1.0))
            mu = float(rospy.get_param("~mu", 0.5))

            debug_points, debug_colors = [], []
            object_coms = {}
            target_points = None
            pair_stats = []
            all_pair_debug = []
            for obj in objects:
                cs = by_obj.get(int(obj.object_id), [])
                left = [c for c in cs if c["side"] == "left"]
                right = [c for c in cs if c["side"] == "right"]
                pts = points_from_mask(depth, K, obj.mask)
                if len(pts):
                    object_coms[int(obj.object_id)] = pts.mean(axis=0)
                    target_points = pts.copy()
                depth_valid = int(np.count_nonzero(depth[obj.mask]))
                rospy.loginfo("obj %d: mask_px=%d depth_valid=%d pts=%d",
                              obj.object_id, int(obj.mask.sum()), depth_valid, len(pts))
                if len(pts) < 20:
                    rospy.logwarn("obj %d: too few valid depth points at mask", obj.object_id)
                    continue

                # 左右点云：按物体 mask 的 u 中心分色（左蓝右红）
                ys, xs = np.nonzero(obj.mask)
                uc = float(xs.mean()) if len(xs) else (depth.shape[1] / 2.0)
                v = np.nonzero(obj.mask)[0]
                u = np.nonzero(obj.mask)[1]
                if len(pts) > 20000:
                    idx = np.random.choice(len(pts), 20000, replace=False)
                    dbg_pts = pts[idx]
                    dbg_u = u[idx]
                else:
                    dbg_pts = pts
                    dbg_u = u
                left_mask = dbg_u < uc
                col = np.zeros((len(dbg_pts), 3), dtype=np.uint8)
                col[left_mask] = (30, 80, 255)    # RGB: 蓝
                col[~left_mask] = (255, 70, 30)   # RGB: 红
                debug_points.append(dbg_pts)
                debug_colors.append(col)

                # 数值检查：候选翻译是否落在物体点云附近
                for c in cs:
                    if len(pts):
                        tr = np.asarray(c["translation"], float)
                        dmin = float(np.min(np.linalg.norm(pts - tr[None, :], axis=1)))
                        R = np.asarray(c["rotation"], float)
                        a = R[:, 0]
                        outward = tr - pts.mean(axis=0)
                        outward = outward / (np.linalg.norm(outward) + 1e-9)
                        rospy.loginfo("obj %d side=%s candidate=%s width=%.3f nearest=%.3f a=%s a_z=%.3f a_dot_out=%.3f",
                                      obj.object_id, c.get("side"), np.round(tr, 3),
                                      float(c.get("width", 0.0)), dmin,
                                      np.round(a, 3), float(a[2]), float(np.dot(a, outward)))

                if arm_mode == "single":
                    # 单臂不走配对/QP；候选交给 select_single_grasp。
                    continue
                if not left or not right:
                    rospy.logwarn("obj %d: left=%d right=%d, skip pairing",
                                  obj.object_id, len(left), len(right))
                    continue
                # 双臂配对 + QP 打分入口：
                #   _pair_geometry_ok -> _build_contacts -> solve_force_closure -> _score_pair
                # 真正的 QP 在 bimanual/force_closure.py，打分在 bimanual/pairing.py。
                ps, stats, pair_debug = pair_object_candidates(
                    left, right, pts, mass=mass, mu=mu,
                    gravity=tuple(gravity), max_pairs=3,
                    max_surface_dist=self.max_surface_dist,
                    contact_mode=self.contact_mode,
                    finger_length=self.finger_length,
                    finger_height=self.finger_height,
                    finger_back=self.finger_back,
                    max_approach_angle_deg=self.max_approach_angle_deg,
                    max_axis_angle_deg=self.max_axis_angle_deg,
                    return_stats=True, return_debug=True)
                for d in pair_debug:
                    d["object_id"] = int(obj.object_id)
                all_pair_debug.extend(pair_debug)
                stats["object_id"] = int(obj.object_id)
                pair_stats.append(stats)
                rospy.loginfo("obj %d: left=%d right=%d geom=%d contacts=%d fc=%d pairs=%d "
                              "surface[min/max/mean]=%s/%s/%s",
                              obj.object_id, stats["left"], stats["right"],
                              stats["geometry_ok"], stats["contacts_ok"],
                              stats["force_closure_ok"], stats["pairs"],
                              stats.get("surface_dist_min"), stats.get("surface_dist_max"),
                              stats.get("surface_dist_mean"))
                for p in ps:
                    d = p.to_dict()
                    d["object_id"] = int(obj.object_id)
                    d["class_name"] = obj.class_name
                    pairs.append(d)

            if self.debug:
                all_pts = np.vstack(debug_points) if debug_points else np.zeros((0, 3))
                all_col = np.vstack(debug_colors) if debug_colors else np.zeros((0, 3))
                stamp = self.stamp if self.stamp is not None else rospy.Time.now()
                frame = "%s_color_optical_frame" % self.cam_ns
                cloud = make_cloud(all_pts, all_col, frame, stamp)
                self.cloud_pub.publish(cloud)
                if self.show_candidates:
                    # 全部候选夹爪：单臂 side=all 用橙色，左右用蓝/红。
                    markers = make_markers(result["candidates"], frame, stamp,
                                           object_coms=object_coms,
                                           approach_sign=self.marker_approach_sign)
                else:
                    markers = MarkerArray()
                    clear = Marker()
                    clear.header.stamp = stamp
                    clear.header.frame_id = frame
                    clear.action = Marker.DELETEALL
                    clear.pose.orientation.w = 1.0
                    markers.markers.append(clear)
                if not markers.markers:
                    clear = Marker()
                    clear.header.stamp = stamp
                    clear.header.frame_id = frame
                    clear.action = Marker.DELETEALL
                    clear.pose.orientation.w = 1.0
                    markers.markers.append(clear)
                self.marker_pub.publish(markers)

                shown = pairs[:max(0, self.pair_display_topk)]
                # 只把 top-k 成功对画成绿色；make_pair_markers 内部会清空旧标记。
                pair_markers = make_pair_markers(
                    shown, frame, stamp, object_coms=object_coms,
                    approach_sign=self.marker_approach_sign)
                self.pair_pub.publish(pair_markers)
                rospy.loginfo("debug publish: points=%d candidates=%d pairs=%d shown_pairs=%d frame=%s",
                              len(all_pts), len(result["candidates"]), len(pairs),
                              len(shown), frame)
                try:
                    os.makedirs(self.debug_dir, exist_ok=True)
                    fn = os.path.join(self.debug_dir,
                                      "debug_%d.npz" % int(time.time() * 1000))
                    np.savez_compressed(
                        fn, points=all_pts, colors=all_col,
                        candidates=json.dumps(result["candidates"]),
                        pairs=json.dumps(pairs),
                        all_pairs=json.dumps(all_pair_debug))
                    self._last_debug_fn = fn
                    rospy.loginfo("debug saved: %s", fn)
                except Exception as exc:
                    rospy.logwarn("debug save failed: %s", exc)

            target_info = {
                "id": int(objects[0].object_id),
                "class_name": str(objects[0].class_name),
            }
            # ================= 筛选入口 =================
            # 单臂：select_single_grasp，和双臂的 pair_object_candidates 对称。
            # 双臂：pair_object_candidates 内部完成 OBB/接触点/力闭合 QP/打分。
            if arm_mode == "single":
                # 单臂：调用和 pair_object_candidates 对称的 select_single_grasp。
                # d0 = 0.5 * 物体包围盒对角线；只用它归一化中心距离。
                if target_points is None or len(target_points) < 10:
                    return TriggerObjectResponse(False, "target points too few", "")

                # 单臂评分用的物体中心：不要用可见点云均值/AABB，
                # 点云在桌面、遮挡、边缘处分布很不均匀。
                # 这里用 mask 的 2D 质心 + mask 内有效深度的平均值反投影。
                mask_t = objects[0].mask.astype(bool)
                ys, xs = np.nonzero(mask_t)
                if len(xs) == 0:
                    return TriggerObjectResponse(False, "empty target mask", "")
                u_c = float(xs.mean())
                v_c = float(ys.mean())
                valid_d = depth[mask_t]
                valid_d = valid_d[valid_d > 0]
                if len(valid_d) == 0:
                    return TriggerObjectResponse(False, "no valid target depth", "")
                z_c = float(valid_d.mean()) / 1000.0
                fx, fy = float(K[0, 0]), float(K[1, 1])
                cx, cy = float(K[0, 2]), float(K[1, 2])
                object_center = np.array([
                    (u_c - cx) * z_c / fx,
                    (v_c - cy) * z_c / fy,
                    z_c,
                ])
                # d0 用 mask 2D bbox 在平均深度处反投影的对角线/2，
                # 避免点云飞点把 d0 放大。
                u_min, u_max = float(xs.min()), float(xs.max())
                v_min, v_max = float(ys.min()), float(ys.max())
                w_obj = (u_max - u_min) * z_c / fx
                h_obj = (v_max - v_min) * z_c / fy
                d0 = max(0.5 * float(np.hypot(w_obj, h_obj)), 0.01)
                rospy.loginfo(
                    "single score: mask_uv=(%.1f,%.1f) z=%.3f center=%s d0=%.3f",
                    u_c, v_c, z_c, np.round(object_center, 3), d0)
                single = select_single_grasp(
                    result["candidates"], self.single_cfg,
                    cam_frame=self.cam_frame,
                    arm_base_frame=self.arm_base_frame,
                    tf_buffer=self.tf_buffer,
                    cam_K=K, cam_width=self.cam_width,
                    cam_height=self.cam_height,
                    object_center=object_center,
                    object_scale=d0,
                    object_points=target_points)
                if not single.ok:
                    return TriggerObjectResponse(False, single.message, "")
                p = single.pose.pose
                selected = {
                    "frame_id": single.pose.header.frame_id,
                    "position": [p.position.x, p.position.y, p.position.z],
                    "orientation": [p.orientation.x, p.orientation.y,
                                    p.orientation.z, p.orientation.w],
                    "width": float(single.width),
                    "score": float(single.score),
                    "index": int(single.index),
                }
                # 把最终选择（臂基系）转回相机系，并还原 HGGD 原始抓取系，
                # 供 Open3D 和相机系点云一起显示。
                try:
                    tr = self.tf_buffer.lookup_transform(
                        self.cam_frame, self.arm_base_frame,
                        rospy.Time(0), rospy.Duration(0.5))
                    q = tr.transform.rotation
                    R_cb = SR.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
                    t_cb = np.array([tr.transform.translation.x,
                                     tr.transform.translation.y,
                                     tr.transform.translation.z])
                    q_sel = p.orientation
                    R_tool_base = SR.from_quat([q_sel.x, q_sel.y,
                                                q_sel.z, q_sel.w]).as_matrix()
                    p_base = np.array([p.position.x, p.position.y, p.position.z])
                    p_cam = R_cb @ p_base + t_cb
                    # R_tool_base = R_cb @ R_hggd @ TOOL_FIXUP
                    R_hggd_cam = R_cb @ R_tool_base @ TOOL_FIXUP.as_matrix().T
                    selected_cam = {
                        "translation": p_cam.tolist(),
                        "rotation": R_hggd_cam.tolist(),
                        "width": float(single.width),
                        "score": float(single.score),
                    }
                    if self._last_debug_fn:
                        sel_fn = os.path.splitext(self._last_debug_fn)[0] + "_selected.json"
                        with open(sel_fn, "w") as f:
                            json.dump(selected_cam, f, indent=2)
                        rospy.loginfo("selected debug saved: %s", sel_fn)
                except Exception as exc:
                    rospy.logwarn("selected camera transform failed: %s", exc)
                out = {"camera": self.cam_ns, "arm_mode": "single",
                       "target": target_info, "selected": selected,
                       "candidates": result["candidates"]}
                self.pub.publish(json.dumps(out))
                self.hggd_pub.publish(json.dumps(out))
                return TriggerObjectResponse(
                    True, "single target=%s id=%d score=%.3f" % (
                        target_info["class_name"], target_info["id"],
                        single.score), json.dumps(out))

            # 双臂：保留原来的 pair_object_candidates + QP 路径。
            out = {"camera": self.cam_ns, "arm_mode": "dual",
                   "target": target_info, "objects": result["objects"],
                   "candidates": result["candidates"], "pairs": pairs,
                   "grasps": (pairs[0].get("grasps", []) if pairs else []),
                   "pair_stats": pair_stats}
            self.pub.publish(json.dumps(out))
            self.hggd_pub.publish(json.dumps(out))
            return TriggerObjectResponse(
                True, "dual target=%s id=%d candidates=%d pairs=%d" % (
                    target_info["class_name"], target_info["id"],
                    len(result["candidates"]), len(pairs)), json.dumps(out))
        except Exception as exc:
            rospy.logerr("object inference failed: %s", exc)
            return TriggerObjectResponse(False, str(exc), "")


def main():
    rospy.init_node("hggd_object_inference")
    ObjectServ()
    rospy.loginfo("ready: call /%s/trigger_object_inference" %
                  rospy.get_param("~cam_ns", "arm1_cam"))
    rospy.spin()


if __name__ == "__main__":
    main()
