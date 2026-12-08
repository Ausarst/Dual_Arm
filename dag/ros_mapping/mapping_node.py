#!/usr/bin/env python3
"""RGB-D 多视角建图节点。

流程：
    RGB-D
    -> ORB 特征 + 描述子匹配
    -> 3D-3D RANSAC/Umeyama
    -> T_VO
    -> 帧到模型 ICP
    -> T_ICP
    -> TSDF
    -> 最后 YOLO/SAM2 裁剪物体

注意：
- 第一版假设物体静止；
- 位姿约定 T_w_c：相机 -> 世界；
- VO 输出 T_prev_to_cur：上一帧 -> 当前帧；
- 世界位姿 T_w_cur = T_w_prev @ inv(T_prev_to_cur)。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import rospy
import yaml
from geometry_msgs.msg import PoseStamped
from scipy.spatial.transform import Rotation as R
from sensor_msgs import point_cloud2
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header

from frame_buffer import FrameBuffer
from depth_filter import DepthFilter, DepthFilterConfig
from frame_to_model_icp import FrameToModelICP, ICPConfig
from frame_types import Frame
from object_extract import ObjectSegmenter, crop_model_by_mask
from rgbd_source import BagRGBDSource, SourceConfig, TopicRGBDSource
from tsdf_map import TSDFConfig, TSDFMap
from vo_frontend import VOConfig, VOFrontend


def load_yaml(path):
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def rotation_angle_deg(R: np.ndarray) -> float:
    """旋转矩阵对应的角度，单位度。"""
    R = np.array(R, dtype=np.float64, copy=True)
    return float(np.degrees(np.linalg.norm(
        R.from_matrix(R).as_rotvec())))


def frame_to_camera_points(frame: Frame, stride: int = 2) -> np.ndarray:
    """当前帧深度 -> 当前相机系点云。"""
    depth = np.asarray(frame.depth, dtype=np.float64)
    h, w = depth.shape
    K = np.asarray(frame.K, dtype=np.float64)
    ys, xs = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[ys, xs]
    valid = (z > 0.05) & np.isfinite(z)
    if not valid.any():
        return np.zeros((0, 3))
    u = xs[valid].astype(np.float64)
    v = ys[valid].astype(np.float64)
    z = z[valid]
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], axis=1)


class RGBDMappingNode:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.vo = VOFrontend(VOConfig(**cfg.get("vo", {})))
        self.icp = FrameToModelICP(ICPConfig(**cfg.get("icp", {})))
        self.tsdf = TSDFMap(TSDFConfig(**cfg.get("tsdf", {})))
        self.segmenter = ObjectSegmenter()
        self.depth_filter = DepthFilter(
            DepthFilterConfig(**cfg.get("depth_filter", {})))

        self.prev_frame = None
        self.T_w_prev = np.eye(4)
        self.first_frame = None
        self.first_T_w_c = None
        self.frame_id = 0
        self.trajectory = []

        # 性能参数：TSDF 全图提取很贵，不要每帧做。
        mapping_cfg = cfg.get("mapping", {})
        self.point_stride = int(mapping_cfg.get("point_stride", 4))
        self.model_refresh_n = int(mapping_cfg.get("model_refresh_n", 5))
        self.model_voxel = float(mapping_cfg.get("model_voxel", 0.01))
        self.frames_since_model = 0
        self.model_pcd = None
        self.model_dirty = True

        # 关键帧融合：不是每个成功帧都进 TSDF。
        self.integrate_trans = float(
            mapping_cfg.get("integrate_trans", 0.03))
        self.integrate_rot_deg = float(
            mapping_cfg.get("integrate_rot_deg", 5.0))
        self.last_integrated_T = None

        # 两个独立节奏：VO 跟踪频率和 TSDF 融合频率。
        self.vo_hz = float(mapping_cfg.get("vo_hz", 10.0))
        self.tsdf_hz = float(mapping_cfg.get("tsdf_hz", 1.0))
        self.vo_period = 1.0 / max(self.vo_hz, 1e-3)
        self.tsdf_period = 1.0 / max(self.tsdf_hz, 1e-3)
        self.last_vo_attempt_stamp = None
        self.last_vo_success_stamp = None
        self.last_tsdf_stamp = None
        self.last_vo_failed = False

        # 位姿门控：拒绝明显跳变或低置信度帧。
        gate = cfg.get("pose_gate", {})
        self.max_linear_speed = float(
            gate.get("max_linear_speed", 1.0))
        self.max_angular_speed_deg = float(
            gate.get("max_angular_speed_deg", 180.0))
        self.min_inlier_ratio = float(
            gate.get("min_inlier_ratio", 0.2))
        self.max_icp_rmse = float(
            gate.get("max_icp_rmse", 0.05))

        self.odom_pub = rospy.Publisher(
            "/mapping/odom", PoseStamped, queue_size=10)
        self.cloud_pub = rospy.Publisher(
            "/mapping/points", PointCloud2, queue_size=1, latch=True)

    def _publish_odom(self, T_w_c: np.ndarray, stamp: float):
        msg = PoseStamped()
        msg.header.stamp = rospy.Time.from_sec(stamp)
        msg.header.frame_id = "map"
        msg.pose.position.x = float(T_w_c[0, 3])
        msg.pose.position.y = float(T_w_c[1, 3])
        msg.pose.position.z = float(T_w_c[2, 3])
        # Open3D 返回的 T 可能是只读 numpy view；
        # scipy.from_matrix 在这个版本会要求可写 buffer，所以先 copy。
        R_wc = np.array(T_w_c[:3, :3], dtype=np.float64, copy=True)
        q = R.from_matrix(R_wc).as_quat()
        msg.pose.orientation.x = float(q[0])
        msg.pose.orientation.y = float(q[1])
        msg.pose.orientation.z = float(q[2])
        msg.pose.orientation.w = float(q[3])
        self.odom_pub.publish(msg)

    def _get_model_pcd(self):
        if self.model_pcd is None or self.model_dirty:
            pcd = self.tsdf.extract_point_cloud()
            if len(pcd.points) > 0:
                pcd = pcd.voxel_down_sample(self.model_voxel)
            self.model_pcd = pcd
            self.model_dirty = False
            self.frames_since_model = 0
        return self.model_pcd

    def _publish_cloud(self):
        pcd = self._get_model_pcd()
        pts = np.asarray(pcd.points)
        if len(pts) == 0:
            return
        header = Header()
        header.stamp = rospy.Time.now()
        header.frame_id = "map"
        fields = [
            PointField("x", 0, PointField.FLOAT32, 1),
            PointField("y", 4, PointField.FLOAT32, 1),
            PointField("z", 8, PointField.FLOAT32, 1),
            PointField("rgb", 12, PointField.FLOAT32, 1),
        ]
        colors = np.asarray(pcd.colors)
        if len(colors) == len(pts):
            rgb = (np.clip(colors, 0, 1) * 255).astype(np.uint32)
            rgb = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
        else:
            rgb = np.zeros(len(pts), dtype=np.uint32)
        data = np.zeros(len(pts), dtype=[
            ("x", np.float32), ("y", np.float32),
            ("z", np.float32), ("rgb", np.float32)])
        data["x"], data["y"], data["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
        data["rgb"] = rgb.astype(np.float32)
        msg = point_cloud2.create_cloud(header, fields, data)
        self.cloud_pub.publish(msg)

    def _filter_frame(self, frame: Frame) -> Frame:
        return Frame(
            rgb=frame.rgb,
            depth=self.depth_filter.apply(frame.depth),
            K=frame.K,
            stamp=frame.stamp,
            frame_id=frame.frame_id,
        )

    def process(self, frame: Frame):
        """实时流入口。"""
        return self._process_frame(frame, force=False)

    def _process_frame(self, frame: Frame, force: bool = False):
        frame = self._filter_frame(frame)
        self.frame_id += 1

        if self.prev_frame is None:
            self.first_frame = frame
            self.first_T_w_c = np.eye(4)
            self.tsdf.integrate(frame.rgb, frame.depth, frame.K,
                                self.first_T_w_c)
            self.prev_frame = frame
            self.T_w_prev = self.first_T_w_c.copy()
            self.trajectory.append((frame.stamp, self.T_w_prev.copy()))
            self._publish_odom(self.T_w_prev, frame.stamp)
            self.model_dirty = True
            self.last_integrated_T = self.first_T_w_c.copy()
            self.last_vo_attempt_stamp = frame.stamp
            self.last_vo_success_stamp = frame.stamp
            self.last_tsdf_stamp = frame.stamp
            rospy.loginfo("first frame integrated")
            return True

        # 实时流按 vo_hz 尝试；离线候选选择时 force=True，跳过这个调度。
        if not force and self.last_vo_attempt_stamp is not None:
            since_attempt = frame.stamp - self.last_vo_attempt_stamp
            vo_due = since_attempt >= self.vo_period - 1e-6
            if not vo_due and not self.last_vo_failed:
                return False

        self.last_vo_attempt_stamp = frame.stamp
        vo = self.vo.estimate(self.prev_frame, frame)
        if not vo.ok:
            self.last_vo_failed = True
            rospy.logwarn(
                "VO failed: %s (kp_prev=%d kp_cur=%d raw=%d matches=%d inliers=%d)",
                vo.message, vo.num_kp_prev, vo.num_kp_cur,
                vo.num_raw_matches, vo.num_matches, vo.num_inliers)
            return False

        self.last_vo_failed = False
        self.last_vo_success_stamp = frame.stamp

        # T_prev_to_cur: prev -> cur; 当前帧世界位姿 = T_w_prev @ inv(...)
        T_w_cur_vo = self.T_w_prev @ np.linalg.inv(vo.T_prev_to_cur)
        T_delta = np.linalg.inv(self.T_w_prev) @ T_w_cur_vo
        dt = max(frame.stamp - self.prev_frame.stamp, 1e-3)
        linear_speed = float(np.linalg.norm(T_delta[:3, 3]) / dt)
        angular_speed = rotation_angle_deg(T_delta[:3, :3]) / dt

        if (vo.inlier_ratio < self.min_inlier_ratio or
                linear_speed > self.max_linear_speed or
                angular_speed > self.max_angular_speed_deg):
            rospy.logwarn(
                "reject VO pose: inlier_ratio=%.2f "
                "linear_speed=%.2f m/s angular_speed=%.1f deg/s",
                vo.inlier_ratio, linear_speed, angular_speed)
            return False

        model_pcd = self._get_model_pcd()
        current_points = frame_to_camera_points(
            frame, stride=self.point_stride)
        T_w_cur_icp, fitness, icp_rmse = self.icp.refine(
            current_points, model_pcd, T_w_cur_vo)
        # 统一转成可写且连续的数组，避免 Open3D 只读 view 传到 scipy。
        T_w_cur_icp = np.array(T_w_cur_icp, dtype=np.float64, copy=True)

        rospy.loginfo(
            "frame %d: matches=%d inliers=%d ratio=%.2f "
            "fitness=%.3f rmse=%.4f blur=%.1f/%.1f depth=%.2f/%.2f",
            self.frame_id, vo.num_matches, vo.num_inliers,
            vo.inlier_ratio, fitness, icp_rmse,
            vo.blur_prev, vo.blur_cur,
            vo.depth_ratio_prev, vo.depth_ratio_cur)

        if self.max_icp_rmse > 0.0 and icp_rmse > self.max_icp_rmse:
            rospy.logwarn("reject ICP pose: rmse=%.4f > %.4f",
                          icp_rmse, self.max_icp_rmse)
            return False

        tsdf_due = (self.last_tsdf_stamp is None or
                    frame.stamp - self.last_tsdf_stamp >= self.tsdf_period - 1e-6)
        should_integrate = self.last_integrated_T is None
        if not should_integrate:
            T_rel = np.linalg.inv(self.last_integrated_T) @ T_w_cur_icp
            trans = float(np.linalg.norm(T_rel[:3, 3]))
            rot = rotation_angle_deg(T_rel[:3, :3])
            should_integrate = (trans >= self.integrate_trans or
                                rot >= self.integrate_rot_deg)
        should_integrate = should_integrate and tsdf_due

        self.prev_frame = frame
        self.T_w_prev = T_w_cur_icp
        self.trajectory.append((frame.stamp, T_w_cur_icp.copy()))
        self._publish_odom(T_w_cur_icp, frame.stamp)

        if should_integrate:
            self.tsdf.integrate(frame.rgb, frame.depth, frame.K,
                                T_w_cur_icp)
            self.last_integrated_T = T_w_cur_icp.copy()
            self.last_tsdf_stamp = frame.stamp
            self.frames_since_model += 1
            if self.frames_since_model >= self.model_refresh_n:
                self.model_dirty = True
            rospy.loginfo("TSDF keyframe integrated")
        else:
            rospy.loginfo("skip TSDF: motion/time below keyframe threshold")

        keyframe_cfg = self.cfg.get("keyframe", {})
        if self.frame_id % int(keyframe_cfg.get("every_n", 10)) == 0:
            self._publish_cloud()
        return True

    def process_offline(self, frames):
        """离线 bag：2f 候选帧 + 目标失败时前后回退。"""
        if not frames:
            rospy.logwarn("offline: no frames")
            return
        buffer = FrameBuffer(frames, max_window_sec=1.0)
        first = buffer.frames[0]
        if not self._process_frame(first, force=True):
            rospy.logwarn("offline: first frame failed")
            return

        anchor_stamp = self.last_vo_success_stamp
        target_time = anchor_stamp + self.vo_period
        last_stamp = buffer.last_stamp()
        half = 0.5 * self.vo_period

        while target_time <= last_stamp + 1e-6:
            buffer.prune(target_time - 0.5)
            target = buffer.nearest(
                target_time, lo=anchor_stamp + 1e-6,
                hi=target_time + half, max_dt=half)
            ok = (target is not None and
                  self._process_frame(target, force=True))
            if ok:
                anchor_stamp = self.last_vo_success_stamp
                target_time += self.vo_period
                continue

            # 目标失败：先试前半周期，再试后半周期。
            before = buffer.nearest(
                target_time - half, lo=anchor_stamp + 1e-6,
                hi=target_time - 1e-6, max_dt=half)
            ok_before = (before is not None and
                         self._process_frame(before, force=True))

            # after 的 lo 用当前锚点；如果 before 成功，就是 before 的时间。
            after = buffer.nearest(
                target_time + half, lo=self.last_vo_success_stamp + 1e-6,
                hi=target_time + self.vo_period, max_dt=half)
            ok_after = (after is not None and
                        self._process_frame(after, force=True))

            if not ok_before and not ok_after:
                rospy.logwarn(
                    "offline: target %.3f lost, both fallbacks failed",
                    target_time)
                break

            anchor_stamp = self.last_vo_success_stamp
            target_time += self.vo_period

    def finish(self, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        self.tsdf.save(os.path.join(out_dir, "map.ply"),
                       os.path.join(out_dir, "map.obj"))

        with open(os.path.join(out_dir, "trajectory.txt"), "w",
                  encoding="utf-8") as f:
            for stamp, T in self.trajectory:
                vals = " ".join("%.9f" % v for v in T.reshape(-1))
                f.write("%.6f %s\n" % (stamp, vals))

        rospy.loginfo("saved map/trajectory to %s", out_dir)

        # 最后才做 YOLO/SAM2；实际模型请接入 ObjectSegmenter。
        try:
            mask = self.segmenter.predict_mask(self.first_frame.rgb)
        except NotImplementedError as exc:
            rospy.logwarn("skip object segmentation: %s", exc)
            return
        if mask is None:
            rospy.logwarn("no object mask")
            return
        model_pcd = self._get_model_pcd()
        obj = crop_model_by_mask(
            model_pcd,
            self.first_frame.rgb,
            self.first_T_w_c,
            self.first_frame.K,
            mask,
        )
        if len(obj.points) > 0:
            path = os.path.join(out_dir, "object.ply")
            import open3d as o3d
            o3d.io.write_point_cloud(path, obj)
            rospy.loginfo("saved object cloud: %s", path)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--bag", default="", help="离线 rosbag 路径；空表示实时话题")
    p.add_argument("--candidate-hz", type=float, default=None,
                   help="离线候选帧频率，Hz；默认 2 * mapping.vo_hz")
    # 兼容旧命令，不建议继续使用
    p.add_argument("--sample-hz", type=float, default=None,
                   help=argparse.SUPPRESS)
    p.add_argument("--out", default="ros_mapping_out")
    p.add_argument("--idle-timeout", type=float, default=None,
                   help="多少秒没有新帧就自动结束；0 表示不自动结束")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    rospy.init_node("rgbd_mapping_node", anonymous=True)

    source_cfg = SourceConfig(**cfg.get("camera", {}))
    mapping_cfg = cfg.get("mapping", {})
    vo_hz = float(mapping_cfg.get("vo_hz", 10.0))
    if args.bag:
        offline_cfg = cfg.get("offline", {})
        candidate_hz = (args.candidate_hz if args.candidate_hz is not None
                        else args.sample_hz if args.sample_hz is not None
                        else float(offline_cfg.get(
                            "candidate_hz",
                            offline_cfg.get("sample_hz", 0.0))))
        if candidate_hz <= 0.0:
            candidate_hz = 2.0 * vo_hz
        source = BagRGBDSource(args.bag, source_cfg,
                               candidate_hz=candidate_hz)
        rospy.loginfo("loaded bag: %s frames=%d candidate_hz=%.2f",
                      args.bag, len(source.frames), candidate_hz)
    else:
        source = TopicRGBDSource(source_cfg)
        rospy.loginfo("subscribe: %s + %s",
                      source_cfg.color_topic, source_cfg.depth_topic)

    node = RGBDMappingNode(cfg)
    rate = rospy.Rate(30.0)

    if args.bag:
        node.process_offline(source.frames)
        node.finish(args.out)
        rospy.loginfo("finished offline, output: %s",
                      os.path.abspath(args.out))
        return

    idle_timeout = (args.idle_timeout if args.idle_timeout is not None
                    else float(mapping_cfg.get("idle_timeout", 3.0)))
    last_frame_wall = time.time()
    stop_reason = "shutdown"

    while not rospy.is_shutdown():
        frame = source.next_frame(timeout=0.1)
        if frame is None:
            # 直接读 bag：frames 被消费完。
            if args.bag and getattr(source, "frames", None) == []:
                stop_reason = "bag finished"
                break
            # 实时话题/rosbag play：话题结束后没有新帧。
            if idle_timeout > 0.0 and (time.time() - last_frame_wall) > idle_timeout:
                stop_reason = "no frames for %.1fs" % idle_timeout
                break
            rate.sleep()
            continue

        last_frame_wall = time.time()
        try:
            node.process(frame)
        except Exception as exc:
            rospy.logerr("process frame failed: %s", exc, exc_info=True)

    rospy.loginfo("stopping: %s", stop_reason)
    node.finish(args.out)
    rospy.loginfo("finished, output: %s", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
