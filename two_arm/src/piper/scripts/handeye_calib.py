#!/usr/bin/env python3
""" 手眼标定采集端 (eye-in-hand): 相机固定在 arm1/link6, 标定板固定不动

    用途:
        实时预览 ChArUco / 普通黑白棋盘检测; 每个机械臂位姿按 SPACE 连续采
        --frames 帧（默认10），做 6D 平均后写一个样本:
        RGB + K/D + T_base_ee + T_cam_board + 每pose重复性, 落到 poses.json。
        解算用 handeye_solve.py。

    2026-11 新增:
        - 每个 pose 10 帧平均；平移算术平均，旋转 SO(3) 测地平均（不平均 rpy）；
        - 用上一 pose 的板子位姿 + 先验 T_link6_optical 预测当前板子，
          做宽松门控（默认 25mm/8°），只删深度跳变/检测翻转/运动模糊粗差；
        - --camera-only N：固定机械臂，只采 N 帧 T_cam_board，单独评价相机/PnP
          静态重复性（不写 poses.json，写 camera_only.json）；
        - --depth-check：额外订阅 aligned_depth_to_color，拟合板子平面，与 RGB PnP
          的板面法向/距离做交叉校验；只校验，不改变 T_cam_board、不参与手眼解算；
        - 建议 15-20 个 pose，每 pose 10 帧；采集期间机械臂必须停稳。

    板子一: 手头 Calib.io PDF (260x200mm, 8x11, 20mm/15mm, DICT_5X5):
        --squares-x 11 --squares-y 8 --square-mm 20 --marker-mm 15
        --dict DICT_5X5_1000 --legacy
    实测: 该 PDF 用 (11,8) + legacy 能检测到 70 个 charuco 角点/44 个 marker;
    (8,11) 或非 legacy 都是 0。其它板子请按实际布局改参数。

    板子二: 普通 12x9 方格黑白棋盘 (20mm):
        12x9 方格 -> 内角点 11x8:
        --board-type chessboard --inner-cols 11 --inner-rows 8 --square-mm 20
        如果卖家标的 12x9 是内角点, 就用 --inner-cols 12 --inner-rows 9。
        findChessboardCornersSB + cornerSubPix + solvePnP; 要求整块板完整可见,
        硬纸板必须平整; 没有 ID, 存在 180 度角点顺序翻转的风险, 建议 15-20 组并看
        handeye_solve 的板子离散度。

    前置:
        - 机械臂节点/相机驱动在跑 (相机 /{cam_ns}/color/image_raw + camera_info)
        - 标定板固定; 机械臂可手动/joy/pos_cmd 移动
        - 机器人位姿来源二选一:
            --pose-source end_pose  (默认, /{arm_ns}/end_pose, 最省事)
            --pose-source tf        (arm1/arm_base -> arm1/link6; 需 RSP 有 joint_states)
    操作:
        移动机械臂 -> 窗口里看到板子 -> 按 SPACE 采集（默认10帧/pose）; Q/ESC 结束。
        建议 15-20 个位姿, 旋转/平移都分散; 脚本会提示位姿过近。
        先做相机静态重复性:
          rosrun piper handeye_calib.py ... --camera-only 30
        再做正式采集:
          rosrun piper handeye_calib.py ... --frames 10

    运行(系统 python3, 已装 cv2 4.11 + aruco + ROS):
        rosrun piper handeye_calib.py --cam-ns arm1_cam --arm-ns arm1 \
            --out ~/Dual_Arm/calib_data/handeye_$(date +%Y%m%d_%H%M%S)
"""

import argparse
import datetime
import json
import os
import time

import cv2
import numpy as np
import rospy
import tf2_ros
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import CameraInfo, Image
from scipy.spatial.transform import Rotation as SR

try:
    import yaml  # noqa: F401  (只在 solve 端用; 这里保持依赖检查)
except Exception:
    pass


def build_board(args):
    """charuco: CharucoBoard; chessboard: 参数 dict. 两者都返回 binfo dict"""
    if args.board_type == 'chessboard':
        return {'type': 'chessboard', 'cols': int(args.inner_cols),
                'rows': int(args.inner_rows),
                'square': args.square_mm / 1000.0}
    if not hasattr(cv2, 'aruco'):
        raise RuntimeError('cv2.aruco 不可用; 需要 opencv-contrib-python')
    if not hasattr(cv2.aruco, args.dict):
        raise RuntimeError('未知字典 %s' % args.dict)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    board = cv2.aruco.CharucoBoard(
        (args.squares_x, args.squares_y),
        args.square_mm / 1000.0, args.marker_mm / 1000.0, dictionary)
    if args.legacy:
        if not hasattr(board, 'setLegacyPattern'):
            raise RuntimeError('当前 OpenCV 不支持 setLegacyPattern; 请升级/换 board')
        board.setLegacyPattern(True)
    return {'type': 'charuco', 'board': board}


def _solve_pnp(obj, imgp, K, D, max_reproj):
    """obj Nx3, imgp Nx2 -> 最优位姿 dict 或 None (含重投影门限)"""
    best = None
    for flag in (cv2.SOLVEPNP_IPPE, cv2.SOLVEPNP_ITERATIVE):
        try:
            ok, rvec, tvec = cv2.solvePnP(obj, imgp, K, D, flags=flag)
        except cv2.error:
            continue
        if not ok:
            continue
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
        err = np.linalg.norm(proj.reshape(-1, 2) - imgp, axis=1)
        mean = float(err.mean())
        if best is None or mean < best['reproj']:
            R, _ = cv2.Rodrigues(rvec)
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = tvec.ravel()
            best = {'T_cam_board': T, 'reproj': mean,
                    'max_reproj': float(err.max()), 'rvec': rvec, 'tvec': tvec}
    if best is None or best['reproj'] > max_reproj:
        return None
    return best


def detect_charuco(bgr, binfo, K, D, max_reproj=2.0, min_corners=8):
    board = binfo['board']
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    detector = cv2.aruco.CharucoDetector(board)
    dp = cv2.aruco.DetectorParameters()
    dp.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector.setDetectorParameters(dp)
    charuco_corners, charuco_ids, marker_corners, marker_ids =         detector.detectBoard(gray)
    if charuco_ids is None or len(charuco_ids) < min_corners:
        return None
    ids = charuco_ids.ravel().astype(int)
    obj = board.getChessboardCorners()[ids]
    imgp = charuco_corners.reshape(-1, 2).astype(np.float64)
    det = _solve_pnp(obj, imgp, K, D, max_reproj)
    if det is None:
        return None
    det.update({'type': 'charuco', 'corners': charuco_corners, 'ids': ids,
                'n_corners': int(len(ids)), 'marker_corners': marker_corners,
                'marker_ids': marker_ids, 'binfo': binfo})
    return det


def detect_chessboard(bgr, binfo, K, D, max_reproj=2.0,
                      min_corners=8):
    """普通黑白棋盘: patternSize 必须是内角点 (cols, rows)"""
    cols, rows = binfo['cols'], binfo['rows']
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    flags = (cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE |
             cv2.CALIB_CB_ACCURACY)
    try:
        ok, corners = cv2.findChessboardCornersSB(gray, (cols, rows),
                                                  flags=flags)
    except cv2.error:
        ok, corners = False, None
    if not ok:
        flags2 = (cv2.CALIB_CB_ADAPTIVE_THRESH |
                  cv2.CALIB_CB_NORMALIZE_IMAGE)
        ok, corners = cv2.findChessboardCorners(gray, (cols, rows), flags=flags2)
        if ok and corners is not None:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                        30, 0.01)
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                       criteria)
    if not ok or corners is None or len(corners) != cols * rows:
        return None
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * binfo['square']
    imgp = corners.reshape(-1, 2).astype(np.float64)
    det = _solve_pnp(obj, imgp, K, D, max_reproj)
    if det is None:
        return None
    det.update({'type': 'chessboard', 'corners': corners, 'ids': None,
                'n_corners': int(cols * rows), 'marker_corners': None,
                'marker_ids': None, 'binfo': binfo})
    return det


def detect_board(bgr, binfo, K, D, max_reproj=2.0, min_corners=8):
    if binfo['type'] == 'charuco':
        return detect_charuco(bgr, binfo, K, D, max_reproj, min_corners)
    return detect_chessboard(bgr, binfo, K, D, max_reproj, min_corners)


def pose_to_T(msg):
    T = np.eye(4)
    p = msg.pose.position
    q = msg.pose.orientation
    T[:3, :3] = SR.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T[:3, 3] = [p.x, p.y, p.z]
    return T


def tf_to_T(tr):
    T = np.eye(4)
    t = tr.transform.translation
    q = tr.transform.rotation
    T[:3, :3] = SR.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T[:3, 3] = [t.x, t.y, t.z]
    return T


def rot_angle(R):
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def average_poses(Ts):
    """对同一 pose 的多帧 T_cam_board 做 6D 平均。

    平移用算术平均；旋转用 SO(3) 测地平均（Rotation.mean），
    不能直接平均 rpy，否则 pitch 接近 ±90° 时会出现 gimbal 假象。

    返回 (T_mean, stats)：
      stats['trans_std_mm'], ['trans_max_mm'], ['rot_std_deg'], ['rot_max_deg']
    """
    Ts = np.asarray(Ts, dtype=float)
    if Ts.ndim != 3 or Ts.shape[0] == 0 or Ts.shape[1:] != (4, 4):
        raise ValueError('average_poses 需要 N×4×4')
    ts = Ts[:, :3, 3]
    t_mean = ts.mean(axis=0)
    Rs = Ts[:, :3, :3]
    try:
        R_mean = SR.from_matrix(Rs).mean().as_matrix()
    except Exception:
        # 极端情况下 Rotation.mean 失败，退回第一帧，至少不崩
        R_mean = Rs[0].copy()
    T_mean = np.eye(4)
    T_mean[:3, :3] = R_mean
    T_mean[:3, 3] = t_mean

    t_err = np.linalg.norm(ts - t_mean, axis=1)
    r_err = np.array([rot_angle(R_mean.T @ R) for R in Rs])
    stats = {
        'n': int(len(Ts)),
        'trans_std_mm': float(t_err.std() * 1000.0),
        'trans_max_mm': float(t_err.max() * 1000.0),
        'rot_std_deg': float(r_err.std()),
        'rot_max_deg': float(r_err.max()),
    }
    return T_mean, stats


def pose_gate(T_meas, T_pred, tol_t_m, tol_r_deg):
    """比较实测与预测的板子位姿，返回 (ok, dt_m, dr_deg)。"""
    dt = float(np.linalg.norm(T_meas[:3, 3] - T_pred[:3, 3]))
    dr = rot_angle(T_pred[:3, :3].T @ T_meas[:3, :3])
    return (dt <= tol_t_m and dr <= tol_r_deg), dt, dr


def predict_board_cam(T_ee_prev, T_cb_prev, T_ee_cur, X):
    """用上一 pose 的板子/机器人位姿和先验 X，预测当前 pose 的 T_cam_board。

    T_Bb = T_BE_prev · X · T_Cb_prev
    T_Cb_cur_pred = X^-1 · T_BE_cur^-1 · T_Bb

    其中 X 是 T_link6_optical 的先验（当前静态 TF 即可，不需要很准；
    它只用于宽松门控，不参与最终解算）。
    """
    T_Bb = T_ee_prev @ X @ T_cb_prev
    return np.linalg.inv(X) @ np.linalg.inv(T_ee_cur) @ T_Bb


class HandEyeCapture:
    def __init__(self, args):
        self.args = args
        self.binfo = build_board(args)
        self.bridge = CvBridge()
        self.image = None
        self.image_stamp = None
        self.K = None
        self.D = None
        self.T_end_pose = None
        self.end_pose_stamp = None
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        self.T_cam_link_optical = None
        # 深度交叉校验缓存（--depth-check 时订阅 aligned_depth_to_color）
        self.depth = None
        self.depth_stamp = None
        # 预测门控用的先验 T_link6_optical（当前静态 TF 即可）和上一 pose 的
        # (T_base_ee, T_cam_board)。先验不参与最终解算，只用于删粗差。
        self.prior_X = None
        self.last_gate = None
        self.samples = []
        self.out_dir = args.out
        os.makedirs(self.out_dir, exist_ok=True)
        self.window = 'handeye_calib (SPACE=capture, Q=quit)'

        rospy.loginfo('camera %s / arm %s / pose-source %s',
                      args.cam_ns, args.arm_ns, args.pose_source)
        rospy.Subscriber('/%s/color/image_raw' % args.cam_ns, Image,
                         self.image_cb, queue_size=1, tcp_nodelay=True)
        rospy.Subscriber('/%s/color/camera_info' % args.cam_ns, CameraInfo,
                         self.info_cb, queue_size=1, tcp_nodelay=True)
        # end_pose 始终订阅: pose-source=tf 时用于检查 TF 是否过期
        rospy.Subscriber('/%s/end_pose' % args.arm_ns, PoseStamped,
                         self.end_pose_cb, queue_size=1, tcp_nodelay=True)
        if args.depth_check:
            # realsense2_camera 需要 align_depth:=true（rs_camera_hggd.launch 默认 true）
            rospy.Subscriber('/%s/aligned_depth_to_color/image_raw' % args.cam_ns,
                             Image, self.depth_cb, queue_size=1, tcp_nodelay=True)
        if args.pose_source == 'end_pose':
            rospy.loginfo('pose source: /%s/end_pose', args.arm_ns)
        else:
            rospy.loginfo('pose source: TF %s -> %s',
                          args.base_frame, args.ee_frame)

    def image_cb(self, msg):
        try:
            self.image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.image_stamp = msg.header.stamp.to_sec()
        except Exception as e:
            rospy.logwarn('image convert failed: %s', e)

    def info_cb(self, msg):
        self.K = np.array(msg.K, dtype=float).reshape(3, 3)
        self.D = np.array(msg.D, dtype=float) if len(msg.D) else np.zeros(5)

    def depth_cb(self, msg):
        try:
            # 16UC1 单位 mm；32FC1 单位 m；这里先原样保存，交叉校验里再转换
            self.depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            self.depth_stamp = msg.header.stamp.to_sec()
        except Exception as e:
            rospy.logwarn('depth convert failed: %s', e)

    def end_pose_cb(self, msg):
        self.T_end_pose = pose_to_T(msg)
        self.end_pose_stamp = msg.header.stamp.to_sec() or rospy.get_time()

    def get_pose(self):
        """返回 (T_base_ee, source, age_s) 或 (None, reason, None)"""
        if self.args.pose_source == 'end_pose':
            if self.T_end_pose is None:
                return None, 'no /%s/end_pose' % self.args.arm_ns, None
            age = rospy.get_time() - self.end_pose_stamp
            return self.T_end_pose.copy(), 'end_pose', age
        try:
            tr = self.tf_buffer.lookup_transform(
                self.args.base_frame, self.args.ee_frame, rospy.Time(0),
                rospy.Duration(0.5))
            return tf_to_T(tr), 'tf', 0.0
        except Exception as e:
            return None, 'tf lookup failed: %s' % e, None

    def check_tf_stale(self, T_tf):
        """pose-source=tf 时, 用 end_pose 交叉检查 TF 是否新鲜"""
        if self.T_end_pose is None:
            return
        d = np.linalg.norm(T_tf[:3, 3] - self.T_end_pose[:3, 3])
        a = rot_angle(T_tf[:3, :3].T @ self.T_end_pose[:3, :3])
        if d > 0.02 or a > 5.0:
            rospy.logwarn('TF 与 end_pose 差异 %.1fmm / %.1fdeg: TF 可能过期, '
                          '先跑 joint_states relay 或改用 --pose-source end_pose',
                          d * 1000.0, a)

    def lookup_optical_edge(self):
        try:
            tr = self.tf_buffer.lookup_transform(
                self.args.cam_link_frame, self.args.cam_optical_frame,
                rospy.Time(0), rospy.Duration(0.3))
            self.T_cam_link_optical = tf_to_T(tr)
            rospy.loginfo('T_cam_link_optical=\n%s',
                          np.array2string(self.T_cam_link_optical, precision=5))
        except Exception as e:
            rospy.logwarn('查不到 %s -> %s: %s; 解算时可用 --optical-edge 手工给',
                          self.args.cam_link_frame,
                          self.args.cam_optical_frame, e)

    def lookup_prior_x(self):
        """查 ee_frame -> cam_optical_frame 作为预测门控先验。

        这只是当前静态 TF，可能 z 偏 15mm；门控阈值要宽，不能用它替代标定。
        """
        if self.args.no_gate:
            self.prior_X = None
            rospy.loginfo('--no-gate: 预测门控关闭')
            return
        try:
            tr = self.tf_buffer.lookup_transform(
                self.args.ee_frame, self.args.cam_optical_frame,
                rospy.Time(0), rospy.Duration(0.5))
            self.prior_X = tf_to_T(tr)
            rospy.loginfo('预测门控先验 T_%s_%s=\n%s',
                          self.args.ee_frame, self.args.cam_optical_frame,
                          np.array2string(self.prior_X, precision=5))
        except Exception as e:
            self.prior_X = None
            rospy.logwarn('查不到 %s -> %s 作为先验，预测门控自动关闭: %s',
                          self.args.ee_frame, self.args.cam_optical_frame, e)

    def depth_cross_check(self, T_rgb, det):
        """用 aligned depth 拟合板子平面，与 RGB PnP 的板子平面做简单交叉校验。

        输出：
          normal_deg: 深度平面法向 vs RGB 板面法向夹角（deg）
          distance_mm: 深度平面到 RGB 平面的距离差（mm）
          residual_*_mm: 深度点对 RGB 平面的 signed 残差统计
          valid_ratio / n_points / depth_stamp
        注意：这里只做校验，不改变 T_cam_board，也不参与手眼解算。
        """
        if not self.args.depth_check:
            return None
        if self.depth is None:
            return {'enabled': True, 'ok': False, 'reason': 'no depth image'}
        if det is None or det.get('corners') is None:
            return {'enabled': True, 'ok': False, 'reason': 'no board corners'}
        try:
            depth = self.depth
            if depth.ndim != 2:
                return {'enabled': True, 'ok': False, 'reason': 'depth ndim != 2'}
            if depth.dtype == np.uint16:
                z_full = depth.astype(np.float32) / 1000.0
            else:
                z_full = depth.astype(np.float32)
            corners = np.asarray(det['corners'], dtype=np.float32).reshape(-1, 2)
            if len(corners) < 4:
                return {'enabled': True, 'ok': False, 'reason': 'corners < 4'}

            h, w = depth.shape[:2]
            mask = np.zeros((h, w), np.uint8)
            hull = cv2.convexHull(corners.astype(np.int32))
            cv2.fillConvexPoly(mask, hull, 255)
            # 收缩几个像素，避开棋盘边缘/深度飞点
            mask = cv2.erode(mask, np.ones((5, 5), np.uint8), iterations=1)

            stride = max(1, int(self.args.depth_stride))
            vs, us = np.where(mask > 0)
            vs = vs[::stride]
            us = us[::stride]
            if len(vs) < 20:
                return {'enabled': True, 'ok': False,
                        'reason': 'too few board pixels', 'n_points': int(len(vs))}
            z = z_full[vs, us]
            valid = np.isfinite(z) &                 (z >= self.args.depth_min_mm / 1000.0) &                 (z <= self.args.depth_max_mm / 1000.0)
            us, vs, z = us[valid], vs[valid], z[valid]
            if len(z) < 20:
                return {'enabled': True, 'ok': False,
                        'reason': 'too few valid depth points', 'n_points': int(len(z))}

            fx, fy = self.K[0, 0], self.K[1, 1]
            cx, cy = self.K[0, 2], self.K[1, 2]
            X = (us.astype(np.float64) - cx) * z / fx
            Y = (vs.astype(np.float64) - cy) * z / fy
            pts = np.column_stack([X, Y, z.astype(np.float64)])

            centroid = pts.mean(axis=0)
            # SVD 最小奇异向量 = 平面法向
            _, _, vh = np.linalg.svd(pts - centroid, full_matrices=False)
            n = vh[-1].copy()
            d = -float(np.dot(n, centroid))

            n_rgb = T_rgb[:3, 2].astype(np.float64)
            t_rgb = T_rgb[:3, 3].astype(np.float64)
            d_rgb = -float(np.dot(n_rgb, t_rgb))
            # 法向符号对齐，避免 180° 假差异
            if np.dot(n, n_rgb) < 0:
                n = -n
                d = -d

            cosang = float(np.clip(np.dot(n, n_rgb), -1.0, 1.0))
            normal_deg = float(np.degrees(np.arccos(cosang)))
            distance_mm = abs(d - d_rgb) * 1000.0
            resid = pts @ n_rgb + d_rgb
            residual_std_mm = float(resid.std() * 1000.0)
            # 简单判据：超过就标记 depth_check.ok=False，只影响校验字段，不影响手眼
            ok = (normal_deg <= 10.0 and distance_mm <= 20.0
                  and residual_std_mm <= 10.0)
            return {
                'enabled': True,
                'ok': bool(ok),
                'n_points': int(len(pts)),
                'valid_ratio': float(len(pts) / max(1, len(vs))),
                'normal_deg': normal_deg,
                'distance_mm': float(distance_mm),
                'residual_mean_mm': float(resid.mean() * 1000.0),
                'residual_std_mm': residual_std_mm,
                'residual_max_mm': float(np.abs(resid).max() * 1000.0),
                'depth_stamp': self.depth_stamp,
                'note': '' if ok else 'depth/board inconsistent; 只校验，不影响 T_cam_board',
            }
        except Exception as e:
            return {'enabled': True, 'ok': False, 'reason': 'exception: %s' % e}

    def write_data(self):
        meta = {
            'created': datetime.datetime.now().isoformat(timespec='seconds'),
            'cam_ns': self.args.cam_ns,
            'arm_ns': self.args.arm_ns,
            'base_frame': self.args.base_frame,
            'ee_frame': self.args.ee_frame,
            'cam_link_frame': self.args.cam_link_frame,
            'cam_optical_frame': self.args.cam_optical_frame,
            'pose_source': self.args.pose_source,
            'board': (dict(
                type='charuco',
                squares_x=self.args.squares_x,
                squares_y=self.args.squares_y,
                square_mm=self.args.square_mm,
                marker_mm=self.args.marker_mm,
                dict=self.args.dict,
                legacy=self.args.legacy,
            ) if self.binfo['type'] == 'charuco' else dict(
                type='chessboard',
                inner_cols=self.args.inner_cols,
                inner_rows=self.args.inner_rows,
                square_mm=self.args.square_mm,
            )),
            'T_cam_link_optical': (None if self.T_cam_link_optical is None
                                   else self.T_cam_link_optical.tolist()),
            'frames_per_pose': int(self.args.frames),
            'gate_t_mm': float(self.args.gate_t_mm),
            'gate_r_deg': float(self.args.gate_r_deg),
            'gate_min_inliers': int(self.args.gate_min_inliers),
        }
        with open(os.path.join(self.out_dir, 'poses.json'), 'w') as f:
            json.dump({'meta': meta, 'samples': self.samples}, f, indent=2)

    def diversity(self, T_new):
        if not self.samples:
            return None, None
        dmin = 1e9
        amin = 1e9
        for s in self.samples:
            T = np.array(s['T_base_ee'])
            d = np.linalg.norm(T[:3, 3] - T_new[:3, 3])
            a = rot_angle(T[:3, :3].T @ T_new[:3, :3])
            dmin = min(dmin, d)
            amin = min(amin, a)
        return dmin, amin

    def collect_frames(self, n, T_ee_cur, use_gate=True):
        """连续取 n 帧，检测/重投影/预测门控后返回 [(T_cam_board, det, stamp)]。

        注意：只接受图像更新后的帧；同一张图不重复计数。
        预测门控使用上一 pose 的平均 T_cam_board 和先验 X；
        阈值故意宽松，只用来删深度跳变/检测翻转/运动模糊这类粗差。
        """
        frames = []
        n_detect_fail = 0
        n_gate_rejected = 0
        last_stamp = None
        deadline = time.time() + max(5.0, 0.6 * max(1, n))
        while len(frames) < n and not rospy.is_shutdown():
            if time.time() > deadline:
                rospy.logwarn('取帧超时: 只拿到 %d/%d 帧', len(frames), n)
                break
            if self.image is None:
                rospy.sleep(0.01)
                continue
            stamp = self.image_stamp
            if stamp == last_stamp:
                rospy.sleep(0.01)
                continue
            last_stamp = stamp
            det = detect_board(self.image, self.binfo, self.K, self.D,
                               self.args.max_reproj, self.args.min_corners)
            if det is None:
                n_detect_fail += 1
                continue
            T_cb = det['T_cam_board']

            if use_gate and self.prior_X is not None and self.last_gate is not None:
                T_ee_prev, T_cb_prev = self.last_gate
                T_pred = predict_board_cam(T_ee_prev, T_cb_prev,
                                           T_ee_cur, self.prior_X)
                ok, dt, dr = pose_gate(T_cb, T_pred,
                                       self.args.gate_t_mm / 1000.0,
                                       self.args.gate_r_deg)
                if not ok:
                    n_gate_rejected += 1
                    rospy.logdebug('gate reject: %.1fmm / %.2fdeg', dt * 1000.0, dr)
                    continue

            frames.append((T_cb, det, stamp))
            if len(frames) == 1:
                # 只保存第一帧合格图，避免 10 帧写 10 张图
                self._capture_image = self.image.copy()
                self._capture_vis = self.draw(self.image, det).copy()
            if len(frames) >= n:
                break
            rospy.sleep(0.01)
        return frames, n_detect_fail, n_gate_rejected

    def capture(self):
        """采一个 pose：取 --frames 帧，6D 平均后写一个 poses.json 样本。"""
        T_ee, source, age = self.get_pose()
        if T_ee is None:
            rospy.logwarn('取不到机器人位姿: %s', source)
            return
        if source == 'tf':
            self.check_tf_stale(T_ee)
        if age is not None and age > 1.0:
            rospy.logwarn('end_pose 已 %.2fs 未更新, 仍采集(臂应静止)', age)
        dmin, amin = self.diversity(T_ee)
        if dmin is not None and dmin < 0.01 and amin < 5.0:
            rospy.logwarn('新位姿离已有样本很近 (%.1fmm / %.1fdeg), 建议换姿态',
                          dmin * 1000.0, amin)

        self._capture_image = None
        self._capture_vis = None
        n = max(1, int(self.args.frames))
        frames, n_detect_fail, n_gate_rejected = self.collect_frames(
            n, T_ee, use_gate=True)
        gate_fallback = False

        # 门控太狠/先验太差时，不能把人逼死：不足 min_inliers 就关掉门控重采
        if (len(frames) < max(1, int(self.args.gate_min_inliers))
                and self.prior_X is not None and self.last_gate is not None):
            rospy.logwarn('门控后仅 %d 帧，回退为不门控重采', len(frames))
            frames, n_detect_fail2, n_gate_rejected2 = self.collect_frames(
                n, T_ee, use_gate=False)
            n_detect_fail += n_detect_fail2
            n_gate_rejected += n_gate_rejected2
            gate_fallback = True

        if not frames:
            rospy.logwarn('没有合格帧，本 pose 不采集')
            return

        T_ee_end, _, _ = self.get_pose()
        if T_ee_end is not None:
            drift_t = float(np.linalg.norm(T_ee_end[:3, 3] - T_ee[:3, 3]))
            drift_r = rot_angle(T_ee[:3, :3].T @ T_ee_end[:3, :3])
            if drift_t > 0.005 or drift_r > 1.0:
                rospy.logwarn('采集期间机械臂移动 %.1fmm/%.2fdeg，本 pose 作废；'
                              '等停稳后重采', drift_t * 1000.0, drift_r)
                return
        else:
            drift_t, drift_r = -1.0, -1.0

        Ts = [f[0] for f in frames]
        T_avg, stats = average_poses(Ts)
        dets = [f[1] for f in frames]
        depth_check = self.depth_cross_check(T_avg, dets[0])
        reproj_mean = float(np.mean([d['reproj'] for d in dets]))
        reproj_max = float(np.max([d['max_reproj'] for d in dets]))
        corners_mean = int(round(np.mean([d['n_corners'] for d in dets])))

        idx = len(self.samples)
        img_path = 'pose_%03d.png' % idx
        ann_path = 'annot_%03d.png' % idx
        if self._capture_image is not None:
            cv2.imwrite(os.path.join(self.out_dir, img_path), self._capture_image)
        else:
            cv2.imwrite(os.path.join(self.out_dir, img_path), self.image)
        if self._capture_vis is not None:
            cv2.imwrite(os.path.join(self.out_dir, ann_path), self._capture_vis)

        gate_used = (self.prior_X is not None and self.last_gate is not None
                     and not gate_fallback)
        sample = {
            'image': img_path,
            'annotated': ann_path,
            'T_base_ee': T_ee.tolist(),
            'T_cam_board': T_avg.tolist(),
            'K': self.K.tolist(),
            'D': self.D.tolist(),
            'reproj_px': reproj_mean,
            'max_reproj_px': reproj_max,
            'n_corners': corners_mean,
            'pose_source': source,
            'end_pose_age_s': age,
            'stamp': self.image_stamp,
            'n_frames': n,
            'n_used': len(frames),
            'n_detect_fail': n_detect_fail,
            'n_gate_rejected': n_gate_rejected,
            'gate_used': gate_used,
            'gate_fallback': gate_fallback,
            'T_cam_board_std_mm': stats['trans_std_mm'],
            'T_cam_board_max_mm': stats['trans_max_mm'],
            'T_cam_board_std_deg': stats['rot_std_deg'],
            'T_cam_board_max_deg': stats['rot_max_deg'],
            'T_base_ee_drift_mm': drift_t * 1000.0 if drift_t >= 0 else None,
            'T_base_ee_drift_deg': drift_r if drift_r >= 0 else None,
            'frame_stamps': [f[2] for f in frames],
            'depth_check': depth_check,
        }
        self.samples.append(sample)
        # 下一 pose 的预测基准：用本 pose 平均后的板子位姿
        self.last_gate = (T_ee.copy(), T_avg.copy())
        self.write_data()
        rospy.loginfo('[%02d] captured: %d/%d frames, reproj %.2fpx, '
                      'std %.2fmm/%.2fdeg, gate_rej %d, gate=%s, diversity %.1fmm/%.1fdeg',
                      idx, len(frames), n, reproj_mean,
                      stats['trans_std_mm'], stats['rot_std_deg'],
                      n_gate_rejected, gate_used,
                      -1 if dmin is None else dmin * 1000.0,
                      -1 if amin is None else amin)
        rospy.loginfo('     T_base_ee xyz=%s  T_cam_board xyz=%s',
                      np.round(T_ee[:3, 3], 4).tolist(),
                      np.round(T_avg[:3, 3], 4).tolist())
        if depth_check is not None and depth_check.get('ok'):
            rospy.loginfo('     depth check: normal %.2fdeg, dist %.1fmm, '
                          'residual mean/std/max %.1f/%.1f/%.1fmm, n=%d',
                          depth_check['normal_deg'], depth_check['distance_mm'],
                          depth_check['residual_mean_mm'],
                          depth_check['residual_std_mm'],
                          depth_check['residual_max_mm'],
                          depth_check['n_points'])

    def run_camera_only(self):
        """固定机械臂，连续采 N 帧 T_cam_board，单独评价相机/PnP 静态重复性。"""
        n = max(1, int(self.args.camera_only))
        rospy.loginfo('相机静态重复性模式: 固定机械臂，采 %d 帧 T_cam_board', n)
        while not rospy.is_shutdown() and (self.image is None or self.K is None):
            rospy.sleep(0.05)
        frames = []
        last_stamp = None
        n_images = 0
        n_fail = 0
        last_image = None
        last_det = None
        deadline = time.time() + max(10.0, 0.5 * n)
        while len(frames) < n and not rospy.is_shutdown():
            if time.time() > deadline:
                rospy.logwarn('相机静态采帧超时: %d/%d 帧, 共看到 %d 帧图像',
                              len(frames), n, n_images)
                break
            if self.image is None:
                rospy.sleep(0.01)
                continue
            stamp = self.image_stamp
            if stamp == last_stamp:
                rospy.sleep(0.01)
                continue
            last_stamp = stamp
            n_images += 1
            last_image = self.image.copy()
            det = detect_board(self.image, self.binfo, self.K, self.D,
                               self.args.max_reproj, self.args.min_corners)
            if det is None:
                n_fail += 1
                last_det = None
                if n_images % 30 == 0:
                    rospy.logwarn('已看 %d 帧, 仍未检测到板子; 检查 board 参数/板子是否完整',
                                  n_images)
                continue
            last_det = det
            frames.append((det['T_cam_board'], det, stamp))
            rospy.sleep(0.01)

        # 无论成功与否都保存最后一帧，方便看 camera/board 参数
        if last_image is not None:
            raw_path = os.path.join(self.out_dir, 'camera_only_last.png')
            ann_path = os.path.join(self.out_dir, 'camera_only_last_annot.png')
            cv2.imwrite(raw_path, last_image)
            cv2.imwrite(ann_path, self.draw(last_image, last_det))
            rospy.loginfo('最后一帧已保存: %s / %s', raw_path, ann_path)
            rospy.loginfo('图像 %d 帧, 检测成功 %d 帧, 检测失败 %d 帧',
                          n_images, len(frames), n_fail)

        if not frames:
            rospy.logerr('没有检测到有效帧: 板子参数 board-type/inner-cols/inner-rows/'
                         'square-mm 是否与实物一致? 板子是否完整可见?')
            return
        T_avg, stats = average_poses([f[0] for f in frames])
        depth_check = self.depth_cross_check(T_avg, frames[-1][1])
        out = {
            'meta': {
                'created': datetime.datetime.now().isoformat(timespec='seconds'),
                'mode': 'camera_only',
                'cam_ns': self.args.cam_ns,
                'board': self.args.board_type,
                'n_frames': len(frames),
                'n_images': n_images,
                'n_detect_fail': n_fail,
                'max_reproj': self.args.max_reproj,
            },
            'samples': [
                {'T_cam_board': T.tolist(),
                 'reproj_px': float(d['reproj']),
                 'max_reproj_px': float(d['max_reproj']),
                 'n_corners': int(d['n_corners']),
                 'stamp': s}
                for T, d, s in frames
            ],
            'stats': stats,
            'T_cam_board_mean': T_avg.tolist(),
            'depth_check': depth_check,
        }
        path = os.path.join(self.out_dir, 'camera_only.json')
        with open(path, 'w') as f:
            json.dump(out, f, indent=2)
        rospy.loginfo('相机静态重复性: n=%d, trans std/max %.3f/%.3f mm, '
                      'rot std/max %.4f/%.4f deg',
                      stats['n'], stats['trans_std_mm'], stats['trans_max_mm'],
                      stats['rot_std_deg'], stats['rot_max_deg'])
        rospy.loginfo('写入 %s', path)

    def draw(self, bgr, det):
        vis = bgr.copy()
        if det is not None:
            if det['type'] == 'charuco':
                if det['marker_ids'] is not None:
                    cv2.aruco.drawDetectedMarkers(vis, det['marker_corners'],
                                                  det['marker_ids'])
                cv2.aruco.drawDetectedCornersCharuco(
                    vis, det['corners'], det['ids'], (0, 255, 0))
            else:
                b = det['binfo']
                cv2.drawChessboardCorners(vis, (b['cols'], b['rows']),
                                          det['corners'], True)
            cv2.drawFrameAxes(vis, self.K, self.D, det['rvec'], det['tvec'],
                              0.05)
            txt = 'corners=%d reproj=%.2fpx' % (det['n_corners'], det['reproj'])
            cv2.putText(vis, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)
            det['vis'] = vis
        else:
            cv2.putText(vis, 'NO BOARD', (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 0, 255), 2)
        cv2.putText(vis, 'SPACE=capture  Q=quit  n=%d' % len(self.samples),
                    (10, vis.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 0), 2)
        return vis

    def run(self):
        rospy.loginfo('等待相机/内参...')
        while not rospy.is_shutdown() and (self.image is None or self.K is None):
            rospy.sleep(0.05)
        rospy.loginfo('相机就绪; 查光学边...')
        for _ in range(10):
            self.lookup_optical_edge()
            if self.T_cam_link_optical is not None:
                break
            rospy.sleep(0.3)
        self.lookup_prior_x()
        rospy.loginfo('操作: 移动机械臂让板子完整可见, SPACE 采集 %d 帧/pose, Q 结束',
                      max(1, int(self.args.frames)))
        self.write_data()
        gui = True
        try:
            cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window, 960, 540)
        except cv2.error as e:
            gui = False
            rospy.logwarn('无法打开 OpenCV 窗口(%s); 终端模式: Enter 采集, q 退出', e)

        while not rospy.is_shutdown():
            if self.image is None:
                rospy.sleep(0.05)
                continue
            det = detect_board(self.image, self.binfo, self.K, self.D,
                                 self.args.max_reproj, self.args.min_corners)
            vis = self.draw(self.image, det)
            if gui:
                cv2.imshow(self.window, vis)
                key = cv2.waitKey(30) & 0xFF
                if key == 32:
                    self.capture()
                elif key in (27, ord('q')):
                    break
            else:
                print('board=%s  corners=%d  samples=%d' % (
                    det is not None, 0 if det is None else len(det['ids']),
                    len(self.samples)))
                a = input('Enter=采集, q=退出: ').strip()
                if a == 'q':
                    break
                # input() 阻塞期间机械臂可能已移动: 用当前帧重新检测再采集
                det = detect_board(self.image, self.binfo, self.K, self.D,
                                     self.args.max_reproj, self.args.min_corners)
                vis = self.draw(self.image, det)
                self.capture()
        self.write_data()
        if gui:
            cv2.destroyAllWindows()
        rospy.loginfo('采集结束: %d 个样本, 写入 %s', len(self.samples),
                      os.path.join(self.out_dir, 'poses.json'))
        if len(self.samples) < 15:
            rospy.logwarn('样本偏少; 建议 15-20 个 pose, 每 pose %d 帧, '
                          '旋转/平移都分散', max(1, int(self.args.frames)))


def parse_args():
    p = argparse.ArgumentParser(description='ChArUco eye-in-hand capture')
    p.add_argument('--cam-ns', default='arm1_cam')
    p.add_argument('--arm-ns', default='arm1')
    p.add_argument('--pose-source', choices=['end_pose', 'tf'], default='end_pose')
    p.add_argument('--base-frame', default=None)
    p.add_argument('--ee-frame', default=None)
    p.add_argument('--cam-link-frame', default=None)
    p.add_argument('--cam-optical-frame', default=None)
    p.add_argument('--board-type', choices=['charuco', 'chessboard'],
                   default='charuco')
    p.add_argument('--squares-x', type=int, default=11)
    p.add_argument('--squares-y', type=int, default=8)
    p.add_argument('--square-mm', type=float, default=20.0)
    p.add_argument('--marker-mm', type=float, default=15.0)
    p.add_argument('--inner-cols', type=int, default=11,
                   help='普通棋盘的内角点列数 (12x9 方格 -> 11x8 内角点)')
    p.add_argument('--inner-rows', type=int, default=8,
                   help='普通棋盘的内角点行数')
    p.add_argument('--dict', default='DICT_5X5_1000')
    p.add_argument('--legacy', dest='legacy', action='store_true', default=True)
    p.add_argument('--no-legacy', dest='legacy', action='store_false')
    p.add_argument('--max-reproj', type=float, default=2.0)
    p.add_argument('--min-corners', type=int, default=8)
    p.add_argument('--frames', type=int, default=10,
                   help='每个机械臂位姿采集并平均的帧数（默认10）')
    p.add_argument('--camera-only', type=int, default=0,
                   help='>0 时只做相机静态重复性：固定臂，连续采 N 帧 T_cam_board 并统计')
    p.add_argument('--gate-t-mm', type=float, default=25.0,
                   help='预测门控平移阈值 mm；宽松，只删粗差')
    p.add_argument('--gate-r-deg', type=float, default=8.0,
                   help='预测门控旋转阈值 deg；宽松，只删粗差')
    p.add_argument('--gate-min-inliers', type=int, default=3,
                   help='门控后少于此帧数则回退到不过门控')
    p.add_argument('--no-gate', action='store_true',
                   help='禁用预测门控（没有先验 TF 时也会自动禁用）')
    p.add_argument('--depth-check', action='store_true',
                   help='额外用 aligned_depth_to_color 拟合板子平面，与 RGB PnP 做交叉校验')
    p.add_argument('--depth-stride', type=int, default=4,
                   help='深度交叉校验的采样步长（像素）')
    p.add_argument('--depth-min-mm', type=float, default=200.0,
                   help='深度有效范围下限 mm')
    p.add_argument('--depth-max-mm', type=float, default=2000.0,
                   help='深度有效范围上限 mm')
    p.add_argument('--out', default=None)
    a = p.parse_args()
    if a.out is None:
        a.out = os.path.join('calib_data',
                             'handeye_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    if a.base_frame is None:
        a.base_frame = '%s/arm_base' % a.arm_ns
    if a.ee_frame is None:
        a.ee_frame = '%s/link6' % a.arm_ns
    if a.cam_link_frame is None:
        a.cam_link_frame = '%s_link' % a.cam_ns
    if a.cam_optical_frame is None:
        a.cam_optical_frame = '%s_color_optical_frame' % a.cam_ns
    return a


if __name__ == '__main__':
    args = parse_args()
    rospy.init_node('handeye_calib', anonymous=True)
    cap = HandEyeCapture(args)
    if args.camera_only > 0:
        cap.run_camera_only()
    else:
        cap.run()
