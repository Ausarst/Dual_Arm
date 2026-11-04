#!/usr/bin/env python3
""" 手眼标定采集端 (eye-in-hand): 相机固定在 arm1/link6, 标定板固定不动

    用途:
        实时预览 ChArUco / 普通黑白棋盘检测; 每个机械臂位姿按 SPACE 采集一张:
        RGB + K/D + T_base_ee + T_cam_board, 全部落到 poses.json。
        解算用 handeye_solve.py。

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
        移动机械臂 -> 窗口里看到板子 -> 按 SPACE 采集; Q/ESC 结束。
        建议 15-25 个位姿, 旋转/平移都分散; 脚本会提示位姿过近。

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

    def capture(self, det):
        if det is None:
            rospy.logwarn('当前帧没检测到足够的棋盘角点, 不采集')
            return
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
        idx = len(self.samples)
        img_path = 'pose_%03d.png' % idx
        ann_path = 'annot_%03d.png' % idx
        cv2.imwrite(os.path.join(self.out_dir, img_path), self.image)
        if det.get('vis') is not None:
            cv2.imwrite(os.path.join(self.out_dir, ann_path), det['vis'])
        sample = {
            'image': img_path,
            'annotated': ann_path,
            'T_base_ee': T_ee.tolist(),
            'T_cam_board': det['T_cam_board'].tolist(),
            'K': self.K.tolist(),
            'D': self.D.tolist(),
            'reproj_px': det['reproj'],
            'max_reproj_px': det['max_reproj'],
            'n_corners': int(det['n_corners']),
            'pose_source': source,
            'end_pose_age_s': age,
            'stamp': self.image_stamp,
        }
        self.samples.append(sample)
        self.write_data()
        rospy.loginfo('[%02d] captured: reproj %.2fpx corners %d; '
                      'diversity min %.1fmm/%.1fdeg',
                      idx, det['reproj'], det['n_corners'],
                      -1 if dmin is None else dmin * 1000.0,
                      -1 if amin is None else amin)
        rospy.loginfo('     T_base_ee xyz=%s', np.round(T_ee[:3, 3], 4).tolist())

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
        rospy.loginfo('操作: 移动机械臂让板子完整可见, SPACE 采集, Q 结束')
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
                    self.capture(det)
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
                self.capture(det)
        self.write_data()
        if gui:
            cv2.destroyAllWindows()
        rospy.loginfo('采集结束: %d 个样本, 写入 %s', len(self.samples),
                      os.path.join(self.out_dir, 'poses.json'))
        if len(self.samples) < 6:
            rospy.logwarn('样本偏少; 建议至少 10-15 个, 旋转/平移都分散')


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
    HandEyeCapture(args).run()
