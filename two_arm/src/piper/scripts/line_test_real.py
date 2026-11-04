#!/usr/bin/env python3
""" 真机直线段测试: A规划器逐点执行 vs 固件位姿模式基线 (带实测)

    两种执行模式(~mode):
      joint  : A规划器(LineQPPlanner)算关节航点 -> 按dts逐点发 /{arm_ns}/joint_ctrl_single
               (节点用 MOVE J + JointCtrl; 固件只做相邻航点间的关节插值, 末端贴直线)
      poscmd : 直接发一条 /{arm_ns}/pos_cmd (EndPoseCtrl), 由节点当前 move_mode 执行
               (0x00=MOVE P 固件规划, 已知走曲线; 0x02=MOVE L 固件直线)
               用于同一对位姿的基线对比: 静止时
                 rostopic pub -1 /{arm_ns}/move_mode std_msgs/Int32 "data: 2"

    测试段: P1 -> P2; 可选 当前->P1 (~setup) 与 P2->P1 (~return_home).
    两个模式都用 /{arm_ns}/joint_states_single 反馈 + 本机 URDF FK 计算:
        - 实测直线度(反馈末端到 P1-P2 线段的垂距, max/mean)
        - 实测终点误差(位置/姿态)
        - 最大跟踪滞后(反馈关节角 - 最近一条已发航点)
        - 实际用时; 若 ~csv 给出前缀则逐样本落盘
    另外订阅 /{arm_ns}/arm_status: 用固件 0x2A1 的 motion_status(0=到达) 作为到位
    判据之一, 并在运动过程中监控 arm_status 故障码(碰撞/奇异/超限等)立即中止.

    推荐流程(测试前用pos_cmd/示教把臂放到P1, 再测P1->P2):
        rosrun piper line_test_real.py _arm_ns:=arm1 _setup:=false \
            _p1:="[0.30,0.0,0.25,0.0,1.4838,0.0]" \
            _p2:="[0.30,0.0,0.32,0.0,1.4838,0.0]" \
            _mode:=joint _v_lin:=0.02 _qd_max:=0.5 _move_speed:=30

    参数(节点私有):
        ~arm_ns        臂命名空间, 默认arm1
        ~p1/~p2        起终点位姿 [x y z roll pitch yaw] (米/弧度, 臂基系)
        ~mode          joint(默认) | poscmd
        ~pos_mode      poscmd模式的MOVE模式: 0=MOVE P(默认,曲线), 2=MOVE L(直线)
        ~setup         true=先执行 当前->P1; 默认false(要求已在P1附近)
        ~return_home   true=P2->P1 原路返回; 默认true
        ~v_lin/~a_lin  末端线速度/加速度上限 (默认0.05/0.20, 首跑建议0.02)
        ~qd_max        关节速度上限 rad/s (默认1.0, 首跑建议0.5)
        ~move_speed    固件速度百分比0-100 (写进velocity[6], 默认30)
        ~sync          none(默认,按dts流式) | arrival(每点等反馈到位再发下一点)
        ~arrive_pos_tol / ~arrive_ori_tol  到位判据 (默认3mm / 0.03rad)
        ~arrive_timeout 到位等待上限 s (默认10)
        ~use_arrive_flag true=还要求固件motion_status=到达(默认false, 以FK容差为准)
        ~max_seg_len   单段长度上限 m (默认0.30, 超出需 ~allow_long:=true)
        ~csv           逐样本CSV前缀(空=不写), 每个测试段一个文件
        ~yes           true=跳过回车确认(仅供dry-run; 真机保持false)

    安全:
        每段执行前回车确认; 只发6关节不动夹爪; 首点发出2s内关节无变化则中止(未使能);
        固件报错立即停止发送. Ctrl-C只停止发送, 臂会走到最后一个已发航点;
        急停: rosservice call /{arm_ns}/stop_srv (0x150快速急停, 恢复需重新使能).
"""

import sys
import threading
import time

import numpy as np
import pinocchio as pin
import rospy
from sensor_msgs.msg import JointState
from scipy.spatial.transform import Rotation as SR

from piper_msgs.msg import PosCmd, PiperStatusMsg

from piper_kin import PiperKin, se3_from_xyzrpy
from motion_a_line_qp import LineQPPlanner

AUTO_YES = False

MODE_NAMES = {0: "MOVE P", 1: "MOVE J", 2: "MOVE L", 3: "MOVE C", 4: "MOVE M",
              5: "MOVE CPV"}

# 0x2A1 Byte1 机械臂状态; 示教相关(0x0B~0x0D)不算故障
FAULT_NAMES = {0x01: "急停", 0x02: "无解", 0x03: "奇异点", 0x04: "目标角度超限",
               0x05: "关节通信异常", 0x06: "关节抱闸未打开", 0x07: "碰撞",
               0x08: "拖动示教超速", 0x09: "关节状态异常", 0x0A: "其它异常",
               0x0E: "主控NTC过温", 0x0F: "释放电阻NTC过温"}


class ArmState:
    """关节反馈 + 固件状态 + 逐样本记录(供离线计算直线度/滞后)"""

    def __init__(self, arm_ns):
        self.arm_ns = arm_ns
        self._lock = threading.Lock()
        self.q = None
        self.q_stamp = None
        self.motion_status = None
        self.mode_feedback = None
        self.arm_status = None
        self.err_code = None
        self.status_seen = False
        self.recording = False
        self.samples = []          # [(t, q, cmd_q_or_None), ...]
        self.cmd_q = None

        rospy.Subscriber("/%s/joint_states_single" % arm_ns, JointState,
                         self._joint_cb, queue_size=1, tcp_nodelay=True)
        rospy.Subscriber("/%s/arm_status" % arm_ns, PiperStatusMsg,
                         self._status_cb, queue_size=1, tcp_nodelay=True)

    def _joint_cb(self, msg):
        q = np.asarray(msg.position[:6], dtype=float)
        if q.shape[0] != 6:
            return
        with self._lock:
            self.q = q
            self.q_stamp = rospy.get_time()
            if self.recording:
                self.samples.append(
                    (self.q_stamp, q.copy(),
                     None if self.cmd_q is None else self.cmd_q.copy()))

    def _status_cb(self, msg):
        with self._lock:
            self.motion_status = int(msg.motion_status)
            self.mode_feedback = int(msg.mode_feedback)
            self.arm_status = int(msg.arm_status)
            self.err_code = int(msg.err_code)
            self.status_seen = True

    def wait_q(self, timeout=5.0):
        t0 = time.time()
        while not rospy.is_shutdown():
            with self._lock:
                if self.q is not None:
                    return self.q.copy()
            if time.time() - t0 > timeout:
                raise RuntimeError("等待 %s/joint_states_single 超时" % self.arm_ns)
            rospy.sleep(0.02)
        raise RuntimeError("rospy shutdown")

    def get_q(self):
        with self._lock:
            return None if self.q is None else self.q.copy()

    def status_text(self):
        with self._lock:
            if not self.status_seen:
                return "无arm_status(仅按FK判到位)"
            mode = MODE_NAMES.get(self.mode_feedback, str(self.mode_feedback))
            arrive = "到达" if self.motion_status == 0 else "未到达"
            arm = FAULT_NAMES.get(self.arm_status, "正常" if self.arm_status == 0
                                  else "0x%02X" % self.arm_status)
            return "mode=%s, motion=%s, arm=%s" % (mode, arrive, arm)

    def fault(self):
        """返回故障名; 正常/示教状态返回None"""
        with self._lock:
            s = self.arm_status
        if s is None:
            return None
        return FAULT_NAMES.get(s)

    def start_recording(self, cmd_q=None):
        with self._lock:
            self.samples = []
            self.cmd_q = None if cmd_q is None else cmd_q.copy()
            self.recording = True

    def set_cmd(self, cmd_q):
        with self._lock:
            self.cmd_q = cmd_q.copy()

    def stop_recording(self):
        with self._lock:
            self.recording = False
            return list(self.samples)


def confirm(reminder):
    if AUTO_YES:
        rospy.loginfo("[auto-yes] %s", reminder)
        return
    try:
        a = input("[0退出] " + reminder)
    except EOFError:
        rospy.logerr("非交互终端且未设 ~yes:=true, 中止")
        sys.exit(1)
    if a.strip() == "0":
        rospy.signal_shutdown("user abort")
        sys.exit(0)


def make_joint_msg(q, speed):
    """只发6关节: position长度6 => 节点不下发夹爪; velocity长度7 => velocity[6]为速度"""
    m = JointState()
    m.header.stamp = rospy.Time.now()
    m.name = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
    m.position = [float(v) for v in q]
    m.velocity = [0.0] * 6 + [float(speed)]
    m.effort = [0.0] * 6
    return m


def make_poscmd(T, move_mode=0):
    p = PosCmd()
    p.x, p.y, p.z = [float(v) for v in T.translation]
    rpy = SR.from_matrix(T.rotation).as_euler('xyz')
    p.roll, p.pitch, p.yaw = [float(v) for v in rpy]
    p.gripper = -1.0
    p.mode1 = 1
    p.mode2 = int(move_mode)   # 节点按它覆盖本条命令的MOVE模式: 0=MOVE P, 2=MOVE L
    return p


def pose_err(kin, q, T_goal):
    T = kin.fk(q)
    perr = float(np.linalg.norm(T.translation - T_goal.translation))
    oerr = float(np.linalg.norm(pin.log3(T.rotation.T @ T_goal.rotation)))
    return perr, oerr


def wait_motion_started(state, q0, timeout=2.0, thresh=1e-3):
    """首点发出后确认关节真的动了(未使能/被block/速度过低都会卡住)"""
    t0 = time.time()
    while not rospy.is_shutdown():
        f = state.fault()
        if f:
            raise RuntimeError("固件报错: %s" % f)
        q = state.get_q()
        if q is not None and np.linalg.norm(q - q0) > thresh:
            return True
        if time.time() - t0 > timeout:
            return False
        rospy.sleep(0.02)
    return False


def wait_arrival(state, kin, T_goal, pos_tol, ori_tol, timeout, use_flag):
    """等到 FK 位姿进入容差 且 固件motion_status=到达, 连续稳定0.2s"""
    t0 = time.time()
    stable = 0
    perr = oerr = float('inf')
    while not rospy.is_shutdown():
        f = state.fault()
        if f:
            raise RuntimeError("固件报错: %s" % f)
        q = state.get_q()
        if q is not None:
            perr, oerr = pose_err(kin, q, T_goal)
            ms = state.motion_status
            ok_flag = (not use_flag) or (ms == 0)
            if perr <= pos_tol and oerr <= ori_tol and ok_flag:
                stable += 1
                if stable >= 10:
                    return True, perr, oerr, time.time() - t0
            else:
                stable = 0
        if time.time() - t0 > timeout:
            return False, perr, oerr, time.time() - t0
        rospy.sleep(0.02)
    return False, perr, oerr, time.time() - t0


def wait_joint(state, q_goal, tol=0.01, timeout=2.0):
    t0 = time.time()
    while not rospy.is_shutdown():
        q = state.get_q()
        if q is not None and np.linalg.norm(q - q_goal) < tol:
            return True
        if time.time() - t0 > timeout:
            return False
        rospy.sleep(0.01)
    return False


def stream_joint(state, pub, traj, dts, speed, sync):
    """按 dts 逐点发关节; sync=arrival 时每点等反馈到位再发下一点

    启动检测: 不能只看第一个微航点(可能被固件死区/反向间隙吃掉, 回程尤其常见);
    连续发送 >=2s 后若关节相对起点仍无变化, 才判定未使能/block/卡住并中止。
    """
    t_next = rospy.get_time()
    q0 = traj[0]
    t_send = rospy.get_time()
    checked = False
    for i, (q, dt) in enumerate(zip(traj[1:], dts)):
        state.set_cmd(q)
        pub.publish(make_joint_msg(q, speed))
        if sync == 'arrival':
            if not wait_joint(state, q, tol=0.01, timeout=max(3.0 * dt, 1.0)):
                rospy.logwarn("航点%d 到达同步超时(继续)", i)
            t_next = rospy.get_time()
        else:
            t_next += dt
            sleep_t = t_next - rospy.get_time()
            if sleep_t > 0:
                rospy.sleep(sleep_t)
        if (not checked) and (rospy.get_time() - t_send >= 2.0):
            q_now = state.get_q()
            if q_now is None or np.linalg.norm(q_now - q0) < 1e-3:
                raise RuntimeError(
                    "连续发送2s后关节仍无变化: 检查使能/block_arm/固件速度(是否接触)")
            checked = True
        f = state.fault()
        if f:
            raise RuntimeError("固件报错: %s" % f)
    if not checked:
        q_now = state.get_q()
        if q_now is None or np.linalg.norm(q_now - q0) < 1e-3:
            raise RuntimeError(
                "整段发送后关节仍无变化: 检查使能/block_arm/固件速度(是否接触)")


def measure(samples, kin, T_start, T_goal, q_end):
    """由反馈样本计算直线度/终点误差/跟踪滞后"""
    if not samples:
        return None
    ts = np.array([s[0] for s in samples])
    Q = np.array([s[1] for s in samples])
    P = np.array([kin.fk(q).translation for q in Q])
    p0 = T_start.translation
    d = T_goal.translation - p0
    L = float(np.linalg.norm(d))
    if L > 1e-6:
        u = d / L
        proj = p0 + np.outer(np.clip((P - p0) @ u, 0.0, L), u)
        dev = np.linalg.norm(P - proj, axis=1)
    else:
        dev = np.zeros(len(P))
    lags = [float(np.linalg.norm(s[1] - s[2])) for s in samples if s[2] is not None]
    perr, oerr = pose_err(kin, q_end, T_goal)
    return {"max_dev": float(dev.max()), "mean_dev": float(dev.mean()),
            "perr": perr, "oerr": oerr,
            "max_lag": max(lags) if lags else 0.0,
            "n": len(samples), "duration": float(ts[-1] - ts[0])}


def save_csv(path, samples, kin):
    if not path or not samples:
        return
    rows = []
    for t, q, cmd in samples:
        xyz = kin.fk(q).translation
        lag = float(np.linalg.norm(q - cmd)) if cmd is not None else -1.0
        rows.append([t, xyz[0], xyz[1], xyz[2], *q.tolist(), lag])
    np.savetxt(path, np.array(rows), delimiter=',',
               header='t,x,y,z,q1,q2,q3,q4,q5,q6,lag_rad', comments='')
    rospy.loginfo("样本已写: %s (%d行)", path, len(rows))


def log_measured(label, m, state):
    if m is None:
        rospy.logwarn("[%s] 无反馈样本, 无法计算实测", label)
        return
    rospy.loginfo("[%s] 实测直线度: max %.2f mm, mean %.2f mm",
                  label, m["max_dev"] * 1000.0, m["mean_dev"] * 1000.0)
    rospy.loginfo("[%s] 实测终点: pos %.2f mm / ori %.4f rad; "
                  "最大跟踪滞后 %.3f rad; 样本%d; 用时 %.2fs; 固件[%s]",
                  label, m["perr"] * 1000.0, m["oerr"], m["max_lag"],
                  m["n"], m["duration"], state.status_text())
    if m["max_dev"] > 0.01:
        rospy.logwarn("[%s] 直线度偏差 >10mm", label)


def run_joint_segment(state, kin, planner, pub, T_goal, label,
                      speed, sync, pos_tol, ori_tol, timeout, use_flag, csv_prefix):
    q0 = state.wait_q()
    T0 = kin.fk(q0)
    traj, dts, stats = planner.plan(q0, T_goal)
    rospy.loginfo("[%s] 规划: %d航点 %.2fs 规划直线度%.5fm 终点pos%.4fm/%.4frad "
                  "最大步长%.3frad", label, stats["steps"], stats["duration"],
                  stats["max_line_deviation"], stats["final_pos_err"],
                  stats["final_ori_err"], stats["max_dq"])
    rospy.loginfo("[%s] 起 %s -> 目标 %s; 固件[%s]", label,
                  np.round(T0.translation, 4), np.round(T_goal.translation, 4),
                  state.status_text())
    confirm("%s 回车执行: " % label)

    state.start_recording(traj[1])
    try:
        stream_joint(state, pub, traj, dts, speed, sync)
        ok, perr, oerr, elapsed = wait_arrival(
            state, kin, T_goal, pos_tol, ori_tol, timeout, use_flag)
    finally:
        samples = state.stop_recording()
    if not ok:
        rospy.logerr("[%s] 到位超时/未进入容差: pos %.2fmm ori %.4frad (%.2fs)",
                     label, perr * 1000.0, oerr, elapsed)
    q_end = state.wait_q()
    m = measure(samples, kin, T0, T_goal, q_end)
    log_measured(label, m, state)
    if csv_prefix:
        save_csv("%s_%s.csv" % (csv_prefix, label), samples, kin)
    return ok


def run_poscmd_segment(state, kin, pub, T_goal, label,
                       pos_tol, ori_tol, timeout, use_flag, csv_prefix, pos_mode):
    q0 = state.wait_q()
    T0 = kin.fk(q0)
    rospy.loginfo("[%s] 起 %s -> 目标 %s; 本条pos_cmd mode2=%d (%s); 固件[%s]",
                  label, np.round(T0.translation, 4),
                  np.round(T_goal.translation, 4), pos_mode,
                  "MOVE L直线" if pos_mode == 2 else "MOVE P曲线",
                  state.status_text())
    confirm("%s 回车执行(单条pos_cmd): " % label)

    state.start_recording()
    try:
        pub.publish(make_poscmd(T_goal, pos_mode))
        if not wait_motion_started(state, q0):
            raise RuntimeError(
                "pos_cmd发出2s内关节无变化: 检查使能/block_arm/固件是否接受该模式/目标")
        ok, perr, oerr, elapsed = wait_arrival(
            state, kin, T_goal, pos_tol, ori_tol, timeout, use_flag)
    finally:
        samples = state.stop_recording()
    if not ok:
        rospy.logerr("[%s] 到位超时/未进入容差: pos %.2fmm ori %.4frad (%.2fs)",
                     label, perr * 1000.0, oerr, elapsed)
    q_end = state.wait_q()
    m = measure(samples, kin, T0, T_goal, q_end)
    log_measured(label, m, state)
    if csv_prefix:
        save_csv("%s_%s.csv" % (csv_prefix, label), samples, kin)
    return ok


def verify_start(state, kin, T_expected, tol_pos=0.02, tol_ori=0.10):
    """~setup=false 时确认臂已在P1附近, 防止误把长距离直线当测试段"""
    q = state.wait_q()
    T = kin.fk(q)
    perr = float(np.linalg.norm(T.translation - T_expected.translation))
    oerr = float(np.linalg.norm(pin.log3(T.rotation.T @ T_expected.rotation)))
    rospy.loginfo("当前位姿 %s, 距P1 pos %.1fmm / ori %.3frad",
                  np.round(T.translation, 4), perr * 1000.0, oerr)
    if perr > tol_pos or oerr > tol_ori:
        raise RuntimeError(
            "当前不在P1附近(%.1fmm/%.3frad), 请先用pos_cmd/示教就位, "
            "或设 ~setup:=true 让A规划器先走 当前->P1" % (perr * 1000.0, oerr))


def main():
    global AUTO_YES
    rospy.init_node("line_test_real", anonymous=True)
    arm_ns = rospy.get_param("~arm_ns", "arm1")
    p1 = [float(v) for v in rospy.get_param("~p1", [0.30, 0.0, 0.25, 0.0, 1.4838, 0.0])]
    p2 = [float(v) for v in rospy.get_param("~p2", [0.30, 0.0, 0.32, 0.0, 1.4838, 0.0])]
    mode = str(rospy.get_param("~mode", "joint")).lower()
    pos_mode = int(rospy.get_param("~pos_mode", 0))
    setup = bool(rospy.get_param("~setup", False))
    return_home = bool(rospy.get_param("~return_home", True))
    v_lin = float(rospy.get_param("~v_lin", 0.05))
    a_lin = float(rospy.get_param("~a_lin", 0.20))
    qd_max = float(rospy.get_param("~qd_max", 1.0))
    move_speed = int(rospy.get_param("~move_speed", 30))
    sync = str(rospy.get_param("~sync", "none")).lower()
    pos_tol = float(rospy.get_param("~arrive_pos_tol", 0.003))
    ori_tol = float(rospy.get_param("~arrive_ori_tol", 0.03))
    timeout = float(rospy.get_param("~arrive_timeout", 10.0))
    use_arrive_flag = bool(rospy.get_param("~use_arrive_flag", False))
    max_seg_len = float(rospy.get_param("~max_seg_len", 0.30))
    allow_long = bool(rospy.get_param("~allow_long", False))
    csv_prefix = str(rospy.get_param("~csv", ""))
    AUTO_YES = bool(rospy.get_param("~yes", False))

    if mode not in ("joint", "poscmd"):
        rospy.logerr("~mode 只能是 joint/poscmd, 收到 %s", mode)
        return 2
    if sync not in ("none", "arrival"):
        rospy.logerr("~sync 只能是 none/arrival, 收到 %s", sync)
        return 2
    if pos_mode not in (0, 2):
        rospy.logerr("~pos_mode 只能是 0(MOVE P)/2(MOVE L), 收到 %d", pos_mode)
        return 2

    kin = PiperKin()
    state = ArmState(arm_ns)
    state.wait_q(5.0)
    pub_joint = rospy.Publisher("/%s/joint_ctrl_single" % arm_ns,
                                JointState, queue_size=1)
    pub_pos = rospy.Publisher("/%s/pos_cmd" % arm_ns, PosCmd, queue_size=1)
    planner = LineQPPlanner(kin, v_lin=v_lin, a_lin=a_lin, qd_max=qd_max)
    rospy.sleep(0.2)

    T1 = se3_from_xyzrpy(p1[:3], p1[3:])
    T2 = se3_from_xyzrpy(p2[:3], p2[3:])
    seg = float(np.linalg.norm(T2.translation - T1.translation))
    rospy.loginfo("臂=%s 模式=%s P1=%s P2=%s", arm_ns, mode, p1, p2)
    rospy.loginfo("v_lin=%.2f a_lin=%.2f qd_max=%.1f move_speed=%d sync=%s 段长=%.3fm",
                  v_lin, a_lin, qd_max, move_speed, sync, seg)
    rospy.loginfo("固件状态: %s", state.status_text())
    if mode == "poscmd":
        rospy.loginfo("poscmd模式: 本条命令携带 mode2=%d (%s), 不依赖节点缓存",
                      pos_mode, "MOVE L" if pos_mode == 2 else "MOVE P")
    if seg > max_seg_len and not allow_long:
        rospy.logerr("测试段 %.3fm 超过 max_seg_len %.3fm; 确需执行请加 ~allow_long:=true",
                     seg, max_seg_len)
        return 2

    use_flag = use_arrive_flag and state.status_seen
    if use_arrive_flag and not state.status_seen:
        rospy.logwarn("要求了 ~use_arrive_flag 但未收到 arm_status, 退化为仅FK容差")

    confirm("参数确认(臂已使能、周围清空), 回车开始: ")

    if setup:
        q_now = state.get_q()
        d_setup = float(np.linalg.norm(kin.fk(q_now).translation - T1.translation))
        rospy.loginfo("setup段长度 %.3fm (上限 %.3fm)", d_setup, max_seg_len)
        if d_setup > max_seg_len and not allow_long:
            rospy.logerr("setup段超过 max_seg_len; 确需执行请加 ~allow_long:=true")
            return 2
        if mode == "joint":
            ok_setup = run_joint_segment(state, kin, planner, pub_joint, T1, "setup",
                                         move_speed, sync, pos_tol, ori_tol, timeout,
                                         use_flag, csv_prefix)
        else:
            ok_setup = run_poscmd_segment(state, kin, pub_pos, T1, "setup",
                                          pos_tol, ori_tol, timeout, use_flag,
                                          csv_prefix, pos_mode)
        if not ok_setup:
            rospy.logerr("setup段未正常到位, 中止")
            return 1
    else:
        verify_start(state, kin, T1)

    ok = False
    if mode == "joint":
        ok = run_joint_segment(state, kin, planner, pub_joint, T2, "P1-P2",
                               move_speed, sync, pos_tol, ori_tol, timeout,
                               use_flag, csv_prefix)
    else:
        ok = run_poscmd_segment(state, kin, pub_pos, T2, "P1-P2",
                                pos_tol, ori_tol, timeout, use_flag,
                                csv_prefix, pos_mode)
    if not ok:
        rospy.logerr("测试段未正常到位, 不再执行返回段")
        return 1

    if return_home:
        if mode == "joint":
            run_joint_segment(state, kin, planner, pub_joint, T1, "P2-P1",
                              move_speed, sync, pos_tol, ori_tol, timeout,
                              use_flag, csv_prefix)
        else:
            run_poscmd_segment(state, kin, pub_pos, T1, "P2-P1",
                               pos_tol, ori_tol, timeout, use_flag,
                               csv_prefix, pos_mode)

    rospy.loginfo("全部段完成")
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except RuntimeError as ex:
        rospy.logerr("中止: %s", ex)
        sys.exit(1)
    except KeyboardInterrupt:
        rospy.logwarn("Ctrl-C: 已停止发送; 臂会停在最后一个已发航点. "
                      "急停: rosservice call /stop_srv")
        sys.exit(130)
