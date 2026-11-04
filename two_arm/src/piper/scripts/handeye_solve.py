#!/usr/bin/env python3
""" 手眼标定解算端 (eye-in-hand): 读 handeye_calib.py 的 poses.json

    求解 AX=XB:
        T_base_board = T_base_ee_i · X · T_cam_board_i   (对所有 i 恒定)
        X = T_link6_optical (相机在 link6 下的位姿)

    用法:
        python3 handeye_solve.py --data calib_data/handeye_20261030_150000
        # 可选: --method park --invert auto --loo
        # 可选: --optical-edge x y z roll pitch yaw   (T_cam_link_optical, m/rad)
        #        不给则用 poses.json 里采集时查到的 TF; 再没有就只输出 X

    输出:
        <data>/handeye.yaml
        - T_link6_optical, T_link6_cam_link (若已知光学边), xyz/rpy
        - 板子在 base 下的离散度 (验收 <3mm / 0.5deg)
        - 各方法对比、可选 leave-one-out 留出验证

    注意:
        - 两块绝对位姿 = 一组相对运动, AX=XB 旋转/平移各有一个自由分量,
          一般不能唯一解; 至少 3 个绝对位姿(两组不同转轴), 实际 10-25 个。
        - OpenCV 返回的是 camera->gripper; 本脚本会同时评估 X 和 inv(X),
          以“板子在 base 下最恒定”为准, 自动选正确方向。
"""

import argparse
import datetime
import json
import os

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as SR

METHODS = {
    'tsai': cv2.CALIB_HAND_EYE_TSAI,
    'park': cv2.CALIB_HAND_EYE_PARK,
    'horaud': cv2.CALIB_HAND_EYE_HORAUD,
    'andreff': cv2.CALIB_HAND_EYE_ANDREFF,
    'daniilidis': cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def rot_angle_deg(R):
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def load_data(data_dir):
    path = os.path.join(data_dir, 'poses.json')
    with open(path) as f:
        blob = json.load(f)
    meta = blob.get('meta', {})
    samples = []
    for s in blob.get('samples', []):
        if s.get('T_base_ee') is None or s.get('T_cam_board') is None:
            continue
        samples.append(s)
    if len(samples) < 3:
        raise RuntimeError('有效样本只有 %d 个; AX=XB 唯一解至少需要 3 个绝对位姿'
                           ' (两组不同转轴), 建议 10-25 个' % len(samples))
    T_be = np.array([s['T_base_ee'] for s in samples], dtype=float)
    T_cb = np.array([s['T_cam_board'] for s in samples], dtype=float)
    return meta, samples, T_be, T_cb


def solve_cv(T_be, T_cb, method):
    R_g2b = T_be[:, :3, :3]
    t_g2b = T_be[:, :3, 3]
    R_t2c = T_cb[:, :3, :3]
    t_t2c = T_cb[:, :3, 3]
    R, t = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=method)
    X = np.eye(4)
    X[:3, :3] = R
    X[:3, 3] = np.asarray(t).ravel()
    return X


def board_poses(T_be, X, T_cb):
    return np.array([T_be[i] @ X @ T_cb[i] for i in range(len(T_be))])


def spread(Ts):
    """板子在 base 下的离散度: 相对均值, 以及两两最大"""
    n = len(Ts)
    t = Ts[:, :3, 3]
    t_mean = t.mean(axis=0)
    t_err = np.linalg.norm(t - t_mean, axis=1)
    Rs = Ts[:, :3, :3]
    try:
        R_mean = SR.from_matrix(Rs).mean().as_matrix()
    except Exception:
        R_mean = Rs[0]
    r_err = np.array([rot_angle_deg(R_mean.T @ R) for R in Rs])
    pair_t = 0.0
    pair_r = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            pair_t = max(pair_t, float(np.linalg.norm(t[i] - t[j])))
            pair_r = max(pair_r, rot_angle_deg(Rs[i].T @ Rs[j]))
    return {
        'trans_std_mm': float(t_err.std() * 1000.0),
        'trans_max_mm': float(t_err.max() * 1000.0),
        'rot_std_deg': float(r_err.std()),
        'rot_max_deg': float(r_err.max()),
        'pair_trans_max_mm': pair_t * 1000.0,
        'pair_rot_max_deg': pair_r,
    }


def score(sp):
    # 归一化到验收线 (3mm / 0.5deg), 越小越好
    return sp['trans_max_mm'] / 3.0 + sp['rot_max_deg'] / 0.5


def evaluate(T_be, T_cb, X):
    Ts = board_poses(T_be, X, T_cb)
    sp = spread(Ts)
    return Ts, sp


def solve_best(T_be, T_cb, method_name='auto', invert='auto'):
    names = list(METHODS) if method_name == 'auto' else [method_name]
    if method_name != 'auto' and method_name not in METHODS:
        raise RuntimeError('未知方法 %s; 可选 %s' % (method_name, list(METHODS)))
    results = []
    for name in names:
        try:
            X = solve_cv(T_be, T_cb, METHODS[name])
        except Exception as e:
            results.append({'method': name, 'ok': False, 'error': str(e)})
            continue
        if not np.all(np.isfinite(X)):
            results.append({'method': name, 'ok': False, 'error': 'non-finite'})
            continue
        for inv in (False, True):
            if invert == 'auto' or (invert is True) == inv:
                Xc = np.linalg.inv(X) if inv else X
                Ts, sp = evaluate(T_be, T_cb, Xc)
                results.append({'method': name, 'ok': True, 'inverted': inv,
                                'X': Xc, 'spread': sp, 'score': score(sp)})
    good = [r for r in results if r.get('ok')]
    if not good:
        raise RuntimeError('所有方法都失败: %s' % results)
    best = min(good, key=lambda r: r['score'])
    return best, results


def loo_check(T_be, T_cb, method_name, inverted):
    n = len(T_be)
    if n < 5:
        return None
    errs_t = []
    errs_r = []
    for i in range(n):
        idx = [j for j in range(n) if j != i]
        X = solve_cv(T_be[idx], T_cb[idx], METHODS[method_name])
        if inverted:
            X = np.linalg.inv(X)
        Ts_train = board_poses(T_be[idx], X, T_cb[idx])
        t_mean = Ts_train[:, :3, 3].mean(axis=0)
        try:
            R_mean = SR.from_matrix(Ts_train[:, :3, :3]).mean().as_matrix()
        except Exception:
            R_mean = Ts_train[0, :3, :3]
        T_pred = T_be[i] @ X @ T_cb[i]
        errs_t.append(float(np.linalg.norm(T_pred[:3, 3] - t_mean) * 1000.0))
        errs_r.append(rot_angle_deg(R_mean.T @ T_pred[:3, :3]))
    return {'mean_trans_mm': float(np.mean(errs_t)),
            'max_trans_mm': float(np.max(errs_t)),
            'mean_rot_deg': float(np.mean(errs_r)),
            'max_rot_deg': float(np.max(errs_r))}


def parse_optical_edge(s):
    if s is None:
        return None
    v = [float(x) for x in s]
    if len(v) != 6:
        raise RuntimeError('--optical-edge 需要 6 个数: x y z roll pitch yaw (m/rad)')
    T = np.eye(4)
    T[:3, :3] = SR.from_euler('xyz', v[3:]).as_matrix()
    T[:3, 3] = v[:3]
    return T


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--method', default='auto')
    p.add_argument('--invert', choices=['auto', 'true', 'false'], default='auto')
    p.add_argument('--optical-edge', nargs=6, default=None,
                   help='T_cam_link_optical: x y z roll pitch yaw (m/rad)')
    p.add_argument('--out', default=None)
    p.add_argument('--loo', action='store_true')
    p.add_argument('--max-trans-mm', type=float, default=3.0)
    p.add_argument('--max-rot-deg', type=float, default=0.5)
    args = p.parse_args()

    invert = {'auto': 'auto', 'true': True, 'false': False}[args.invert]
    meta, samples, T_be, T_cb = load_data(args.data)
    n = len(T_be)
    print('samples: %d  data: %s' % (n, args.data))
    print('board: %s' % meta.get('board'))

    best, results = solve_best(T_be, T_cb, args.method, invert)
    X = best['X']
    print('\n候选:')
    for r in results:
        if r.get('ok'):
            sp = r['spread']
            print('  %-10s inv=%-5s score=%.3f  trans_max=%.2fmm rot_max=%.3fdeg'
                  % (r['method'], r['inverted'], r['score'],
                     sp['trans_max_mm'], sp['rot_max_deg']))
        else:
            print('  %-10s FAIL %s' % (r['method'], r.get('error')))

    print('\n选中: %s  inverted=%s' % (best['method'], best['inverted']))
    sp = best['spread']
    print('板子离散度: trans std/max = %.2f / %.2f mm; rot std/max = %.3f / %.3f deg'
          % (sp['trans_std_mm'], sp['trans_max_mm'], sp['rot_std_deg'],
             sp['rot_max_deg']))
    print('            两两最大: %.2f mm / %.3f deg'
          % (sp['pair_trans_max_mm'], sp['pair_rot_max_deg']))
    print('T_link6_optical:\n%s' % np.array2string(X, precision=6, suppress_small=True))

    T_edge = parse_optical_edge(args.optical_edge)
    if T_edge is None and meta.get('T_cam_link_optical') is not None:
        T_edge = np.array(meta['T_cam_link_optical'], dtype=float)
        print('使用 poses.json 里的 T_cam_link_optical')
    mount = None
    if T_edge is not None:
        mount = X @ np.linalg.inv(T_edge)
        xyz = mount[:3, 3]
        rpy = SR.from_matrix(mount[:3, :3]).as_euler('xyz')
        print('T_link6_cam_link:')
        print('  xyz  (m)   = [%.6f, %.6f, %.6f]' % tuple(xyz))
        print('  rpy  (rad) = [%.6f, %.6f, %.6f]' % tuple(rpy))
        print('  rpy  (deg) = [%.3f, %.3f, %.3f]' % tuple(np.degrees(rpy)))
    else:
        print('未提供 T_cam_link_optical: 只输出 X; 采集时若 TF 不通, '
              '用 --optical-edge 补')

    loo = None
    if args.loo:
        loo = loo_check(T_be, T_cb, best['method'], best['inverted'])
        if loo:
            print('leave-one-out: trans mean/max %.2f/%.2f mm, rot mean/max %.3f/%.3f deg'
                  % (loo['mean_trans_mm'], loo['max_trans_mm'],
                     loo['mean_rot_deg'], loo['max_rot_deg']))

    out = args.out or os.path.join(args.data, 'handeye.yaml')
    blob = {
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
        'data': os.path.abspath(args.data),
        'n_samples': n,
        'board': meta.get('board'),
        'method': best['method'],
        'inverted': bool(best['inverted']),
        'T_link6_optical': X.tolist(),
        'spread': sp,
        'methods': [{k: v for k, v in r.items()
                     if k not in ('X', 'spread')} for r in results],
        'T_cam_link_optical': None if T_edge is None else T_edge.tolist(),
        'T_link6_cam_link': None if mount is None else mount.tolist(),
        'mount_xyz_m': None if mount is None else mount[:3, 3].tolist(),
        'mount_rpy_rad': None if mount is None else
        SR.from_matrix(mount[:3, :3]).as_euler('xyz').tolist(),
        'mount_rpy_deg': None if mount is None else
        SR.from_matrix(mount[:3, :3]).as_euler('xyz', degrees=True).tolist(),
        'loo': loo,
        'samples': [{'image': s.get('image'), 'reproj_px': s.get('reproj_px'),
                     'n_corners': s.get('n_corners')} for s in samples],
    }
    with open(out, 'w') as f:
        yaml.safe_dump(blob, f, sort_keys=False)
    print('\n写入: %s' % out)

    ok = (sp['trans_max_mm'] <= args.max_trans_mm and
          sp['rot_max_deg'] <= args.max_rot_deg)
    if ok:
        print('PASS: 板子离散度在 %.1fmm / %.2fdeg 内' %
              (args.max_trans_mm, args.max_rot_deg))
    else:
        print('WARN: 离散度超过 %.1fmm / %.2fdeg; 补采/剔除离群样本或增加姿态多样性'
              % (args.max_trans_mm, args.max_rot_deg))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
