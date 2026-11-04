#!/usr/bin/env python3
"""Repeatability check for hand-eye data.

Uses a FIXED X (rough mount by default, or a handeye.yaml) and reports
T_base_board_i = T_base_ee_i @ X @ T_cam_board_i for every sample.

Usage:
  python3 handeye_repeat_check.py --data calib_data/handeye_xxx
  python3 handeye_repeat_check.py --data ... --x .../handeye.yaml
  python3 handeye_repeat_check.py --data ... --groups 5

Capture plan:
  group 1: same pose, no robot motion, 5 captures       -> camera/board noise
  group 2: move away, return to same pose, 5 captures   -> robot repeatability
  group 3: approach same pose from another direction, 5 -> backlash/IK branch
Keep the order in poses.json; --groups 5 splits sequentially.
"""
import argparse
import os
import sys

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as SR

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import handeye_solve as hs


def rough_x(meta):
    edge = np.array(meta['T_cam_link_optical'], dtype=float)
    mount = np.eye(4)
    mount[:3, :3] = SR.from_euler('xyz', [0.0, -np.pi / 2.0, 0.0]).as_matrix()
    mount[:3, 3] = [-0.055, 0.0, 0.060]
    return mount @ edge


def load_x(path, meta):
    if path:
        with open(path) as f:
            y = yaml.safe_load(f)
        return np.array(y['T_link6_optical'], dtype=float), 'yaml:%s' % path
    return rough_x(meta), 'rough mount [-0.055,0,0.06] + optical edge'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='directory containing poses.json')
    ap.add_argument('--x', default='', help='handeye.yaml; default = rough mount')
    ap.add_argument('--groups', type=int, default=0,
                    help='split sequentially into N groups (e.g. 5)')
    args = ap.parse_args()

    meta, samples, T_be, T_cb = hs.load_data(args.data)
    X, xname = load_x(args.x, meta)
    Ts = hs.board_poses(T_be, X, T_cb)
    n = len(Ts)
    t = Ts[:, :3, 3]
    Rs = Ts[:, :3, :3]
    t_mean = t.mean(axis=0)
    R_mean = SR.from_matrix(Rs).mean().as_matrix()

    print('data: %s' % args.data)
    print('samples: %d   X: %s' % (n, xname))
    print('board mean in base: [%.4f, %.4f, %.4f] m' % tuple(t_mean))
    print('')
    print(' idx      dt(mm)   dr(deg)   board xyz (m)')
    for i in range(n):
        dt = np.linalg.norm(t[i] - t_mean) * 1000.0
        dr = hs.rot_angle_deg(R_mean.T @ Rs[i])
        print('%3d   %8.3f  %8.3f   [% .4f, % .4f, % .4f]' %
              (i, dt, dr, t[i, 0], t[i, 1], t[i, 2]))

    sp = hs.spread(Ts)
    print('\noverall relative-to-mean: trans max %.3f mm  rot max %.3f deg' %
          (sp['trans_max_mm'], sp['rot_max_deg']))
    print('overall pairwise:         trans max %.3f mm  rot max %.3f deg' %
          (sp['pair_trans_max_mm'], sp['pair_rot_max_deg']))

    if args.groups and args.groups > 0:
        print('\nsequential groups of %d:' % args.groups)
        groups = []
        for start in range(0, n, args.groups):
            idx = list(range(start, min(start + args.groups, n)))
            if len(idx) < 2:
                continue
            g = Ts[idx]
            g_mean = g[:, :3, 3].mean(axis=0)
            g_R = SR.from_matrix(g[:, :3, :3]).mean().as_matrix()
            dt = np.linalg.norm(g[:, :3, 3] - g_mean, axis=1) * 1000.0
            dr = np.array([hs.rot_angle_deg(g_R.T @ R) for R in g[:, :3, :3]])
            groups.append((idx, g_mean, g_R))
            print('  group %s: within trans max %.3f mm, rot max %.3f deg' %
                  (idx, dt.max(), dr.max()))
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                ia, ta, Ra = groups[a]
                ib, tb, Rb = groups[b]
                dt = np.linalg.norm(ta - tb) * 1000.0
                dr = hs.rot_angle_deg(Ra.T @ Rb)
                print('  group %s vs %s: dtrans %.3f mm, drot %.3f deg' %
                      (ia, ib, dt, dr))

    print('\nInterpretation:')
    print('  same pose / no motion: within group should be <0.5mm / 0.05deg')
    print('  move away and return: within group <1-2mm / 0.2deg is good;')
    print('                        >3mm means robot/backlash/mount/board problem')
    print('  group mean differences >3mm: same-pose error, not hand-eye solver')
    print('  (X is fixed here; changing X only moves the whole cloud, not its size)')


if __name__ == '__main__':
    main()
