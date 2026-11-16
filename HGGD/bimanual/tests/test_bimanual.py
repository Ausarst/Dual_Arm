"""最小回归测试: python3 -m unittest bimanual.tests.test_bimanual -v"""

import unittest

import numpy as np

from bimanual.demo_pairing import make_box_points, make_grasps
from bimanual.force_closure import ForceClosureConfig, gravity_wrench, solve_force_closure
from bimanual.geometry import GraspGeometry, grasp_nominal_contacts
from bimanual.pairing import PairingConfig, generate_pairs


def _T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


class TestForceClosure(unittest.TestCase):
    def test_gravity_wrench(self):
        w = gravity_wrench(2.0, [0, 0, -9.81])
        np.testing.assert_allclose(w, [0, 0, -19.62, 0, 0, 0])

    def test_good_pair(self):
        # 盒子左右两侧对夹: 法向 ±y, 摩擦沿 z 抗重力
        Rl = np.eye(3)
        Rr = np.diag([-1.0, 1.0, -1.0])
        g1 = GraspGeometry(_T(Rl, [-0.2, 0, 0]), width=0.2)
        g2 = GraspGeometry(_T(Rr, [0.2, 0, 0]), width=0.2)
        p1, n1 = grasp_nominal_contacts(g1)
        p2, n2 = grasp_nominal_contacts(g2)
        res = solve_force_closure(
            np.vstack([p1, p2]), np.vstack([n1, n2]), 2.0, [0, 0, -9.81],
            ForceClosureConfig(mu=0.5),
        )
        self.assertTrue(res.ok)
        self.assertTrue(res.force_closure)
        self.assertLess(res.residual, 0.2)
        self.assertGreater(res.sigma_min, 0.05)

    def test_same_direction_normals_fail(self):
        # 两个抓取在同一侧, 且法向同向: 无法抵消 y 向合力
        R = np.eye(3)
        g1 = GraspGeometry(_T(R, [-0.2, 0.05, 0]), width=0.1)
        g2 = GraspGeometry(_T(R, [-0.2, -0.05, 0]), width=0.1)
        p1, _ = grasp_nominal_contacts(g1)
        p2, _ = grasp_nominal_contacts(g2)
        normals = np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0]], dtype=float)
        res = solve_force_closure(
            np.vstack([p1, p2]), normals, 1.0, [0, 0, -9.81],
            ForceClosureConfig(mu=0.5),
        )
        self.assertFalse(res.force_closure)

    def test_offset_com_needs_asymmetric_load(self):
        Rl = np.eye(3)
        Rr = np.diag([-1.0, 1.0, -1.0])
        g1 = GraspGeometry(_T(Rl, [-0.2, 0, 0]), width=0.2)
        g2 = GraspGeometry(_T(Rr, [0.2, 0, 0]), width=0.2)
        p1, n1 = grasp_nominal_contacts(g1)
        p2, n2 = grasp_nominal_contacts(g2)
        com = np.array([0.05, 0.0, 0.0])
        res = solve_force_closure(
            np.vstack([p1, p2]) - com, np.vstack([n1, n2]), 2.0, [0, 0, -9.81],
            ForceClosureConfig(mu=0.5),
        )
        self.assertTrue(res.force_closure)
        # 质心偏左, 左臂应少承担; 不应强行 50/50
        self.assertGreater(res.load_balance, 0.1)


class TestPairing(unittest.TestCase):
    def test_demo_scene(self):
        pts, nrm = make_box_points(per_face=80)
        grasps = make_grasps()
        cfg = PairingConfig(
            mass=1.0, mu=0.5, gravity=(0, 0, -9.81),
            min_sep=0.08, max_sep=0.25, top_pairs=10, diversity_dist=0.02,
        )
        pairs = generate_pairs(grasps, points=pts, normals=nrm, com=np.zeros(3), cfg=cfg)
        self.assertGreaterEqual(len(pairs), 1)
        for p in pairs:
            self.assertTrue(p.force.force_closure)
            self.assertEqual(p.contacts.shape, (4, 3))


class TestTorqueObserver(unittest.TestCase):
    def test_momentum_observer_converges(self):
        try:
            import sys, os
            sys.path.insert(0, os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "..", "..",
                             "two_arm", "src", "piper", "scripts")))
            from piper_kin import PiperKin
            from bimanual.torque import simulate_observer_check
        except Exception as exc:
            self.skipTest("pinocchio/PiperKin 不可用: %s" % exc)
        pk = PiperKin()
        q = np.array([0.2, 0.8, -0.7, 0.1, 0.3, 0.2])
        F = np.array([0.0, 0.0, -9.81, 0.2, 0.1, 0.0])
        r, tau_ext = simulate_observer_check(pk.model, q, np.zeros(6), F,
                                            dt=1e-3, steps=3000, K=80.0)
        np.testing.assert_allclose(r, tau_ext, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
