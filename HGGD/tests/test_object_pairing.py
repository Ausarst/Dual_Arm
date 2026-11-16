"""左右候选 QP 冒烟测试: cd HGGD && python3 -m unittest tests.test_object_pairing -v"""

import unittest

import numpy as np

from object_pairing import pair_object_candidates


class TestObjectPairing(unittest.TestCase):
    def test_synthetic_box(self):
        rng = np.random.RandomState(0)
        pts = []
        for x in (-0.08, 0.08):
            for _ in range(100):
                pts.append([x, rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03)])
        for y in (-0.03, 0.03):
            for _ in range(50):
                pts.append([rng.uniform(-0.08, 0.08), y, rng.uniform(-0.03, 0.03)])
        pts = np.asarray(pts)

        def cand(R, t, side):
            return {"translation": t, "rotation": R.tolist(), "width": 0.06,
                    "score": 0.8, "depth": 0.02, "height": 0.02, "side": side}

        left = [cand(np.eye(3), [-0.08, 0, 0], "left")]
        right = [cand(np.diag([-1.0, 1.0, -1.0]), [0.08, 0, 0], "right")]
        pairs = pair_object_candidates(
            left, right, pts, mass=1.0, mu=0.5, gravity=(0.0, 0.0, -9.81))
        self.assertGreaterEqual(len(pairs), 1)
        self.assertTrue(pairs[0].force.force_closure)


if __name__ == "__main__":
    unittest.main()
