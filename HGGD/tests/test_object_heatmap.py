"""纯函数测试: cd HGGD && python3 -m unittest tests.test_object_heatmap -v"""

import unittest

import numpy as np
import torch

from object_heatmap import center_to_heatmap, mask_to_heatmap, split_heatmap


class TestObjectHeatmap(unittest.TestCase):
    def setUp(self):
        self.H, self.W = 720, 1280
        self.mask = np.zeros((self.H, self.W), dtype=bool)
        self.mask[200:500, 300:900] = True
        self.hm_w, self.hm_h = 640, 360

    def test_mask_to_heatmap_shape(self):
        m = mask_to_heatmap(self.mask, self.hm_w, self.hm_h, self.H, self.W)
        self.assertEqual(m.shape, (self.hm_w, self.hm_h))
        self.assertGreater(m.sum(), 0)
        # 原图 300x600 -> heatmap 约 150x300
        self.assertTrue(100 < m.sum() < 200000)

    def test_center_to_heatmap(self):
        u, v = center_to_heatmap(self.mask, self.hm_w, self.hm_h, self.H, self.W)
        # 原图中心 (600,350) -> (300,175)
        self.assertEqual((u, v), (300, 175))

    def test_split_heatmap(self):
        loc = torch.ones(1, 1, self.hm_w, self.hm_h)
        left = split_heatmap(loc, 300, "left")
        right = split_heatmap(loc, 300, "right")
        self.assertEqual(float(left[..., 300:, :].abs().sum()), 0.0)
        self.assertEqual(float(right[..., :300, :].abs().sum()), 0.0)
        self.assertEqual(float(left[..., :300, :].sum()), 300 * self.hm_h)
        self.assertEqual(float(right[..., 300:, :].sum()), 340 * self.hm_h)


if __name__ == "__main__":
    unittest.main()
