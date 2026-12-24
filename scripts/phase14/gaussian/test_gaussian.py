"""CPU regressions for H2 data and checkpoint scheduling."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from . import camera_request
from .inputs import CALIBRATION
from .model import color_and_sparse_depth, endpoint_sequence, training_step


class Endpoints(unittest.TestCase):
    def test_full_training_has_a_separate_fixed_decay_segment(self):
        self.assertEqual(endpoint_sequence(50_000, 0), [30_000, 50_000])
        self.assertEqual(endpoint_sequence(50_000, 30_000), [50_000])
        self.assertEqual(endpoint_sequence(50_000, 31_500), [50_000])
        self.assertEqual(endpoint_sequence(50_000, 50_000), [])
        self.assertEqual(endpoint_sequence(2_000, 1_500), [2_000])
        with self.assertRaises(ValueError):
            endpoint_sequence(2_000, 30_000)

    def test_fixed_camera_request(self):
        camera_request(CALIBRATION, 640, 480)
        k = CALIBRATION.copy()
        k[1, 1] *= -1
        with self.assertRaises(ValueError):
            camera_request(k, 640, 480)
        with self.assertRaises(ValueError):
            camera_request(CALIBRATION, 480, 640)


class SparseDepth(unittest.TestCase):
    def setUp(self):
        self.fit = SimpleNamespace(torch=torch, F=F, fused_ssim=lambda *args, **kwargs: torch.tensor(.9))
        self.pred = torch.full((1, 9, 9, 4), .25, requires_grad=True)
        self.target = torch.full((1, 9, 9, 3), .5)
        self.z = torch.ones((9, 9))
        self.mask = torch.zeros((9, 9), dtype=torch.bool)

    def test_zero_depth_only_updates_rgb(self):
        combined, color, pearson, absolute = color_and_sparse_depth(
            self.fit, self.pred, self.target, self.z, self.mask, .2, 0)
        self.assertEqual(combined, color)
        self.assertEqual(pearson, 0)
        self.assertEqual(absolute, 0)
        combined.backward()
        self.assertTrue(torch.all(self.pred.grad[..., 3] == 0))
        self.assertTrue(torch.all(self.pred.grad[..., :3] != 0))

    def test_one_depth_pixel_preserves_its_metric_loss(self):
        self.mask[3, 4] = True
        combined, color, pearson, absolute = color_and_sparse_depth(
            self.fit, self.pred, self.target, self.z, self.mask, .2, 1)
        self.assertAlmostEqual(float(combined), float(color + .2 * absolute), places=6)
        self.assertEqual(pearson, 0)
        combined.backward()
        self.assertEqual(int(torch.count_nonzero(self.pred.grad[..., 3])), 1)

    def test_preserves_baseline_for_usable_depth(self):
        original_loss = object()
        fit = SimpleNamespace(losses=original_loss)
        fit.step_update = lambda *_, **kwargs: fit.losses
        wrapped = training_step(fit, [0, 108])
        prefix = (None,) * 9
        self.assertIsNot(wrapped(*prefix, 0, 1, .2), original_loss)
        self.assertIs(wrapped(*prefix, 1, 1, .2), original_loss)
        self.assertIs(fit.losses, original_loss)


if __name__ == "__main__":
    unittest.main()
