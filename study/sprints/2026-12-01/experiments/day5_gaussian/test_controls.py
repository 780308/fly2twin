"""Regression checks for the Day 5 experimental controls."""

import unittest
from unittest.mock import patch

import numpy as np

from geometry import laser_depth
from recon.gaussian.strategy import BaselineStrategy


class StudyControls(unittest.TestCase):
    def test_disabled_densification_preserves_opacity_reset(self):
        strategy = BaselineStrategy(densification_enabled=False, refine_start_iter=1, refine_stop_iter=10,
                                    refine_every=1, reset_every=2)
        with patch.object(strategy, "_update_state") as accumulate, patch.object(strategy, "_grow_gs") as grow, \
                patch.object(strategy, "_prune_gs") as prune, patch("recon.gaussian.strategy.reset_opa") as reset:
            self.assertIsNone(strategy.step_post_backward({}, {}, {}, 0, {}, report=True))
            event = strategy.step_post_backward({}, {}, {}, 2, {}, report=True)
            self.assertEqual(event, dict(duplicated=0, split=0, pruned=0, refined=False, opacity_reset=True))
            self.assertIsNone(strategy.step_post_backward({}, {}, {}, 10, {}, report=True))
        accumulate.assert_not_called()
        grow.assert_not_called()
        prune.assert_not_called()
        reset.assert_called_once()

    def test_projection_uses_nearest_optical_depth_in_integer_pixel(self):
        pose = np.eye(4)
        pose[:3, 3] = [5, 2, -1]
        points = np.array([[5, 2, 1], [5, 2, 0], [5, 2, -3], [6, 3, 0], [9, 9, 0]])
        depth = laser_depth(points, pose, np.eye(3), 2, 2)
        np.testing.assert_array_equal(depth, [[1, np.inf], [np.inf, 1]])


if __name__ == "__main__":
    unittest.main()
