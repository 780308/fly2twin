import unittest

import numpy as np

from recon_core.fusion import _PACK_BITS, cloud_from_frames, confidence_mask, frame_points, supported_points, voxel_down_sample


def reference_voxel(points, colors, voxel):
    """Row-wise unique + add.at, the 2026-10-29 implementation."""
    points, colors = np.asarray(points, np.float64), np.asarray(colors, np.float64)
    indices = np.floor((points - (points.min(axis=0) - voxel * .5)) / voxel).astype(np.int64)
    _, inverse, counts = np.unique(indices, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    xyz, rgb = np.zeros((len(counts), 3)), np.zeros((len(counts), 3))
    np.add.at(xyz, inverse, points)
    np.add.at(rgb, inverse, colors)
    return xyz / counts[:, None], rgb / counts[:, None]


class VoxelDownSampleTest(unittest.TestCase):
    def assert_bitwise(self, points, colors, voxel):
        xyz, rgb = voxel_down_sample(points, colors, voxel)
        ref_xyz, ref_rgb = reference_voxel(points, colors, voxel)
        self.assertEqual(xyz.tobytes(), ref_xyz.tobytes())
        self.assertEqual(rgb.tobytes(), ref_rgb.tobytes())

    def test_packed_keys_match_rowwise_unique_bitwise(self):
        rng = np.random.default_rng(7)
        for scale, voxel in ((3.0, .02), (40.0, .05), (.1, .02), (500.0, .3)):
            points = rng.normal(size=(200000, 3)) * scale + rng.normal(size=3) * 100
            points[::17] = points[::17].round(2)  # many points exactly on voxel faces
            colors = rng.random((200000, 3))
            self.assert_bitwise(points, colors, voxel)

    def test_extent_beyond_packed_range_falls_back(self):
        points = np.array([[0, 0, 0], [0, 0, 1e-3], [(1 << _PACK_BITS) * .02 + 5, 0, 0]])
        colors = np.eye(3)
        self.assert_bitwise(points, colors, .02)
        xyz, _ = voxel_down_sample(points, colors, .02)
        self.assertEqual(len(xyz), 2)

    def test_base_voxel_is_used_for_voxel_membership_and_report(self):
        points = np.array([[0, 0, 0], [.008, 0, 0], [.018, 0, 0], [.032, 0, 0]])
        colors = np.eye(4, 3)
        xyz, rgb, info = cloud_from_frames([points], [colors], 100, base_voxel=.03)
        expected = voxel_down_sample(points, colors, .03)
        np.testing.assert_array_equal(xyz, expected[0])
        np.testing.assert_array_equal(rgb, expected[1])
        self.assertEqual(info, dict(voxel_m=.03, points_at_base_voxel=2, points=2))
        self.assertEqual(cloud_from_frames([points], [colors], 100)[2]["points_2cm"], 3)


class FusionFilterTest(unittest.TestCase):
    def test_confidence_quantile_is_strict_and_keeps_the_depth_edge_rule(self):
        conf = np.arange(16, dtype=np.float32).reshape(4, 4)
        depth = np.ones_like(conf)
        self.assertEqual(confidence_mask(depth, conf).sum(), 8)
        self.assertEqual(confidence_mask(depth, conf, confidence_quantile=.25).sum(), 12)
        depth[3, 3] = 2
        self.assertFalse(confidence_mask(depth, conf, confidence_quantile=.25)[3, 3])

    def test_threshold_and_min_support_change_full_and_sampled_paths_identically(self):
        poses = np.broadcast_to(np.eye(4), (4, 4, 4))
        K = np.broadcast_to(np.eye(3), (4, 3, 3))
        depth = np.broadcast_to(np.array([1., 1.01, 1.02, 1.06])[:, None, None], (4, 8, 8))
        good = np.ones_like(depth, dtype=bool)
        partners = [[1, 2, 3], [], [], []]
        v, u = (grid.ravel() for grid in np.mgrid[:8:2, :8:2])
        for knobs, expected in [({}, 16), (dict(min_support=3), 0), (dict(support_log_ratio=.015), 0)]:
            full, mask = frame_points(0, poses, K, depth, good, partners, **knobs)
            part, sampled = supported_points(0, poses, K, depth, good, partners, v, u, **knobs)
            np.testing.assert_array_equal(sampled, mask.ravel())
            np.testing.assert_array_equal(part, full)
            self.assertEqual(len(part), expected)


if __name__ == '__main__':
    unittest.main()
