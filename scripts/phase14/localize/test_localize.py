"""Focused correctness regressions for the Phase XIV localization boundary."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.phase14.localize.__main__ import load_depth, score_pnp
from scripts.phase14.localize.isolation import checkpoint, worker_command
from scripts.phase14.localize.pnp import estimate, lift
from scripts.phase14.localize.scoring import geometry, pair, report_scores, rows_for


def camera(name, x=0, z=0, yaw=0):
    pose = np.eye(4)
    a = np.deg2rad(yaw)
    pose[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    pose[:3, 3] = [x, 0, z]
    return {"id": name, "c2w": pose.tolist(), "segment": "test"}


class ScoringTests(unittest.TestCase):
    def test_joint_gate_and_near_threshold(self):
        query = [camera("q1"), camera("q2", x=2)]
        gallery = [camera("g1", x=.47), camera("g2", x=.05, yaw=40), camera("g3", x=.7)]
        items = {"q1": [{"id": i, "cosine": s} for i, s in [("g2", .97), ("g1", .90), ("g3", .85)]]}
        images = {"q1": {"status": "PASS"}}
        report = report_scores(query, gallery, items, images, ["g1", "g2", "g3"])
        self.assertEqual(report["0.45"]["all"]["top5"]["hits"], 0)
        self.assertEqual(report["0.50"]["all"]["top5"]["hits"], 1)
        self.assertEqual(report["0.50"]["all"]["top1"]["hits"], 0)
        self.assertEqual(report["0.50"]["all"]["no_geometric_candidate"], 1)
        self.assertEqual(report["0.50"]["all"]["top1"]["n"], 2)
        self.assertEqual(report["0.50"]["matchable"]["top1"]["n"], 1)
        self.assertIsNone(report["0.50"]["rows"][1]["best"])
        common = rows_for(query, gallery, items, images, ["g1", "g3"], geometry(query, gallery), .50)
        self.assertEqual(pair(report["0.50"]["rows"], common)["top1"]["gains"], ["q1"])

    def test_vertical_coverage_and_empty_gallery(self):
        query = [camera("query")]
        gallery = [camera("gallery", z=1.22)]
        rows = rows_for(query, gallery, {}, {}, [], geometry(query, gallery), .5)
        self.assertEqual(rows[0]["horizontal_and_rotation_count"], 1)
        self.assertFalse(rows[0]["matchable"])
        empty = report_scores(query, [], {}, {"query": {"status": "PASS"}}, [])
        self.assertEqual(empty["0.50"]["all"]["no_result"], 1)
        self.assertEqual(empty["0.50"]["all"]["top1"]["n"], 1)


class PnPTests(unittest.TestCase):
    def test_recover_3d_pose_with_negative_fy_and_different_k(self):
        rng = np.random.default_rng(134)
        Kg = np.array([[416., 0., 324.], [0., -428., 241.], [0., 0., 1.]])
        Kq = np.array([[420., 0., 319.5], [0., -420., 239.5], [0., 0., 1.]])
        uv = np.array([(u, v) for u in range(190, 500, 20) for v in range(100, 401, 30)], dtype=float)
        z = np.zeros((480, 640), dtype=np.float32)
        x, y = uv.astype(int).T
        z[y, x] = rng.uniform(1.1, 3.8, len(uv))
        index, xyz = lift(uv, z, Kg, np.eye(4))
        self.assertEqual(len(index), len(uv))
        c2w = np.array(camera("target", x=.12, yaw=8)["c2w"])
        xyz_cam = (xyz - c2w[:3, 3]) @ c2w[:3, :3]
        projected = xyz_cam @ Kq.T
        query_uv = projected[:, :2] / projected[:, 2, None]
        query_uv[:20] += rng.uniform(30, 150, (20, 2))
        result = estimate(xyz, query_uv, Kq)
        self.assertEqual(result["status"], "SOLVED")
        self.assertEqual(result["inliers"], len(uv) - 20)
        np.testing.assert_allclose(result["estimate_c2w"], c2w, atol=3e-6, rtol=0)

    def test_missing_empty_and_invalid_depth(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "depth.npy"
            self.assertEqual(load_depth(path)[1], 1)
            np.save(path, np.zeros((480, 640), np.float32))
            self.assertEqual(load_depth(path)[1], 2)
            path.write_bytes(b"not a numpy array")
            self.assertEqual(load_depth(path)[1], 3)

    def test_forged_worker_candidate_rejected(self):
        bad = {"rows": [{"selected_rank": None, "attempts": [
            {"candidate_slot": 1, "coarse_rank": 1, "status": "INSUFFICIENT_MATCHES"},
        ]}]}
        with self.assertRaisesRegex(ValueError, "Wrong local candidate"):
            score_pnp(bad, ["q"], ["g"], [camera("q")], [{"id": "q", "list5": [{"id": "g"}]}])


class IsolationTests(unittest.TestCase):
    def test_rank_and_pnp_mounts_are_explicit(self):
        rank, rank_mounts, env = worker_command("rank", 49, checkpoint())
        pnp, pnp_mounts, _ = worker_command("pnp", 49, None)
        self.assertIn("--unshare-all", rank)
        self.assertIn("--clearenv", rank)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(rank[-3:], ["-B", "-I", "/app/worker.py"])
        self.assertTrue(any(key.endswith("/phase13/blind.py") for key in rank_mounts))
        self.assertTrue(any(key.endswith("/localize/pnp.py") for key in pnp_mounts))
        self.assertTrue(all(not key.endswith(".pth") for key in pnp_mounts))
        self.assertIn("--unshare-all", pnp)


if __name__ == "__main__":
    unittest.main()
