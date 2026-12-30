"""The live response contract is separate from the sealed archive schema."""
import math
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from scripts.phase17 import deploy, online, policy


def frame(n, scores=None):
    rows = [dict(rank=i, g=f"g{i}", status="SOLVED" if i <= n else "NO_POSE",
                 median_px=0.5, inliers=25, inlier_fraction=1, geo=1, mesh=1,
                 estimate_c2w=[[i]]) for i in range(1, 6)]
    values = [dict(d=d) for d in (scores if scores is not None else [0.2] * n)]
    block = [dict(scores={"V-held": values})]
    return dict(five=rows, A=block, B=block)


class Decisions(unittest.TestCase):
    def deliver(self, f, plan, second=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            features = {"tag_X": {"q": f}}
            if second:
                features["tag_SIFT"] = {"q": second}
            deploy.deliver("tag", features, {"q": (plan, 0)}, {"query_s": {"q": {}}}, root, "X")
            row = deploy.read(root / "poses.json")["q"]
            self.assertEqual(row["return_allowed"], row["pose"] is not None)
            self.assertEqual(row["gate_executed"], row["gate_passed"] is not None)
            return row

    def test_reranking_is_not_acceptance(self):
        f = frame(2, [0.4, 0.1])
        row = self.deliver(f, policy.rerank(f, "V-held"))
        self.assertEqual((row["status"], row["final"]), ("SCORED_RETURN", "g2"))
        self.assertTrue(row["scored"] and row["evidence_sufficient"])
        self.assertIsNone(row["gate_passed"])
        self.assertEqual(row["legacy_status"], "VERIFIED_RETURN")

    def test_base_no_score_or_gate(self):
        f = frame(1)
        r = self.deliver(f, policy.rerank(f, "B0"))
        self.assertFalse(r["scored"])
        self.assertIsNone(r["evidence_sufficient"])
        self.assertIsNone(r["gate_passed"])
        self.assertEqual(r["status"], "UNVERIFIED_RETURN")

    def test_no_solution_and_not_triggered(self):
        for n in (0, 2):
            f = frame(n)
            row = self.deliver(f, policy.refuse(f, "V-held", {"V-held": 1}))
            self.assertIsNone(row["gate_passed"])
            self.assertEqual(row["has_solution"], bool(n))
            self.assertEqual(row["reason"], "NOT_TRIGGERED" if n else "NO_POSE")

    def test_empty_support(self):
        f = frame(1, [None])
        for plan in (policy.rerank(f, "V-held"), policy.refuse(f, "V-held", {"V-held": 0.2})):
            r = self.deliver(f, plan)
            self.assertFalse(r["scored"] or r["evidence_sufficient"] or r["gate_executed"])
            self.assertTrue(r["return_allowed"])
            self.assertEqual(r["reason"], "INSUFFICIENT_EVIDENCE")

    def test_boundary_and_refusal(self):
        for d in (0.2, math.nextafter(0.2, math.inf)):
            f = frame(1, [d])
            r = self.deliver(f, policy.refuse(f, "V-held", {"V-held": 0.2}))
            self.assertTrue(r["has_solution"] and r["gate_executed"])
            self.assertEqual(r["return_allowed"], d <= 0.2)
            self.assertEqual(r["gate_passed"], d <= 0.2)
            self.assertEqual(r["status"], "GATE_PASSED_RETURN" if d <= 0.2 else "REJECTED")

    def test_uncalibrated_and_fallback(self):
        f = frame(1)
        r = self.deliver(f, policy.refuse(f, "V-held", {}))
        self.assertIsNone(r["gate_passed"])
        self.assertTrue(r["scored"])
        x = frame(0)
        r = self.deliver(x, policy.second(x, f, "fallback"), f)
        self.assertEqual((r["has_solution"], r["final_tool"], r["original"]), (True, "SIFT", None))
        self.assertIsNone(r["gate_passed"])
        self.assertFalse(self.deliver(x, policy.second(x, x, "fallback"), x)["has_solution"])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            policy.rerank(frame(1, [float("nan")]), "V-held")
        with self.assertRaises(ValueError):
            policy.solved([])
        with self.assertRaises(ValueError):
            policy.refuse(frame(1), "V-held", {"V-held": math.inf})
        with self.assertRaises(ValueError):
            online.requests({}, "typo")

    def test_query_identity_and_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "h018"):
                online.query_images(root)
            (root / "a_h140.png").write_bytes(b"outside roster")
            p = root / "a_h018.png"
            for size in [(640, 480), (320, 240)]:
                Image.new("RGB", size).save(p)
                if size == (640, 480):
                    self.assertEqual(online.query_images(root), [p])
                else:
                    with self.assertRaisesRegex(ValueError, p.name):
                        online.query_images(root)
            p.write_bytes(b"not an image")
            with self.assertRaisesRegex(ValueError, p.name):
                online.query_images(root)

    def test_reopen_sources_in_cache_identity(self):
        from unittest.mock import patch
        real = deploy.sha
        before = deploy.source_hashes()
        for key in ("scripts/phase10/audit/reopen_assets.py",
                    "scripts/phase12/appearance_package.py",
                    "recon/geometry/transforms.py"):
            with patch.object(deploy, "sha", lambda p: "changed" if p == deploy.REPO / key else real(p)):
                self.assertNotEqual(before, deploy.source_hashes())
        self.assertNotIn("recon/cli.py", before)

    def test_detect_untracked_import(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "gallery").mkdir()
            (root / "gallery/opens").write_text("openat() = 3<" + str(deploy.REPO / "scripts/new.py") + ">\n")
            (root / "opens").write_text("openat() = 4</usr/lib/python3.10/pathlib.py>\n")
            with self.assertRaisesRegex(ValueError, "scripts/new.py"):
                deploy.audit_dependencies(root, {})
            deploy.audit_dependencies(root, {"scripts/new.py": "known"})

    def test_16_bit_rgb_cannot_be_silently_truncated(self):
        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "depth16_h018.png"
            self.assertTrue(cv2.imwrite(str(path), np.full((480, 640, 3), 32001, np.uint16)))
            with self.assertRaisesRegex(ValueError, "depth16_h018.png"):
                online.query_images(path.parent)
