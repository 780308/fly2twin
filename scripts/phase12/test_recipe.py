"""CPU regression tests for the TUM run and resume contract."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .runner import validate_stage
from .stages import build, container_sources, stage_inputs
from .runtime import REPO, files, fingerprint, raw_images, sha, write


class RecipeTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.r = Path(temporary.name)
        self.cfg = {"native_python": "train-env", "cpu_python": "score-env"}
        self.deps = {"image": "isaac", "software": {k: k for k in (*self.cfg, "ffmpeg", "ffprobe")},
                     "dependencies": {k: k for k in ("libGLX_nvidia.so.0", "nvoptix.bin", "gsplat_cuda.so",
                                                      "robot_visual.usdc", "cad_parts.npz", "alexnet-owt-7be5be79.pth")}}

    def plan(self, compare):
        return {s.name: s for s in build(self.r, self.r / "raw", self.cfg, compare)}

    def test_no_competitive_take_needed(self):
        write(self.r / "score_C1/decision.json", {"record": []})
        base, both = self.plan(False), self.plan(True)
        for key in base.keys() - {"checks", "delivery"}:
            self.assertEqual(base[key], both[key])
        self.assertNotEqual(base["delivery"], both["delivery"])
        self.assertEqual([n for n in both if n.startswith("film_")], ["film_C0_RGB", "film_C0_H2"])
        self.assertLess(list(both).index("pair"), list(both).index("C1"))
        self.assertIn("score_C0", both["score_C1"].parents)
        self.assertIn("score_C1", both["checks"].parents)

    def test_qualifying_take_has_complete_dependencies(self):
        write(self.r / "score_C1/decision.json", {"record": ["H2"]})
        plan = self.plan(True)
        self.assertNotIn("film_C1_RGB", plan)
        self.assertIn("media_C1_H2", plan["checks"].parents)
        self.assertIn("film_C0_RGB", plan["audit_C1_H2"].parents)
        self.assertIn("dry", plan["audit_C1_H2"].parents)
        seen = set()
        for stage in plan.values():
            self.assertTrue(set(stage.parents) <= seen)
            seen.add(stage.name)

    def test_robot_and_encoder_do_not_invalidate_training(self):
        plan = self.plan(False)
        keys = ("train", "media_C0_RGB", "navigation")
        def identities():
            return [fingerprint(stage_inputs(plan[k], self.cfg, self.deps, "raw")) for k in keys]
        before = identities()
        self.deps["software"]["ffmpeg"] = "new"
        self.deps["dependencies"]["robot_visual.usdc"] = "other"
        after = identities()
        self.assertEqual(before[0], after[0])
        self.assertNotEqual(before[1], after[1])
        self.assertNotEqual(before[2], after[2])

    def test_capture_depends_on_shared_solver(self):
        plan = self.plan(False)
        for stage in ("dry", "dev_C0_RGB", "film_C0_H2"):
            code = {str(path.relative_to(REPO)) for path in container_sources(plan[stage])}
            self.assertTrue({"scripts/phase7/scene_common.py", "scripts/phase6/dynamics/controller.py",
                             "scripts/phase6/dynamics/robot.py"} <= code)

    def test_cache_rejects_bad_completion_and_modified_bytes(self):
        path = self.r / "movie.mp4"
        path.write_bytes(b"complete")
        code = "scripts/phase12/stages.py"
        state = {"code": {code: sha(REPO / code)}, "status": "complete", "files": files(self.r), "identity": "run"}
        state["product"] = fingerprint(["run", state["code"], state["files"]])
        self.assertFalse(validate_stage(self.r, state, "run"))
        self.assertTrue(validate_stage(self.r, state, "other"))
        self.assertTrue(validate_stage(self.r, {**state, "status":"running"}, "run"))
        self.assertTrue(validate_stage(self.r, {**state, "product":"tampered"}, "run"))
        path.write_bytes(b"incomplete")
        self.assertIn("movie.mp4", validate_stage(self.r, state, "run"))

    def test_raw_paths_cannot_escape_input(self):
        raw = self.r / "raw"
        (raw / "rgb").mkdir(parents=True)
        for name in ("accelerometer", "groundtruth", "depth"):
            (raw / f"{name}.txt").write_text("# test")
        (self.r / "elsewhere.png").write_bytes(b"test")
        (raw / "rgb/photo.png").symlink_to(self.r / "elsewhere.png")
        (raw / "rgb.txt").write_text("1.0 rgb/photo.png")
        with self.assertRaisesRegex(ValueError, "outside raw"):
            raw_images(raw)


if __name__ == "__main__":
    unittest.main()
