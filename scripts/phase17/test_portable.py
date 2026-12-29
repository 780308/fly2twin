"""Archive-only mutation and boundary tests. No server imports, arrays or GPU required."""

from copy import deepcopy
import unittest

from .portable import (
    E,
    MAIN,
    batch_data,
    compute,
    load,
    measure,
    pose,
    solutions,
    validate_batch,
)


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank, cls.labels = batch_data("confirm")
        cls.q = "new2_01_h018"
        cls.sample = cls.bank["groups"][MAIN][cls.q]
        cls.other = cls.bank["groups"]["AlexNet_V11_SIFT"][cls.q]
        cls.tau = load(E / "tau.json")["tau"]

    def mutation(self, fn):
        bank = deepcopy(self.bank)
        fn(bank["groups"][MAIN][self.q])
        with self.assertRaises(ValueError):
            validate_batch("confirm", bank, self.labels, self.tau)

    def test_anchor(self):
        f = self.sample
        self.assertEqual([r["inliers"] for r in solutions(f["five"])], [117, 304, 210])
        plans = compute(f, self.other, self.tau)
        self.assertEqual(plans, f["plans"])
        self.assertEqual(
            [plans[k]["rank"] for k in ("B0", "InLoc", "V-held")], [4, 3, 5]
        )

    def test_order(self):
        f = deepcopy(self.sample)
        f["five"].reverse()
        other = deepcopy(self.other)
        other["five"].reverse()
        self.assertEqual(compute(f, other, self.tau), self.sample["plans"])

    def test_missing(self):
        with self.assertRaises(ValueError):
            solutions(self.sample["five"][:-1])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            solutions(self.sample["five"][:4] + [self.sample["five"][0]])

    def test_top_binding(self):
        self.mutation(lambda f: f["five"][0].update(g="g999_h018"))

    def test_refusal_status(self):
        self.mutation(lambda f: f["five"][0].update(status="RANSAC_FAILED"))

    def test_camera(self):
        self.mutation(lambda f: f["five"][0].update(K_sha="0" * 64))

    def test_depth(self):
        self.mutation(lambda f: f["five"][1].update(z_sha="1" * 64))

    def test_wrong_asset(self):
        self.mutation(lambda f: f["five"][2].update(local_rgb="W"))

    def test_wrong_grid(self):
        self.mutation(lambda f: f["five"][3].update(g_sha="filled"))

    def test_initial_index(self):
        self.mutation(lambda f: f["five"][2]["indices"][1].pop())

    def test_final_index(self):
        self.mutation(lambda f: f["five"][3]["indices"][2].reverse())

    def test_fit_mask_mismatch(self):
        self.mutation(lambda f: f["A"][0]["scores"]["V-held"][1].update(mask="0" * 64))

    def test_insufficient_coverage(self):
        self.mutation(lambda f: f["A"][0]["scores"]["V-base"][0].update(n=31))

    def test_bad_spread(self):
        self.mutation(lambda f: f["A"][0]["scores"]["V-base"][0].update(cells=3))

    def test_fake_winner(self):
        self.mutation(lambda f: f["plans"]["V-held"].update(rank=3))

    def test_fake_rejection(self):
        self.mutation(lambda f: f["plans"]["B/V-held"].update(rejected=True))

    def test_bad_random(self):
        self.mutation(lambda f: f["A"][0]["scores"]["V-random"][0].update(n=1))

    def test_truth_not_used(self):
        saved = deepcopy(self.labels)
        saved["gt"][self.q][0][3] += 1
        self.assertEqual(
            compute(self.sample, self.other, self.tau), self.sample["plans"]
        )
        with self.assertRaises(ValueError):
            validate_batch("confirm", self.bank, saved, self.tau)

    def test_no_pose(self):
        frame = batch_data("icl")[0]["groups"][MAIN]["confirm0_03_h018"]
        plans = compute(frame, None, self.tau)
        self.assertTrue(
            all(
                not p["rank"] and not p["rejected"] and p["reason"] == "NO_POSE"
                for p in plans.values()
            )
        )

    def test_exact_threshold_and_no_evidence(self):
        f = deepcopy(batch_data("icl")[0]["groups"][MAIN]["confirm1_08_h018"])
        self.assertEqual(len(solutions(f["five"])), 1)
        p = f["B"][0]["scores"]["V-held"][0]
        equal = dict(self.tau)
        equal["V-held"] = p["d"]
        self.assertFalse(compute(f, None, equal)["B/V-held"]["rejected"])
        self.assertTrue(compute(f, None, self.tau)["B/V-held"]["rejected"])
        for scope in ("A", "B"):
            for k in ("V-held", "V-all", "V-random"):
                f[scope][0]["scores"][k][0].update(n=0, cells=0, d=None)
        plans = compute(f, None, self.tau)
        self.assertEqual(plans["V-held"]["rank"], plans["B0"]["rank"])
        self.assertTrue(plans["B/missing"]["rejected"])
        self.assertFalse(plans["B/V-held"]["rejected"])
        self.assertEqual(plans["B/V-held"]["reason"], "INSUFFICIENT_EVIDENCE")

    def test_pose_determinant(self):
        with self.assertRaises(ValueError):
            pose([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])

    def test_translation_boundary(self):
        identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        for x, want in [
            (0.05, (True, True, False)),
            (0.5, (False, True, False)),
            (1.0, (False, False, False)),
            (1.01, (False, False, True)),
        ]:
            other = deepcopy(identity)
            other[0][3] = x
            r = measure(identity, other)
            self.assertEqual((r["strict"], r["correct"], r["severe"]), want)

    def test_controls(self):
        controls = load(E / "controls.json")
        for k in ("dev", "icl"):
            test = controls[k]["cases"]
            self.assertEqual(test["yaw0_right0"]["d"], 0)
            self.assertGreater(test["yaw180_right0"]["d"], 0)
        s = controls["synthetic"]
        self.assertIsNone(s["empty"]["d"])
        self.assertIsNone(s["flat"]["d"])
        self.assertEqual(s["black_surface"]["n"], s["same"]["n"])
        self.assertEqual(s["repeating_wall_shift64"]["d"], 0)
        self.assertLess(s["jump"]["n"], s["same"]["n"])


if __name__ == "__main__":
    unittest.main()
