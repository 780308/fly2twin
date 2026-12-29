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


class DeployedPolicyTests(unittest.TestCase):
    """Directly exercise the frozen online rule on hand-constructed frames."""

    @staticmethod
    def frame(n, ds=None):
        rows = [
            dict(
                g=f"ref{i}",
                rank=i,
                status="SOLVED" if i <= n else "INSUFFICIENT_MATCHES",
                inliers=30 + i,
                median_px=1.0,
                geo=11,
                mesh=7,
                inlier_fraction=0.6,
            )
            for i in range(1, 6)
        ]
        v = [{"scores": {"V-held": [{"d": x} for x in (ds or [])]}}]
        return dict(five=rows, A=v, B=v, C=v)

    def test_real_order_and_ties(self):
        from .policy import rerank

        frame = self.frame(3, [0.3] * 3)
        frame["five"].reverse()
        for method in ("V-held", "B-geo", "MeshLoc", "median", "fraction", "B0"):
            self.assertEqual(rerank(frame, method)["rank"], 3)
        frame["five"][3].update(inliers=33)
        self.assertEqual(rerank(frame, "B0")["rank"], 2)
        frame["five"][2].update(median_px=0.8)
        self.assertEqual(rerank(frame, "B0")["rank"], 3)

    def test_online_no_pose_and_missing(self):
        from .policy import rerank, refuse

        tau = {"V-held": 0.5}
        self.assertEqual(refuse(self.frame(0), "V-held", tau)["reason"], "NO_POSE")
        self.assertFalse(refuse(self.frame(0), "V-held", tau)["rejected"])
        self.assertEqual(
            refuse(self.frame(1, [0.1]), "V-held", {})["reason"], "UNCALIBRATED"
        )
        self.assertEqual(rerank(self.frame(2, [0.1, None]), "V-held")["rank"], 2)
        incomplete = refuse(self.frame(1, [None]), "V-held", tau)
        self.assertFalse(incomplete["verified"] or incomplete["rejected"])
        self.assertEqual(incomplete["rank"], 1)
        self.assertTrue(
            refuse(self.frame(1, [None]), "V-held", tau, "missing")["rejected"]
        )

    def test_online_just_above_boundary_returns_nothing(self):
        from .policy import refuse
        import math

        tau = {"V-held": 0.5}
        self.assertFalse(refuse(self.frame(1, [0.5]), "V-held", tau)["rejected"])
        r = refuse(self.frame(1, [math.nextafter(0.5, 1.0)]), "V-held", tau)
        self.assertEqual((r["rank"], r["original"], r["rejected"]), (0, 1, True))
        with self.assertRaises(ValueError):
            refuse(self.frame(1, [math.nan]), "V-held", tau)

    def test_compare_and_fallback(self):
        from .policy import second

        self.assertEqual(
            second(self.frame(0), self.frame(2), "fallback")["tool"], "SIFT"
        )
        self.assertEqual(second(self.frame(1), self.frame(2), "fallback")["tool"], "X")
        for pair, want in [
            ([0.4, 0.4], "X"),
            ([0.4, None], "X"),
            ([0.4, 0.399], "SIFT"),
        ]:
            self.assertEqual(
                second(self.frame(1, pair), self.frame(2), "compare")["tool"], want
            )
        self.assertEqual(
            second(self.frame(2), self.frame(1), "compare")["reason"], "SIFT_UNSOLVED"
        )

    def test_held_requires_spatial_coverage(self):
        from .policy import rerank

        frame = batch_data("room17")[0]["groups"][MAIN]["new1_00_h018"]
        scores = frame["A"][0]["scores"]["V-held"]
        self.assertTrue(
            all((s["n"], s["cells"], s["d"]) == (32, 2, None) for s in scores)
        )
        self.assertEqual(rerank(frame, "V-held")["reason"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(rerank(frame, "V-held")["rank"], rerank(frame, "B0")["rank"])


class ComponentAndReleaseTests(unittest.TestCase):
    def test_native_hash_fixture(self):
        data = load(E / "components/fixtures.json")["meshloc"]
        examined = 0
        for case in data["cases"].values():
            hits = set()
            for x, y, key, residual in case["points"]:
                hx = min(639, max(0, int((x - 319.5) / 16 + 0.5)))
                hy = min(479, max(0, int((y - 239.5) / 16 + 0.5)))
                self.assertEqual(hx + 100000 * hy, key)
                if residual < 9.0:
                    hits.add(key)
                examined += 1
            self.assertEqual(len(hits), case["official_score"])
            self.assertEqual(case["port_score"], case["official_score"])
        self.assertEqual(examined, 45)
        self.assertEqual(
            (data["dispatch"]["plain_calls"], data["dispatch"]["entry_hash_calls"]),
            (64, 0),
        )

    def test_dense_window_controls(self):
        from statistics import median

        data = load(E / "components/fixtures.json")["inloc"]["fixtures"]
        for item in data.values():
            ds = [v[2] for v in item["windows_xy_error"]]
            self.assertEqual(len(ds), item["valid_centers"])
            if ds:
                self.assertAlmostEqual(median(ds), item["median_distance"], delta=3e-8)
            else:
                self.assertIsNone(item["median_distance"])
        self.assertEqual(
            data["holes"]["windows_xy_error"],
            data["holes_with_arbitrary_rgb"]["windows_xy_error"],
        )
        self.assertLess(
            data["shift_2p1_px"]["median_distance"],
            data["shift_63_px"]["median_distance"],
        )

    def test_lock_sequence(self):
        from .seals import assert_chronology

        args = [
            load(E / rel)
            for rel in [
                "locks/confirmation.json",
                "locks/history.json",
                "scene/release.json",
                "seals/old_blind_001.json",
                "seals/old_eval_001.json",
                "seals/sealed_001.json",
                "seals/confirm_eval_001.json",
            ]
        ]
        assert_chronology(*args)
        args[2]["started"] = args[0]["utc"]
        with self.assertRaises(ValueError):
            assert_chronology(*args)

    def test_receipt_signature(self):
        from .seals import signature

        q = "new2_07_h018"
        frame = batch_data("room17")[0]["groups"][MAIN][q]
        expected = load(E / "seals/sealed_001.json")["jobs"]["room17_AlexNet_V11_001"][
            "signatures"
        ][MAIN][q]
        self.assertEqual(signature(frame), expected)
        frame["selection_s"] = 100
        self.assertEqual(signature(frame), expected)
        frame["plans"]["B0"]["rank"] = 0
        self.assertNotEqual(signature(frame), expected)


if __name__ == "__main__":
    unittest.main()
