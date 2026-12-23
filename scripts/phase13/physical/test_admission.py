"""Small synthetic admission and receipt checks that do not read scene queries."""

from pathlib import Path
import tempfile
from unittest import TestCase

from .admission import checked_comparison, inspect_row
from .admission_run import independent_accuracy
from .freeze import RADIUS, digest, write_frozen


QUERY = {"id": "fixture", "start": [0, 0, 0], "goal": [.4, 0, 0], "split": "dev", "group": "fixture"}
WAYPOINTS = [[0, .2, 0], [.4, .2, 0]]


class RecordedSurface:
    def __init__(self, states):
        self.states = iter(states)
        self.calls = []

    def sweep(self, points, radius):
        self.calls.append((points.tolist(), radius))
        return {"status": next(self.states)}


class AdmissionTests(TestCase):
    def test_body_alone_decides_and_both_original_endpoints_are_swept(self):
        surface = RecordedSurface(["PASS", "BLOCKED", "BLOCKED", "BLOCKED"])
        candidate = {"reachable": True, "waypoints": WAYPOINTS, "length_m": .4}
        row = inspect_row(QUERY, candidate, surface)
        self.assertEqual(surface.calls[0], ([QUERY["start"], *WAYPOINTS, QUERY["goal"]], RADIUS))
        self.assertEqual(row["admission"], "ADMITTED")
        self.assertEqual(row["proposed_path_sweep"]["with_margin"]["status"], "BLOCKED")
        self.assertEqual(row["fixed_segment_sweep"]["body"]["status"], "BLOCKED")

    def test_blocked_and_unknown_are_separately_withheld(self):
        candidate = {"reachable": True, "waypoints": WAYPOINTS, "length_m": .4}
        for status in ("BLOCKED", "UNKNOWN"):
            with self.subTest(status=status):
                surface = RecordedSurface([status, "PASS", "PASS", "PASS"])
                self.assertEqual(inspect_row(QUERY, candidate, surface)["admission"], f"REJECTED_{status}")

    def test_snap_only_path_is_not_an_original_proposal(self):
        surface = RecordedSurface(["PASS", "PASS"])
        snapped = {"reachable": False, "waypoints": [], "official_waypoints": WAYPOINTS, "length_m": None}
        row = inspect_row(QUERY, snapped, surface)
        self.assertEqual(row["admission"], "NO_PATH_REPORTED")
        self.assertIsNone(row["proposed_path_sweep"])
        self.assertEqual(len(surface.calls), 2)

    def test_compare_receipt_binds_queries_navmesh_and_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            queries, navmesh = root / "queries.json", root / "mesh.navmesh"
            write_frozen(queries, {"schema_version": 1, "frame": "Z_UP_m", "paths": [QUERY]})
            navmesh.write_bytes(b"fixture navmesh")
            write_frozen(root / "paths.json", {"schema_version": 1, "frame": "Z_UP_m", "split": "dev", "paths": [QUERY]})
            receipt = {"status": "PASS", "queries_sha256": digest(queries), "navmesh_sha256": digest(navmesh),
                       "navmesh": str(navmesh), "source_usd": None, "pathfinder_build_wall_s": None,
                       "pathfinder_query_wall_s": .01, "nav_executable_sha256": "fixture"}
            write_frozen(root / "receipt.json", receipt)
            rows, _ = checked_comparison(root, queries, navmesh, [QUERY], "dev")
            self.assertEqual(rows, {"fixture": QUERY})
            for artifact in (queries, navmesh):
                original = artifact.read_bytes()
                artifact.write_bytes(original + b"\n")
                with self.subTest(artifact=artifact.name), self.assertRaises(ValueError):
                    checked_comparison(root, queries, navmesh, [QUERY], "dev")
                artifact.write_bytes(original)

    def test_reference_accuracy_keeps_denied_paths_excludes_unknown_and_checks_hash(self):
        choices = [{"id": "a", "original": "PATH_FOUND", "admission": "REJECTED_BLOCKED"},
                   {"id": "b", "original": "PATH_FOUND", "admission": "REJECTED_UNKNOWN"},
                   {"id": "c", "original": "PATH_FOUND", "admission": "ADMITTED"},
                   {"id": "d", "original": "PATH_FOUND", "admission": "REJECTED_UNKNOWN"},
                   {"id": "e", "original": "NO_PATH_REPORTED", "admission": "NO_PATH_REPORTED"}]
        arm = {"split": "dev", "inputs": {"D_paths_sha256": "output", "queries_sha256": "queries"}, "paths": choices}
        rows = [{"id": query, "external_path_reachable": True,
                 "proposed_path_reference": {"original_endpoint_bridges_common_sweep": {"body": {"status": state}}}}
                for query, state in zip("abcd", ("BLOCKED", "PASS", "UNKNOWN", "BLOCKED"))]
        independent = {"split": "dev", "external_paths_sha256": "output", "queries_sha256": "queries", "paths": rows}
        scores = independent_accuracy(arm, independent)
        self.assertEqual((scores["GT_known_denominator"], scores["GT_unknown"], scores["no_path_reported"]), (3, 1, 1))
        self.assertEqual((scores["baseline_correct"], scores["post_admission_correct"], scores["net_correct_count"]), (1, 1, 0))
        self.assertEqual(scores["blocked_proposals_withheld_by_unknown"], 1)
        self.assertEqual(independent_accuracy(arm)["GT_known_denominator"], 0)
        with self.assertRaises(ValueError):
            independent_accuracy(arm, independent | {"paths": rows[1:]})
