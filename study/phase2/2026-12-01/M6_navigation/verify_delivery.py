"""Check the geometry, recorded engine queries and visual asset identity across M6 deliverables."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def verified_paths(run, isaac, gaussian=False):
    grid = np.load(run / "occupancy_retry/occupancy.npz")
    state, state2, blocked = grid["state"], grid["state_2d"], ~grid["footprint_pass"]
    assert np.array_equal(state == 1, grid["hit_frames"] >= 2)
    assert np.array_equal(state == 0, (grid["hit_frames"] == 0) & (grid["free_frames"] >= 3))
    assert np.all(blocked[state2 != 0])
    planned = load(run / "path_tests/routes.json")
    sim = load(isaac / "physx_results.json")
    assert sim["status"] == "PASS" and sim["dynamic_gravity_control"]["pass"]
    assert sim["meters_per_unit"] == 1 and sim["up_axis"] == "Z" and sim["gpu_dynamics"] is False
    assert sim["stage_sha256"] == digest(isaac / sim["stage"])
    assert sim["route_plan_sha256"] == digest(run / "path_tests/routes.json")
    if gaussian:
        assert sim["visual"]["gaussian_layer_sha256"] == digest(isaac / "gaussian_visual.usdc")
        assert sim["visual"]["source_ply_sha256"] == digest(run / "gaussian_result/export/gaussians.ply")
        assert max(sim["reopened_stage_asset_offsets_m"].values()) <= 1e-6
        assert sim["reopened_visual_points_n"] == load(run / "gaussian_result/train/train_stats.json")["final_gaussians"]
    observed = {r["route_id"]: r for r in sim["routes"]}
    assert len(observed) == len(planned["routes"])
    seen_pairs = set()
    min_length, max_length = np.inf, 0.
    for route in planned["routes"]:
        proof = observed[route["route_id"]]
        assert proof["label"] == route["label"]
        ij = np.asarray(route["path_ij"], dtype="i4").reshape(-1, 2)
        pair = frozenset((tuple(route["start_ij"]), tuple(route["goal_ij"])))
        assert pair not in seen_pairs
        seen_pairs.add(pair)
        if len(ij):
            assert not np.any(blocked[tuple(ij.T)])
            assert np.all(np.abs(np.diff(ij, axis=0)).sum(axis=1) == 1)
            assert np.array_equal(ij[0], route["start_ij"]) and np.array_equal(ij[-1], route["goal_ij"])
            assert proof["verdict"] == "PASS"
            assert not any(row["hit"] for row in proof["segments"])
            assert not any(proof["waypoint_overlap"])
            assert proof["floor_hits_in_tolerance"] == len(ij) * 4
            min_length, max_length = min(min_length, route["path_m"]), max(max_length, route["path_m"])
        else:
            if route["label"] == "unknown_goal_rejected":
                assert state2[tuple(route["goal_ij"])] == -1 and proof["verdict"] == "REJECTED_UNKNOWN"
            else:
                assert state2[tuple(route["goal_ij"])] == 1 and proof["verdict"] == "REJECTED_OCCUPIED"
                assert proof["direct_physx"]["hit"]
    assert sum(r["verdict"] == "PASS" for r in observed.values()) >= 10
    return {"status": "PASS", "stage_sha256": sim["stage_sha256"],
            "paths": dict(Counter(r["label"] for r in sim["routes"])),
            "totals": {key: sum(r[key] for r in sim["routes"])
                       for key in ("sweeps_n", "overlap_points_n", "floor_probes_n")},
            "path_length_range_m": [float(min_length), float(max_length)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("s20", type=Path)
    parser.add_argument("tum", type=Path)
    args = parser.parse_args()
    s20 = verified_paths(args.s20, args.s20 / "isaac_06_final_source")
    tum = verified_paths(args.tum, args.tum / "isaac_gaussian", gaussian=True)
    assert load(args.s20 / "visual_ba_alignment/binding.json")["visual_metric_binding"] == "FAILED"
    assert load(args.tum / "survey/survey.json")["metric_registration_gate"] == "PASS"
    print(json.dumps({"s20": s20, "tum": tum}, indent=2))
