"""Run deterministic controls for the Phase 17 external component ports."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .appearance import InLocScorer
from .geometry import meshloc_hashes, meshloc_score


def meshloc_checks(path):
    rows = {}
    dispatch = None
    with path.open(newline="", encoding="utf-8") as stream:
        for tag, name, *values in csv.reader(stream, delimiter="\t"):
            if tag == "score":
                rows[name] = {"official_score": int(values[0]), "points": []}
            elif tag == "point":
                u, v, expected_hash, error = values
                rows[name]["points"].append([float(u), float(v), int(expected_hash), float(error)])
            elif tag == "dispatch":
                names = ("inliers", "msac_score", "plain_calls", "entry_hash_calls",
                         "direct_hash_calls", "direct_cluster_score", "direct_spread_score")
                dispatch = {"winner": int(name), **dict(zip(names, map(int, values), strict=True))}
            else:
                raise ValueError(f"unknown record {tag}")
    wanted = {"cluster", "spread", "spread_reversed", "corners", "upper_left",
              "grid_lines", "gate", "clamp", "no_points"}
    assert set(rows) == wanted
    for row in rows.values():
        points = np.asarray(row["points"], dtype=np.float64).reshape(-1, 4)
        uv = points[:, :2]
        computed_hashes = meshloc_hashes(uv)
        assert np.array_equal(computed_hashes, points[:, 2])
        row["port_score"] = meshloc_score(uv, points[:, 3])
        assert row["official_score"] == row["port_score"]
        row["raw_inliers"] = int((points[:, 3] < 9.0).sum())
        in_image = ((uv >= (0, 0)) & (uv < (640, 480))).all(axis=1)
        left_origin = np.floor(uv[in_image & (points[:, 3] < 9.0)] / 16.0)
        row["left_origin_score"] = len(np.unique(left_origin, axis=0))

    assert rows["cluster"]["raw_inliers"] == rows["spread"]["raw_inliers"] == 8
    # Same 2 px residual across all spread and cluster correspondences.
    assert all(point[3] == 4.0 for name in ("cluster", "spread") for point in rows[name]["points"])
    assert rows["upper_left"]["port_score"] == 1
    assert rows["upper_left"]["left_origin_score"] == 4
    assert rows["gate"]["points"][1][3] == 9.0
    assert rows["gate"]["points"][3][3] > 1e100  # Original C++ behind-camera sentinel.
    assert dispatch == {"winner": 0, "inliers": 8, "msac_score": 104,
                        "plain_calls": 64, "entry_hash_calls": 0, "direct_hash_calls": 32,
                        "direct_cluster_score": 1, "direct_spread_score": 8}
    return {"cases": rows, "dispatch": dispatch}


def plane_render(camera_x):
    """Known z=4 m plane, pinhole rays, and a deterministic procedural texture."""
    y, x = np.indices((480, 640), dtype=np.float64)
    u = (x - 319.5) * (4.0 / 420.0) + camera_x
    v = (y - 239.5) * (4.0 / 420.0)
    phase = 5 * np.sin(2.3 * u) * np.cos(1.2 * v)
    rgb = np.stack((126 + 60 * np.sin(8.9 * u + 3.2 * v + phase),
                    124 + 90 * np.sin(12.3 * v - 2.5 * u + phase),
                    120 + 95 * np.cos(14.3 * u * v + phase)), axis=2)
    rgb[(u < -0.7) & (v > 0.45) & (v < 1.45)] = 0  # Real black surface.
    return np.floor(rgb + 0.5).astype(np.uint8)


def appearance_checks(library):
    cv2.setNumThreads(1)
    img = plane_render(0.0)
    full_hit = np.ones(img.shape[:2], dtype=bool)
    holes = full_hit.copy()
    holes[110:290, 180:350] = False
    poisoned = img.copy()
    poisoned[~holes] = (255, 0, 255)
    edge_hits = np.zeros_like(full_hit)
    edge_hits[4:21, 4:21] = True
    started = perf_counter()
    scorer = InLocScorer(library)
    prepared = scorer.prepare(img)
    setup_s = perf_counter() - started
    controls = {
        "same": (img, full_hit),
        "shift_2p1_px": (plane_render(0.02), full_hit),
        "shift_63_px": (plane_render(0.60), full_hit),
        "holes": (img, holes),
        "holes_with_arbitrary_rgb": (poisoned, holes),
        "empty": (img, np.zeros_like(full_hit)),
        "no_center": (img, edge_hits),
        "flat_synthesis": (np.zeros_like(img), full_hit),
    }
    results, times = {}, {}
    for name, (render, hit) in controls.items():
        started = perf_counter()
        value = scorer.score(prepared, render, hit)
        times[name] = perf_counter() - started
        valid = hit[4::8, 4::8]
        full_nominal = sum(
            valid[y - 12:y + 13, x - 12:x + 13].all()
            for x, y in value.centers_xy
        )
        results[name] = {
            "median_distance": value.median_distance,
            "reciprocal": "inf" if value.reciprocal == float("inf") else value.reciprocal,
            "valid_centers": value.valid_centers,
            "full_nominal_window_centers": int(full_nominal),
            "occupied_tiles": value.occupied_tiles,
            "valid_black_centers": int((render[4::8, 4::8][value.centers_xy[:, 1],
                                                        value.centers_xy[:, 0]] == 0).all(axis=1).sum()),
            "projected_pixels": value.projected_pixels,
            "reason": value.reason,
            "windows_xy_error": [[int(x), int(y), float(error)]
                                 for (x, y), error in zip(value.centers_xy, value.distances)],
        }
    assert results["same"]["median_distance"] == 0.0
    assert results["same"]["reciprocal"] == "inf"
    assert results["same"]["valid_centers"] == 126
    assert results["same"]["valid_black_centers"] > 0
    assert results["same"]["windows_xy_error"][0][:2] == [12, 12]
    assert results["same"]["windows_xy_error"][-1][:2] == [64, 44]
    assert 0.0 < results["shift_2p1_px"]["median_distance"] < results["shift_63_px"]["median_distance"]
    assert results["holes"]["median_distance"] < results["shift_63_px"]["median_distance"]
    assert results["holes"]["valid_centers"] < results["same"]["valid_centers"]
    assert results["holes"]["full_nominal_window_centers"] < results["holes"]["valid_centers"]
    assert results["holes"] == results["holes_with_arbitrary_rgb"]
    assert results["empty"]["reciprocal"] == 0.0
    assert results["empty"]["reason"] == "NO_PROJECTED_PIXELS"
    assert results["no_center"]["reason"] == "NO_VALID_CENTERS"
    assert results["flat_synthesis"]["reason"] == "DEGENERATE_SYNTHESIS"
    order = sorted((name for name in results if results[name]["median_distance"] is not None),
                   key=lambda name: results[name]["median_distance"])
    reciprocal_order = sorted(order, key=lambda name: float(results[name]["reciprocal"]), reverse=True)
    assert order == reciprocal_order
    warm = {}
    for name in ("same", "holes"):
        render, hit = controls[name]
        elapsed = []
        for _ in range(16):
            started = perf_counter()
            scorer.score(prepared, render, hit)
            elapsed.append(perf_counter() - started)
        warm[name] = {"n": len(elapsed), "median_s": float(np.median(elapsed)),
                      "p95_s": float(np.quantile(elapsed, 0.95))}
    return {"fixtures": results, "median_order": order, "setup_s": setup_s,
            "first_candidate_s": times, "warm": warm, "cv2_threads": cv2.getNumThreads()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vlfeat-bridge", type=Path, required=True)
    parser.add_argument("--meshloc-tsv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = {"inloc": appearance_checks(args.vlfeat_bridge), "meshloc": meshloc_checks(args.meshloc_tsv)}
    args.output.write_text(json.dumps(evidence, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    for name, result in evidence["inloc"]["fixtures"].items():
        print("InLoc", name, result["valid_centers"], result["median_distance"], result["reason"])
    for name, result in evidence["meshloc"]["cases"].items():
        print("MeshLoc", name, result["raw_inliers"], result["official_score"], result["port_score"])
    print("MeshLoc", "dispatch", evidence["meshloc"]["dispatch"])


if __name__ == "__main__":
    main()
