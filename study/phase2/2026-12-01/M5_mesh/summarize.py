#!/usr/bin/env python3
"""Summarize seed variation and paired spatial bootstrap from the full M5 matrix."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


BOOT_REPLICATES = 2000
BOOT_SEED = 20261202
THRESHOLDS = (5, 10, 20)
METRICS = tuple(f"{kind}_{t}mm" for t in THRESHOLDS for kind in ("precision", "recall", "fscore")) + tuple(
    f"{direction}_{q}_mm" for direction in ("prediction_to_scan", "scan_to_prediction") for q in ("p50", "p90"))
BLOCK_MASK = (1 << 20) - 1
BLOCK_BIAS = 1 << 19


def csv_file(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fscore(p, r):
    return np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=p + r > 0)


def ratio(hits, n):
    return np.divide(hits, n, dtype=np.float64, out=np.full(hits.shape, np.nan), where=n > 0)


def pooled_bootstrap(arrays, universe, weights, max_mm):
    result = {}
    directional = {}
    for prefix, direction in (("pred", "prediction_to_scan"), ("scan", "scan_to_prediction")):
        chosen = np.searchsorted(universe, arrays[f"{prefix}_id"])
        focus = weights[:, chosen]
        hits, count = arrays[f"{prefix}_hits"], arrays[f"{prefix}_count"]
        hits_out = focus @ np.c_[count, hits].astype(np.float32)
        directional[prefix] = ratio(hits_out[:, 1:], hits_out[:, :1])
        hist = focus @ arrays[f"{prefix}_hist"].astype(np.float32)
        if not np.array_equal(hist.sum(axis=1), hits_out[:, 0]):
            raise ValueError("Resample histogram does not cover its point count")
        cdf = np.cumsum(hist, axis=1)
        for pct, suffix in ((.50, "p50"), (.90, "p90")):
            rank = np.ceil(pct * cdf[:, -1])
            mm = np.argmax(cdf >= rank[:, None], axis=1).astype(np.float64) + .5
            if np.any((mm > max_mm) | (rank <= 0)):
                raise RuntimeError("Bootstrap quantile outside the retained distance histogram")
            result[f"{direction}_{suffix}_mm"] = mm
    for col, t in enumerate(THRESHOLDS):
        p, r = directional["pred"][:, col], directional["scan"][:, col]
        result[f"precision_{t}mm"], result[f"recall_{t}mm"] = p, r
        result[f"fscore_{t}mm"] = fscore(p, r)
    return np.column_stack([result[k] for k in METRICS])


def block_coordinate(key):
    return tuple(((key >> shift) & BLOCK_MASK) - BLOCK_BIAS for shift in (40, 20, 0))


def spatial_rows(row, arrays, universe, side_m):
    source = {}
    for prefix in ("pred", "scan"):
        source[prefix] = {key: i for i, key in enumerate(arrays[f"{prefix}_id"].tolist())}
    for key in universe.tolist():
        pi, ri = (source[prefix].get(key) for prefix in ("pred", "scan"))
        if pi is None and ri is None:
            continue
        n_p = int(arrays["pred_count"][pi]) if pi is not None else 0
        n_r = int(arrays["scan_count"][ri]) if ri is not None else 0
        x, y, z = block_coordinate(key)
        info = {k: row[k] for k in ("mesh", "sampling", "budget", "seed")}
        info.update(block_x=x, block_y=y, block_z=z, x_min_scan_m=x * side_m, y_min_scan_m=y * side_m,
                    z_min_scan_m=z * side_m, predicted_voxels=n_p, scan_voxels=n_r)
        for col, t in enumerate(THRESHOLDS):
            hits_p = int(arrays["pred_hits"][pi, col]) if n_p else None
            hits_r = int(arrays["scan_hits"][ri, col]) if n_r else None
            p, r = (hits_p / n_p if n_p else None), (hits_r / n_r if n_r else None)
            f = float(fscore(np.array(p), np.array(r))) if p is not None and r is not None else None
            info.update({f"precision_hits_{t}mm": hits_p, f"recall_hits_{t}mm": hits_r,
                         f"precision_{t}mm": p, f"recall_{t}mm": r, f"fscore_{t}mm": f})
        for prefix, qlabel, index in (("pred", "prediction_to_scan", pi), ("scan", "scan_to_prediction", ri)):
            for col, q in enumerate(("p50", "p90")):
                info[f"{qlabel}_{q}_mm"] = float(arrays[f"{prefix}_exact_q_mm"][index, col]) if index is not None else None
        yield info


def interval(values):
    return tuple(map(float, np.percentile(values, [2.5, 97.5])))


def report_groups(rows, boot):
    groups = {}
    for row in rows:
        key = (row["mesh"], row["sampling"], row["budget"])
        groups.setdefault(key, []).append(row)
    estimates, deltas, rankings, boot_means = [], [], [], {}
    meshes = ("base_60k", "base_120k")
    for key, group in sorted(groups.items()):
        mesh, sampling, budget = key
        sims = np.mean([boot[(mesh, sampling, budget, row["seed"])] for row in group], axis=0)
        boot_means[key] = sims
        for j, metric in enumerate(METRICS):
            values = np.array([row[metric] for row in group])
            low, high = interval(sims[:, j])
            estimates.append({"mesh": mesh, "sampling": sampling, "budget": budget, "metric": metric,
                              "seeds": len(values), "mean": float(values.mean()), "min": float(values.min()), "max": float(values.max()),
                              "seed_variance": float(values.var(ddof=1)) if len(values) > 1 else None,
                              "seed_sd": float(values.std(ddof=1)) if len(values) > 1 else None,
                              "spatial_ci95_low": low, "spatial_ci95_high": high})
    budgets = sorted({key[2] for key in groups if key[1] == "area"})
    for budget in budgets:
        k60, k120 = ((mesh, "area", budget) for mesh in meshes)
        a, b = (sorted(groups[key], key=lambda row: row["seed"]) for key in (k60, k120))
        if len(a) != 3 or [r["seed"] for r in a] != [r["seed"] for r in b]:
            raise ValueError(f"Missing matched seed arms for budget {budget}")
        for j, metric in enumerate(METRICS):
            differences = np.array([right[metric] - left[metric] for left, right in zip(a, b)])
            low, high = interval(boot_means[k120][:, j] - boot_means[k60][:, j])
            deltas.append({"budget": budget, "metric": metric, "delta_120k_minus_60k": float(differences.mean()),
                           "seed_delta_sd": float(differences.std(ddof=1)), "seed_delta_min": float(differences.min()),
                           "seed_delta_max": float(differences.max()), "spatial_delta_ci95_low": low,
                           "spatial_delta_ci95_high": high})
            if metric.startswith("fscore_"):
                for left, right in zip(a, b):
                    d = right[metric] - left[metric]
                    rankings.append({"budget": budget, "seed": left["seed"], "metric": metric, "fscore_60k": left[metric],
                                     "fscore_120k": right[metric], "delta_120k_minus_60k": d,
                                     "winner": "120k" if d > 0 else "60k" if d < 0 else "tie"})
    return estimates, deltas, rankings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    meta = json.loads((args.results / "M5_inputs.json").read_text())
    run = json.loads((args.results / "run.json").read_text())
    directory = args.results / "arms"
    rows = [json.loads(p.read_text()) for p in sorted(directory.glob("*.json"))]
    if len(rows) != run["arm_count"] or len(rows) != 32:
        raise ValueError("Expected all 30 area cases and both vertex cases")
    records = []
    for row in rows:
        with np.load(directory / row["blocks_npz"], allow_pickle=False) as arrays:
            records.append((row, dict(arrays)))
    universe = np.unique(np.concatenate([a[f"{prefix}_id"] for _, a in records for prefix in ("pred", "scan")]))
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.multinomial(len(universe), np.full(len(universe), 1 / len(universe)), size=BOOT_REPLICATES).astype(np.float32)
    distributions, region_rows = {}, []
    for row, arrays in records:
        key = tuple(row[name] for name in ("mesh", "sampling", "budget", "seed"))
        distributions[key] = pooled_bootstrap(arrays, universe, draws, meta["histogram_overflow_mm"])
        region_rows.extend(spatial_rows(row, arrays, universe, meta["block_m"]))
    estimates, deltas, rankings = report_groups(rows, distributions)
    for name, value in (("measurements", rows), ("seed_and_ci", estimates), ("paired_deltas", deltas),
                        ("fscore_rankings", rankings), ("spatial_blocks", region_rows)):
        csv_file(args.out / (name + ".csv"), value)
    protocol = {"block_side_m": meta["block_m"], "block_origin_scan_m": meta["block_origin_scan_m"],
                "spatial_blocks_in_bootstrap_universe": len(universe), "spatial_block_rows": len(region_rows),
                "bootstrap_replicates": BOOT_REPLICATES, "bootstrap_seed": BOOT_SEED,
                "uncertainty": "Paired percentile spatial block bootstrap. Resample common occupied blocks with replacement, "
                "rebuild ratios and F-scores from block hit counts, and average the resulting metrics over the three fixed mesh seeds. "
                "The 120k-minus-60k interval uses the same block draws in both arms. Geometry and nearest-neighbor destinations stay fixed.",
                "distance_quantile_uncertainty": "CI uses 1 mm histogram bin midpoints. Original and per-block quantiles are exact.",
                "seed_variance": "sample variance (denominator N-1) of the observed conditional area samples, N=3",
                "scan_voxels_per_case": meta["scan_voxels"]}
    (args.out / "bootstrap_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    main()
