"""Read back M5 arms and compare the 4M/8M/16M paired spatial distributions."""
import argparse
import csv
from pathlib import Path

import numpy as np

from extension import BUDGETS, HISTORY, M5, json_read, previous, digest_info
from summarize import (BOOT_REPLICATES, BOOT_SEED, METRICS, THRESHOLDS, block_coordinate, csv_file,
                       fscore, interval, ratio, report_groups, spatial_rows)


OLD_BUDGET = 4_000_000
TOLERANCE_F5 = .001


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def reopen_arm(directory, json_path):
    row = json_read(json_path)
    block_path = directory / row["blocks_npz"]
    with np.load(block_path, allow_pickle=False) as source:
        arrays = dict(source)
    if row.get("blocks_sha256") is not None and previous.sha(block_path) != row["blocks_sha256"]:
        raise ValueError(f"Block receipt digest differs: {block_path}")
    for prefix, denominator, metric in (("pred", "predicted_voxels", "precision"), ("scan", "scan_voxels", "recall")):
        ids, counts, hits, hist, quantiles = (arrays[f"{prefix}_{k}"]
                                               for k in ("id", "count", "hits", "hist", "exact_q_mm"))
        if np.any(np.diff(ids) <= 0) or counts.sum(dtype=np.int64) != row[denominator] or np.any(counts <= 0):
            raise ValueError(f"Block IDs or totals differ for {json_path}")
        if (not all(np.issubdtype(a.dtype, np.integer) for a in (counts, hits, hist))
                or not np.array_equal(hist.sum(axis=1, dtype=np.int64), counts)
                or np.any(hits < 0) or np.any(hits > counts[:, None]) or not np.isfinite(quantiles).all()):
            raise ValueError(f"Invalid block evidence for {json_path}")
        exact_hits = hits.sum(axis=0, dtype=np.int64)
        if not np.array_equal(exact_hits, [row[f"{metric}_hits_{t}mm"] for t in THRESHOLDS]):
            raise ValueError(f"Block hit counts fail to reconstruct {json_path}")
        for i, t in enumerate(THRESHOLDS):
            if abs(exact_hits[i] / row[denominator] - row[f"{metric}_{t}mm"]) > 1e-15:
                raise ValueError(f"Precision/recall readback disagrees: {json_path}")
    for t in THRESHOLDS:
        p, r = row[f"precision_{t}mm"], row[f"recall_{t}mm"]
        if abs(float(fscore(np.array(p), np.array(r))) - row[f"fscore_{t}mm"]) > 1e-15:
            raise ValueError(f"F-score readback disagrees: {json_path}")
    if row["scan_voxels"] != 6_251_918:
        raise ValueError(f"Scan reference changed for {json_path}")
    return row, arrays


def draw_weights(universe):
    return np.random.default_rng(BOOT_SEED).multinomial(
        len(universe), np.full(len(universe), 1 / len(universe)), size=BOOT_REPLICATES)


def accumulate(arrays, universe, weights, overflow_mm):
    # Nonnegative integer inputs and bounded integer partial sums make float64
    # BLAS accumulation exact. Also recheck every denominator and threshold
    # hit with an independent int64 product and spot-check histogram products.
    result, directional = {}, {}
    maximum_total = 0
    for prefix, direction in (("pred", "prediction_to_scan"), ("scan", "scan_to_prediction")):
        ids = arrays[f"{prefix}_id"]
        chosen = np.searchsorted(universe, ids)
        if not np.array_equal(universe[chosen], ids):
            raise ValueError("Missing queried blocks in common domain")
        focus = weights[:, chosen].astype(np.int64, copy=False)
        hits = arrays[f"{prefix}_hits"]
        count = arrays[f"{prefix}_count"]
        upper = int(count.max()) * int(weights.sum(axis=1).max())
        if upper >= 2**53:
            raise ValueError("Unable to guarantee exact float64 integer sums")
        raw = np.column_stack((count, hits))
        hits_out = focus.astype(np.float64) @ raw.astype(np.float64)
        if not np.array_equal(hits_out, focus @ raw.astype(np.int64)):
            raise ValueError("Float64 threshold aggregation disagrees with int64")
        maximum_total = max(maximum_total, int(hits_out[:, 0].max()))
        directional[prefix] = ratio(hits_out[:, 1:], hits_out[:, :1])
        block_hist = arrays[f"{prefix}_hist"]
        hist = focus.astype(np.float64) @ block_hist.astype(np.float64)
        sample = np.array([0, len(hist)//2, len(hist)-1, int(np.argmax(hits_out[:, 0]))])
        if not np.array_equal(hist[sample], focus[sample] @ block_hist.astype(np.int64)):
            raise ValueError("Float64 histogram aggregation disagrees with int64")
        if not np.array_equal(hist.sum(axis=1), hits_out[:, 0]):
            raise ValueError("Histogram does not close to the point-count denominator")
        cdf = np.cumsum(hist, axis=1)
        for pct, suffix in ((.50, "p50"), (.90, "p90")):
            rank = np.ceil(pct * cdf[:, -1])
            mm = np.argmax(cdf >= rank[:, None], axis=1).astype(np.float64) + .5
            if np.any((mm > overflow_mm) | (rank <= 0)):
                raise ValueError("Requested distance quantile outside the retained histogram")
            result[f"{direction}_{suffix}_mm"] = mm
    for i, t in enumerate(THRESHOLDS):
        p, r = (directional[prefix][:, i] for prefix in ("pred", "scan"))
        result[f"precision_{t}mm"], result[f"recall_{t}mm"] = p, r
        result[f"fscore_{t}mm"] = fscore(p, r)
    return np.column_stack([result[metric] for metric in METRICS]), maximum_total


def signature(row):
    return tuple(row[key] for key in ("mesh", "sampling", "budget", "seed"))


def arm_domain(records):
    return np.unique(np.concatenate([blocks[f"{prefix}_id"] for _, blocks in records for prefix in ("pred", "scan")]))


def summarize_distributions(records, universe, weights, max_mm):
    samples, max_count = {}, 0
    for row, blocks in records:
        sims, largest = accumulate(blocks, universe, weights, max_mm)
        samples[signature(row)] = sims
        max_count = max(max_count, largest)
    return samples, max_count


def budget_changes(budget_rows, boot):
    grouped = {signature(row): row for row in budget_rows}
    rows = []
    for lo, hi in ((OLD_BUDGET, BUDGETS[0]), BUDGETS):
        for mesh in previous.MESHES:
            low_keys = [(mesh, "area", lo, seed) for seed in previous.SEEDS]
            high_keys = [(mesh, "area", hi, seed) for seed in previous.SEEDS]
            sims = np.mean([boot[b] - boot[a] for a, b in zip(low_keys, high_keys)], axis=0)
            for j, metric in enumerate(METRICS):
                by_seed = np.array([grouped[b][metric] - grouped[a][metric] for a, b in zip(low_keys, high_keys)])
                qlo, qhi = interval(sims[:, j])
                rows.append({"mesh": mesh, "budget_from": lo, "budget_to": hi, "metric": metric,
                             "mean_change": float(by_seed.mean()), "seed_delta_sd": float(by_seed.std(ddof=1)),
                             "delta_seed_42": float(by_seed[0]), "delta_seed_31415": float(by_seed[1]),
                             "delta_seed_20261201": float(by_seed[2]),
                             "paired_spatial_ci95_low": qlo, "paired_spatial_ci95_high": qhi})
    return rows


def decisions(deltas, rankings, changes):
    ranking = {}
    for t in THRESHOLDS:
        metric = f"fscore_{t}mm"
        hi = [row for row in deltas if row["budget"] in BUDGETS and row["metric"] == metric]
        signs = [1 if row["spatial_delta_ci95_low"] > 0 else
                 -1 if row["spatial_delta_ci95_high"] < 0 else 0 for row in hi]
        seed_signs = [int(np.sign(row["delta_120k_minus_60k"])) for row in rankings
                      if row["budget"] in BUDGETS and row["metric"] == metric]
        stable = signs[0] != 0 and all(sign == signs[0] for sign in signs + seed_signs)
        if stable:
            conclusion = "120k_stable" if signs[0] > 0 else "60k_stable"
        else:
            conclusion = "inconclusive_at_16M" if signs[-1] == 0 else "16M_interval_sign_only"
        ranking[str(t)] = {"classification": conclusion, "interval_signs_8M_16M": signs,
                           "all_six_seed_signs": seed_signs}
    F5 = {row["mesh"]: row["mean_change"] for row in changes
          if row["budget_to"] == BUDGETS[-1] and row["metric"] == "fscore_5mm"}
    return {"ranking": ranking, "F5_engineering_tolerance_fraction": TOLERANCE_F5,
            "F5_change_from_8M_to_16M_fraction": F5,
            "F5_above_tolerance_in_at_least_one_mesh": any(abs(d) > TOLERANCE_F5 for d in F5.values())}


def run(out):
    results = out / "results"
    summary = out / "summary"
    summary.mkdir()
    meta = json_read(results / "M5_inputs.json")
    preflight = json_read(out / "preflight.json")
    historical_dir = HISTORY / "results/arms"
    new_dir = results / "arms"
    old_records = [reopen_arm(historical_dir, path) for path in sorted(historical_dir.glob("*.json"))]
    new_records = [reopen_arm(new_dir, path) for path in sorted(new_dir.glob("*.json"))]
    for data in preflight["historical_arm_artifacts"].values():
        if previous.sha(Path(data["path"])) != data["sha256"]:
            raise ValueError("Old JSON or NPZ modified after input preflight")
    for key, data in meta["inputs"].items():
        if previous.sha(Path(data["path"])) != data["sha256"]:
            raise ValueError(f"Frozen input modified after scoring: {key}")
    for data in meta["frozen_reference"]:
        if previous.sha(Path(data["path"])) != data["sha256"]:
            raise ValueError("Frozen prepared reference changed")
    if len(old_records) != 32 or len(new_records) != 12:
        raise ValueError("Readback requires all 32 prior arms and exactly 12 new arms")
    expected = {(mesh, "area", n, seed) for mesh in previous.MESHES for n in BUDGETS for seed in previous.SEEDS}
    if {signature(row) for row, _ in new_records} != expected:
        raise ValueError("New sample matrix is incomplete")
    old_4m = [(row, blocks) for row, blocks in old_records if row["budget"] == OLD_BUDGET]
    old_domain = arm_domain(old_records)
    protocol = json_read(M5 / "confidence_intervals/bootstrap_protocol.json")
    if len(old_domain) != protocol["spatial_blocks_in_bootstrap_universe"]:
        raise ValueError("Failed to reconstruct the full historical 355-block universe")
    common = np.union1d(old_domain, arm_domain(new_records))
    added = np.setdiff1d(common, old_domain)
    legacy_weights = draw_weights(old_domain)
    legacy, legacy_max = summarize_distributions(old_4m, old_domain, legacy_weights, meta["histogram_overflow_mm"])
    old_rows = [row for row, _ in old_4m]
    _, old_deltas, _ = report_groups(old_rows, legacy)
    published = [row for row in read_csv(M5 / "confidence_intervals/paired_deltas.csv")
                 if int(row["budget"]) == OLD_BUDGET]
    fields = ("delta_120k_minus_60k", "spatial_delta_ci95_low", "spatial_delta_ci95_high")
    for expected_metric, actual in zip(published, old_deltas):
        if expected_metric["metric"] != actual["metric"] or any(
                abs(float(expected_metric[k]) - actual[k]) > 1e-12 for k in fields):
            raise ValueError(f"Original 4M published paired CI does not reproduce: {actual['metric']}")

    weights = draw_weights(common)
    assert np.all(weights.sum(axis=1) == len(common))
    records = old_4m + new_records
    rows = [row for row, _ in records]
    boot, maximum_total = summarize_distributions(records, common, weights, meta["histogram_overflow_mm"])
    regions = [block for row, arrays in records for block in spatial_rows(row, arrays, common, meta["block_m"])]
    estimates, deltas, rankings = report_groups(rows, boot)
    changes = budget_changes(rows, boot)
    tables = (("new_arms", [row for row, _ in new_records]), ("historical_4m", old_rows),
              ("historical_published_4m_intervals", published), ("seed_and_ci", estimates),
              ("paired_deltas", deltas), ("fscore_rankings", rankings), ("budget_changes", changes),
              ("spatial_blocks", regions))
    for label, table in tables:
        csv_file(summary / (label + ".csv"), table)
    np.savez_compressed(summary / "bootstrap_weights.npz", historical_block_ids=old_domain,
                        historical_weights=legacy_weights.astype(np.uint16),
                        common_block_ids=common, common_weights=weights.astype(np.uint16))

    provenance = {
        "prior_artifact_readback": len(old_records), "new_artifact_readback": len(new_records),
        "case_closure": "Reopened NPZ block counts, integer hit counts and histograms, validated nsample totals, reconstructed P/R/F",
        "scan_count_per_arm": meta["scan_voxels"], "historic_arm_count_for_union": len(old_records),
        "historic_blocks_retained": len(old_domain), "common_blocks": len(common),
        "added_block_ids_scan_grid": [block_coordinate(key) for key in added.tolist()],
        "bootstrap_replicates": BOOT_REPLICATES, "bootstrap_rng": "numpy default_rng multinomial",
        "bootstrap_seed": BOOT_SEED, "block_origin_scan_m": meta["block_origin_scan_m"], "block_size_m": meta["block_m"],
        "reproduced_published_4M_domain": True, "reproduced_published_4M_metrics_and_intervals": len(published),
        "distance_precision": "Full-domain and per-block P50/P90 read back as exact nearest-neighbor order statistics; bootstrap distance quartiles use 1 mm-bin midpoints",
        "accumulation": "Float64 exact integer-domain accumulation with int64 checks on all threshold/denominator outputs and diagnostic histogram draws",
        "max_bootstrap_directional_count_common": maximum_total,
        "max_bootstrap_directional_count_old": legacy_max,
        "ready_for_review": [digest_info(new_dir / row["blocks_npz"]) for row, _ in new_records],
        **decisions(deltas, rankings, changes),
    }
    previous.write(summary / "bootstrap_readback_and_decision.json", provenance)
    print(f"Reopened {len(new_records)} new case outputs and {len(old_records)} previously measured cases.")
    print(f"Paired {BOOT_REPLICATES} draws in {len(common)} common blocks, max count {maximum_total:,}; "
          f"reproduced {len(published)} prior 4M intervals.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
