"""Freeze the Phase XVI ICL equal-budget substitutions using public Phase XV metadata."""
import argparse
from collections import Counter
import csv
from itertools import pairwise
from pathlib import Path

import numpy as np

from scripts.phase12.runtime import REPO, read, sha, write
from scripts.phase15.select_worker import save_table


OLD = REPO / "study/phase15/evidence"
NEW = REPO / "study/phase16/evidence/selection"
WORK = REPO.parent / "fly2twin_work"
R15 = WORK / "phase15_task_real2sim/icl"
R16 = WORK / "phase16_localization_retrieval/icl"
H14 = WORK / "phase14_robot_view/icl/main_001"

T36 = "T36"
DIRECTED = "T36_directed"
DIRECTION = "T36_direction"
SEEDS = [13, 37, 73]
REMOVED = ("b332", "b334", "b342")
ADDED = ("b329", "b335", "b347")
PROBE = ("b329", "b334", "b346")
GROUPS = (T36, DIRECTED, *(f"T36_random_{seed}" for seed in SEEDS), DIRECTION)


def optical_yaw(row):
    pose = np.asarray(row["c2w"])
    x, y = pose[:2, 2]
    degrees = np.degrees(np.arctan2(y, x)) % 360
    normalized = int(round(degrees)) % 360
    assert normalized % 45 == 0 and np.isclose(degrees, 45 * round(degrees / 45), atol=1e-9)
    return normalized


def rows(path):
    with path.open(newline="") as inp:
        return list(csv.DictReader(inp))


def assignments(metadata, membership):
    scout_ids = {r["id"] for r in metadata["scouts"]}
    source = {s["site"]: s for s in metadata["sites"]}
    sites = set(membership)
    if len(sites) != len(membership) or not sites <= source.keys():
        raise ValueError("Invalid low site list")
    chosen = [r["low"] if r["site"] in sites else r["high"] for r in source.values()]
    scouts = [r for r in chosen if r["id"] in scout_ids]
    subsequent = [r for r in chosen if r["id"] not in scout_ids]
    if len(scouts) != 72 or len(chosen) != 362:
        raise ValueError("Scout or total frame budget changed")
    ordered = scouts + subsequent
    yaw = Counter(optical_yaw(source[key]["low"]) for key in sites)
    strata = Counter(source[key]["stratum"] for key in sites)
    base = np.asarray([source[key]["low"]["base_xy_m"] for key in sorted(sites)])
    pair_distance = np.linalg.norm(base[:, None] - base[None, :], axis=2)
    np.fill_diagonal(pair_distance, np.inf)
    budget = {
        "scout_high": len(scouts), "additional_high": len(subsequent) - len(sites),
        "additional_low": len(sites), "total": len(chosen),
        "height_switches": sum(a["height_m"] != b["height_m"] for a, b in pairwise(ordered)),
        "straight_xy_m": float(sum(np.linalg.norm(np.subtract(a["base_xy_m"], b["base_xy_m"]))
                                   for a, b in pairwise(ordered))),
        "unique_low_bases": len(np.unique(base.round(9), axis=0)),
        "nearest_low_base_m_quantiles_min_q25_median_q75_max":
            np.quantile(pair_distance.min(axis=1), [0, .25, .5, .75, 1]).tolist(),
        "mean_low_neighbours_within_0p10m": float((pair_distance <= .100000001).sum(axis=1).mean()),
        "low_optical_yaw_deg": dict(sorted(yaw.items())),
        "low_stratum": dict(sorted(strata.items())),
    }
    return [r["id"] for r in chosen], [r["id"] for r in ordered], budget


def rank_audit(predictions, steps, chosen):
    zeros = {r["site"] for r in predictions if int(r["visible"]) == 0}
    assert len(zeros) == 111 and not zeros.intersection(chosen)
    assert [r["site"] for r in steps] == chosen and len(steps) == 36
    comparison = []
    for i, step in enumerate(steps):
        remaining = len(predictions) - i
        assert (int(step["step"]), int(step["candidates_remaining"])) == (i + 1, remaining)
        assert step["task_fallback"] == "False" and float(step["task_gain"]) > 0
        assert int(step["predicted_features"]) > 0
        zero_task_rank = (len(zeros) - 1) / (2 * (remaining - 1))
        upper = 1 + zero_task_rank
        winner = float(step["percentile_sum"])
        assert np.isclose(winner, float(step["geometry_percentile"]) + float(step["task_percentile"]))
        assert upper < winner
        comparison.append(dict(step=i + 1, winning_site=step["site"], candidates=remaining,
                               zero_features=len(zeros), zero_task_avg_percentile=zero_task_rank,
                               zero_site_joint_upper_bound=upper, winner_joint_score=winner,
                               winner_margin_over_zero_upper_bound=winner - upper,
                               task_fallback=False))
    return zeros, comparison


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    selector_input = OLD / "tables/selector_input.json"
    paths = {name: OLD / "selection/icl" / name for name in
             ("predictions.csv", "steps_T36.csv", "selected_sites.json", "groups.json", "acquisition_order.json")}
    old_lock = OLD / "locks/icl_selection.json"
    lock = read(old_lock)
    build_roster = REPO / "study/phase14/lists/build.json"
    worker_input = R15 / "select_001/primary/input.json"
    assert sha(build_roster) == lock["parents"]["build_sha256"]
    assert sha(selector_input) == sha(worker_input)
    assert all(sha(path) == lock["products_sha256"][name] for name, path in paths.items())
    metadata = read(selector_input)
    source = {s["site"]: s for s in metadata["sites"]}
    scouts = {r["id"] for r in metadata["scouts"]}
    candidates = sorted(k for k, s in source.items() if s["high"]["id"] not in scouts)
    assert len(candidates) == 290
    predictions = rows(paths["predictions.csv"])
    assert [r["site"] for r in predictions] == candidates
    old_selected = read(paths["selected_sites.json"])
    chosen = old_selected[T36]
    zeros, comparison = rank_audit(predictions, rows(paths["steps_T36.csv"]), chosen)
    yaw_counts = Counter(optical_yaw(source[k]["low"]) for k in candidates)
    yaw_zeros = Counter(optical_yaw(source[k]["low"]) for k in zeros)
    assert sum(yaw_counts[d] for d in (180, 225, 270)) == 107
    assert sum(yaw_zeros[d] for d in (180, 225, 270)) == 106
    assert set(REMOVED) <= set(chosen)
    assert set(ADDED) <= set(old_selected["G36"]) - set(chosen)
    assert all(source[k]["stratum"] == "main3_a5" for k in ADDED)
    assert all(optical_yaw(source[k]["low"]) == 225 for k in ADDED)
    assert set(PROBE) <= set(candidates) and source["b328"]["high"]["id"] in scouts
    assert all(np.allclose(source[a]["low"]["base_xy_m"], source[b]["low"]["base_xy_m"])
               for a, b in zip(ADDED, PROBE, strict=True))
    pool = sorted(set(candidates) - set(chosen) - set(ADDED))
    assert len(pool) == 251
    retained = set(chosen) - set(REMOVED)
    additions = {DIRECTED: list(ADDED),
                 **{f"T36_random_{seed}": np.random.Generator(np.random.PCG64(seed)).choice(
                     pool, size=3, replace=False).tolist() for seed in SEEDS},
                 DIRECTION: list(PROBE)}
    groups_selected = {
        T36: chosen,
        **{group: sorted(retained.union(stations)) for group, stations in additions.items()},
    }
    groups, acquisition, budgets = {}, {}, {}
    for group, members in groups_selected.items():
        groups[group], acquisition[group], budgets[group] = assignments(metadata, members)
        assert budgets[group]["additional_high"] == 254 and budgets[group]["additional_low"] == 36
    assert groups[T36] == read(paths["groups.json"])[T36]
    assert acquisition[T36] == read(paths["acquisition_order.json"])[T36]
    m36 = set(metadata["fixed_m36_sites"])
    assert m36 == set(old_selected["M36"]) and not {r["id"].split("_")[0] for r in metadata["scouts"]} & m36
    fixed = OLD / "locks/frozen_pairs.json"
    legacy_fixed = R15 / "acquisition_001/dev/fixed.json"
    fixed_ranks = {}
    for name, rank, gallery in read(fixed)["dev"]:
        rank_list = fixed_ranks.setdefault(name, [])
        assert rank == len(rank_list) + 1
        rank_list.append(gallery)
    assert len(fixed_ranks) == 40 and all(len(v) == 5 for v in fixed_ranks.values())
    assert fixed_ranks == read(legacy_fixed)
    station_audit = []
    predicted_features = {r["site"]: int(r["visible"]) for r in predictions}
    for key in sorted({"b328", *REMOVED, *ADDED, *PROBE, *(s for v in additions.values() for s in v)}):
        site = source[key]
        x, y = site["low"]["base_xy_m"]
        c2w = site["low"]["c2w"]
        station_audit.append(dict(site=key, stratum=site["stratum"], base_x_m=x, base_y_m=y,
                                  optical_center_x_m=c2w[0][3], optical_center_y_m=c2w[1][3],
                                  optical_yaw_deg=optical_yaw(site["low"]), scout=site["high"]["id"] in scouts,
                                  T36_low=key in chosen, G36_low=key in old_selected["G36"],
                                  predicted_features=predicted_features.get(key, "")))
    write(out / "selected_sites.json", groups_selected)
    write(out / "groups.json", groups)
    write(out / "acquisition_order.json", acquisition)
    write(out / "budgets.json", budgets)
    save_table(out / "stations.csv", station_audit)
    save_table(out / "zero_score_steps.csv", comparison)
    software = {
        "historical_selector_sha256": sha(REPO / "scripts/phase15/select_worker.py"),
        "freeze_sha256": sha(Path(__file__)),
        "numpy_version": np.__version__,
    }
    write(out / "preaudit.json", {
        "source_sha256": {
            "study/phase15/evidence/tables/selector_input.json": sha(selector_input),
            "study/phase14/lists/build.json": sha(build_roster),
            "phase15_task_real2sim/icl/select_001/primary/input.json": sha(worker_input),
            "study/phase15/evidence/locks/icl_selection.json": sha(old_lock),
            **{str(path.relative_to(REPO)): sha(path) for path in paths.values()},
            "study/phase15/evidence/locks/frozen_pairs.json": sha(fixed),
            "phase15_task_real2sim/icl/acquisition_001/dev/fixed.json": sha(legacy_fixed),
        },
        "software": software,
        "m90_fixed_dev_queries": len(fixed_ranks),
        "m90_fixed_pairs": sum(map(len, fixed_ranks.values())),
        "common_candidates": len(candidates),
        "predicted_zero_candidates": len(zeros),
        "T36_predicted_zero_selected": len(zeros.intersection(chosen)),
        "yaw_optical_candidate_counts": dict(sorted(yaw_counts.items())),
        "yaw_optical_zero_counts": dict(sorted(yaw_zeros.items())),
        "zero_task_rule": "rankdata(method=average), (rank-1)/(N-1). Each zero group ties at the minimum.",
        "historical_fallback_rounds": 0,
        "max_zero_joint_bound": max(r["zero_site_joint_upper_bound"] for r in comparison),
        "min_winner_joint_score": min(r["winner_joint_score"] for r in comparison),
        "min_same_round_margin": min(r["winner_margin_over_zero_upper_bound"] for r in comparison),
        "random_pool_size": len(pool),
        "random_pool_order": "lexicographic by site, exclude original T36 and three directed stations",
        "random_pool": pool,
        "random_seeds": SEEDS,
        "temporary_removed": REMOVED,
        "planned_added": additions,
        "net_changes": {group: {"remove": sorted(set(chosen) - set(members)),
                                "add": sorted(set(members) - set(chosen))}
                        for group, members in groups_selected.items()},
        "scout_relation": "The same 72 high scouts as Phase XV. Their sites exclude all fixed historical M36 low stations.",
        "inference_boundary": "Predicted zero is lack of visible landmarks in the old scout predictor, not proof of missing observable content.",
    })
    print("Frozen", {group: additions.get(group, []) for group in groups_selected})
    print("Fixed M90 lists agree", len(fixed_ranks), sum(map(len, fixed_ranks.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=NEW)
    args = parser.parse_args()
    out = args.out.resolve()
    if out != NEW and (out.parent != R16 or not out.name.startswith("select_")):
        raise ValueError("Expected a Phase XVI selection directory")
    freeze(out)


if __name__ == "__main__":
    main()
