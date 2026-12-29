"""Join the already-scored confirmation files and export compact evidence."""
import csv
import sys
from pathlib import Path
from statistics import median

from scripts.phase12.runtime import REPO, read, sha, write
from scripts.phase17.scene.association import PRIMARY, analyze

DATASETS = {"room17": "new_room_001", "route17": "old_route_001"}


def ratio(a, b):
    return a / b if b else None


def asset_columns(feature, plans):
    plan = plans["B0"]
    winner = feature["five"][plan["rank"] - 1] if plan["rank"] else None
    render = winner["render"][0] if winner else {}
    masks = feature["A"][0]["scores"] if feature["A"] else None
    common = masks["V-common"][0]["n"] if masks else None
    held = masks["V-held"][0]["n"] if masks else None
    textured = render.get("texture")
    return {
        "estimated_a_hit_pixels": render.get("pixels"),
        "estimated_a_far_pixels": render.get("far"),
        "estimated_a_boundary_pixels": render.get("boundary"),
        "query_textured_windows": textured,
        "a_candidate_geometric_windows": render.get("geometric"),
        "a_candidate_base_windows": render.get("base"),
        "a_candidate_safe_windows": render.get("safe"),
        "a_candidate_fit_held_windows": render.get("held"),
        "a_common_windows": common,
        "a_common_cells": masks["V-common"][0]["cells"] if masks else None,
        "a_held_windows": held,
        "a_held_cells": masks["V-held"][0]["cells"] if masks else None,
        "a_common_fraction_of_query_textured": ratio(common, textured) if common is not None else None,
        "a_fraction_common_removed_by_fit": ratio(common - held, common) if common is not None else None,
        "a_vheld_gap": plans["V-held"]["gap"],
        "a_vheld_reason": plans["V-held"]["reason"],
        "b_vheld_reason": plans["B/V-held"]["reason"],
        "b0_rank": plan["rank"],
        "a_vheld_rank": plans["V-held"]["rank"],
        "a_10m_rank": plans["10m/A"]["rank"],
        "b_vheld_reject": plans["B/V-held"]["rejected"],
        "b_10m_reject": plans["10m/B"]["rejected"],
    }


def main(root):
    eval_root = root / "confirm_eval_001"
    old_seal = root / "sealed_001/seal.json"
    old = read(old_seal)
    evaluation = read(eval_root / "seal.json")
    if evaluation["blind"] != sha(old_seal) or len(old["jobs"]) != 8:
        raise ValueError("Missing immutable eight-job blind confirmation archive")
    evidence = REPO / "study/phase17/evidence/scene"
    result = {}
    for batch, dirname in DATASETS.items():
        group = root / "scene/diagnostics" / batch
        job = batch + "_AlexNet_V11_001"
        path = root / "deploy" / job
        feature_path = path / "visual/features.json"
        decision_path = path / "decisions.json"
        eval_path = eval_root / (batch + ".json")
        summary_path = group / "summary.json"
        frames_path = group / "frames.csv"
        expected_features = read(path / "visual/receipt.json")["files"]["features.json"]
        if (sha(decision_path) != old["jobs"][job]["decision"] or
                sha(eval_path) != evaluation["files"][eval_path.name] or
                sha(feature_path) != expected_features or
                sha(eval_root / "seal.json") != read(group / "score_parent.json")["sha256"] or
                sha(frames_path) != read(summary_path)["frames_sha256"]):
            raise ValueError(f"Sealed input digest mismatch: {batch}")
        decisions = read(decision_path)
        wrapper = group / "decision_wrapper.json"
        write(wrapper, {"decisions": decisions})
        analyze(frames_path, wrapper, eval_path, feature_path, group / "association.json")
        diagnostics = read(summary_path)
        associations = read(group / "association.json")
        individual = {row["id"]: row for row in associations.pop("rows")}
        features = read(feature_path)[PRIMARY]
        design = read(root / "scene" / dirname / "design/geometry.json")
        geometry = {row["id"]: row for segment in design["segments"] for row in segment["metrics"]}
        with frames_path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        columns = ("id", "segment", "distance_band", "nearest_same_heading_m", "w_valid", "a_valid",
                   "shared", "a_missing_on_w", "q5_good", "q20_good", "rgb_mae_shared",
                   "rgb_mean_a_minus_w_shared", "a_depth_edge_risk", "a_first_hit_gt_10m",
                   "w_first_hit_gt_10m", "a_valid_textured_16px_centers", "a_valid_16px_centers")
        table = []
        for raw in rows:
            key = raw["id"]
            stats = individual[key]
            row = {k: raw[k] for k in columns}
            row.update(visibility_overlap_to_reference=geometry[key]["visible_overlap"],
                       **asset_columns(features[key], decisions[PRIMARY][key]["plans"]))
            row.update({k: stats[k] for k in ("n_solved", "b0_error", "b0_severe", "b0_strict",
                        "a_strict", "a_missed_available_strict", "a_insufficient",
                        "b_insufficient", "b_false_reject", "b_blocked_severe",
                        "b_returned_wrong", "full_a_n", "clipped_a_n",
                        "full_b_n", "clipped_b_n", "full_candidate_far_pixels", "clip_changed_a", "clip_changed_b")})
            table.append(row)
        compact = evidence / f"{batch}_aw.csv"
        with compact.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        with compact.open(newline="") as stream:
            reopened = list(csv.DictReader(stream))
            counts = {k: sum(int(r[k]) for r in reopened) for k in ("w_valid", "shared", "q5_good", "q20_good")}
            for field, count in (("q5", "q5_good"), ("q20", "q20_good"), ("shared_coverage", "shared")):
                assert counts[count] / counts["w_valid"] == diagnostics["aggregate"][field]["pixel_ratio"]
        result[batch] = {"asset": diagnostics, "association": associations,
                         "decision_sha256": sha(decision_path), "blind_sha256": sha(old_seal),
                         "score_sha256": sha(eval_root / "seal.json"), "evidence_csv_sha256": sha(compact)}
        a = diagnostics["aggregate"]
        print(batch, a, {k:v for k,v in associations["far_ablation"].items() if k != "relevant_frames"},
              "nearest_same_heading_median_m", median(float(r["nearest_same_heading_m"]) for r in rows), flush=True)
        print(batch, "segment Q20", {s:v["q20"]["pixel_ratio"] for s,v in diagnostics["by_segment"].items()},
              "affect", {s:{k:v[k]["N"] for k in ("true","false")} for s,v in associations["by_outcome"].items()},
              flush=True)
    write(evidence / "confirmed_asset_association.json", result)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(strict=True))
