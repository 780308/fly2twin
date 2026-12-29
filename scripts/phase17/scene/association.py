"""Join already-scored localization outcomes with withheld A/W properties."""
import argparse
import csv
from pathlib import Path
from statistics import mean

from scripts.phase12.runtime import read, sha, write

PRIMARY = "AlexNet_V11_X"


def get_tags(path, key=None):
    doc = read(path)
    return doc[key][PRIMARY] if key else doc[PRIMARY]


def combine(frame, decisions, result, features):
    methods = result["methods"]
    b0, a, b = (methods[k] for k in ("B0", "V-held", "B/V-held"))
    clipped_a, clipped_b = (methods[k] for k in ("10m/A", "10m/B"))
    ap, bp, ca, cb = (decisions["plans"][k] for k in ("V-held", "B/V-held", "10m/A", "10m/B"))
    solves = [row for row in features["five"] if row["status"] == "SOLVED"]
    has_strict = any(row is not None and row["strict"] for row in result["candidates"])
    far = sum(row["render"][0]["far"] for row in solves)
    a_world = features["A"]
    a_full, a_clip = ((x["scores"]["V-held"][0]["n"] for x in a_world) if a_world else (0, 0))
    b_world = features["B"]
    b_full, b_clip = ((x["scores"]["V-held"][0]["n"] for x in b_world) if b_world else (0, 0))
    return dict(
        id=frame["id"], segment=frame["segment"], distance_band=frame["distance_band"],
        w_valid=int(frame["w_valid"]), asset_q5=int(frame["q5_good"]), asset_q20=int(frame["q20_good"]),
        asset_shared=int(frame["shared"]), q20=float(frame["q20"]) if frame["q20"] else None,
        a_depth_edge_risk=int(frame["a_depth_edge_risk"]),
        a_valid=int(frame["a_valid"]), rgb_mae=float(frame["rgb_mae_shared"]) if frame["rgb_mae_shared"] else None,
        n_solved=len(solves), b0_correct=bool(b0 and b0["correct"]), b0_error=bool(b0 and not b0["correct"]),
        b0_strict=bool(b0 and b0["strict"]), b0_severe=bool(b0 and b0["severe"]),
        multisolves_with_strict_alternative=len(solves) > 1 and has_strict and not b0["strict"],
        a_strict=bool(a and a["strict"]), a_missed_available_strict=has_strict and not bool(a and a["strict"]),
        a_insufficient=len(solves) > 1 and ap["reason"] == "INSUFFICIENT_EVIDENCE",
        b_insufficient=len(solves) == 1 and bp["reason"] == "INSUFFICIENT_EVIDENCE",
        b_reject=bp["rejected"], b_false_reject=bool(bp["rejected"] and b0 and b0["correct"]),
        b_blocked_severe=bool(bp["rejected"] and b0 and b0["severe"]),
        b_returned_wrong=bool(b and not b["correct"]),
        full_a_n=a_full, clipped_a_n=a_clip, full_b_n=b_full, clipped_b_n=b_clip,
        full_candidate_far_pixels=far,
        clip_changed_a=ap["rank"] != ca["rank"],
        clip_changed_b=bp["rejected"] != cb["rejected"],
        clipped_a_strict=bool(clipped_a and clipped_a["strict"]),
        clipped_b_correct=bool(clipped_b and clipped_b["correct"]),
        clipped_b_wrong=bool(clipped_b and not clipped_b["correct"]),
    )


def summarize(rows):
    result = {"N": len(rows)}
    for key in ("b0_error", "b0_severe", "b0_strict", "multisolves_with_strict_alternative",
                "a_strict", "a_missed_available_strict", "a_insufficient", "b_insufficient",
                "b_reject", "b_blocked_severe", "b_false_reject", "b_returned_wrong"):
        result[key] = sum(row[key] for row in rows)
    w_valid = sum(row["w_valid"] for row in rows)
    result["q20_pixel_ratio"] = sum(r["asset_q20"] for r in rows) / w_valid if w_valid else None
    for key in ("q20", "rgb_mae"):
        values = [r[key] for r in rows if r[key] is not None]
        result[key + "_frame_mean"] = mean(values) if values else None
    return result


def analyze(asset, decisions, evaluation, features, output):
    with asset.open(newline="") as stream:
        truth = {r["id"]: r for r in csv.DictReader(stream)}
    picks = get_tags(decisions, "decisions")
    assessment = get_tags(evaluation, "results")
    learned = get_tags(features)
    if not (len(truth) == 40 and set(truth) == set(picks) == set(assessment) == set(learned)):
        raise ValueError("A/W, blind verification and scored summaries must describe the same 40 queries")
    rows = [combine(truth[key], picks[key], assessment[key], learned[key]) for key in sorted(truth)]
    categories = ("b0_error", "a_missed_available_strict", "a_insufficient", "b_insufficient", "b_false_reject")
    effects = {}
    for name in categories:
        effects[name] = {"true": summarize([r for r in rows if r[name]]),
                         "false": summarize([r for r in rows if not r[name]])}
    far_focus = {r["id"]: {k: r[k] for k in ("n_solved", "full_candidate_far_pixels", "full_a_n",
                   "clipped_a_n", "full_b_n", "clipped_b_n", "clip_changed_a", "clip_changed_b",
                   "a_strict", "clipped_a_strict", "b_returned_wrong", "clipped_b_wrong")}
                 for r in rows if (r["full_candidate_far_pixels"] or r["clip_changed_a"] or r["clip_changed_b"])}
    write(output, dict(
        parent_sha256={"asset": sha(asset), "decisions": sha(decisions),
                       "evaluation": sha(evaluation), "features": sha(features)},
        independent_truth_properties=True, tag=PRIMARY, aggregate=summarize(rows),
        by_segment={v: summarize([r for r in rows if r["segment"] == v]) for v in sorted({r["segment"] for r in rows})},
        by_distance={v: summarize([r for r in rows if r["distance_band"] == v])
                     for v in sorted({r["distance_band"] for r in rows})},
        by_outcome=effects, rows=rows,
        far_ablation=dict(
            held_pose_and_search_fixed=True,
            frame_n_with_a_far_hits=sum(row["full_candidate_far_pixels"] > 0 for row in rows),
            frame_n_with_more_a_support=sum(row["full_a_n"] > row["clipped_a_n"] for row in rows),
            frame_n_with_more_b_support=sum(row["full_b_n"] > row["clipped_b_n"] for row in rows),
            frame_n_with_rerank_change=sum(row["clip_changed_a"] for row in rows),
            frame_n_with_reject_change=sum(row["clip_changed_b"] for row in rows),
            full_rescues_strict=sum(row["a_strict"] and not row["clipped_a_strict"] for row in rows),
            full_loses_strict=sum(row["clipped_a_strict"] and not row["a_strict"] for row in rows),
            full_returns_additional_errors=sum(row["b_returned_wrong"] and not row["clipped_b_wrong"] for row in rows),
            full_returns_fewer_errors=sum(row["clipped_b_wrong"] and not row["b_returned_wrong"] for row in rows),
            relevant_frames=far_focus)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("asset", "decisions", "evaluation", "features", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    analyze(**vars(p.parse_args()))
