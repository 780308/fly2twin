"""Apply the frozen world-space gates to complete, sealed pixel rankings."""

from collections import Counter
from itertools import groupby
from math import comb

import numpy as np

from scripts.phase13.evaluation import R_DEGREES, T_METRES, errors, join, quantiles, rate, summarize

THRESHOLDS_M = (0.45, T_METRES, 0.55)
PRIMARY = f"{T_METRES:.2f}"
SHUFFLE_SEED = 13


def geometry(query, gallery):
    shape = len(query), len(gallery)
    if not all(shape):
        return (np.empty(shape),) * 3
    metres, degrees, _ = errors(query, gallery)
    p = np.array([frame["c2w"] for frame in query])[:, :2, 3]
    q = np.array([frame["c2w"] for frame in gallery])[:, :2, 3]
    horizontal = np.linalg.norm(p[:, None] - q[None, :], axis=2)
    return metres, degrees, horizontal


def rows_for(query, gallery, ranking, query_images, gallery_ids, distances, gate):
    metres, degrees, horizontal = distances
    eligible = (metres <= gate) & (degrees <= R_DEGREES)
    g_index = {row["id"]: i for i, row in enumerate(gallery)}
    available = {g_index[frame_id] for frame_id in gallery_ids}
    available_indices = sorted(available)
    ranks, similarities = [], []
    for frame in query:
        items = ranking.get(frame["id"], [])
        ranks.append(np.asarray([g_index[item["id"]] for item in items], dtype=int))
        similarities.append([item["cosine"] for item in items])
    result = join(query, gallery, ranks, similarities, available, (metres, degrees, eligible))
    for i, (camera, row) in enumerate(zip(query, result, strict=True)):
        status = query_images.get(row["id"], {}).get("status", "MISSING")
        num_available = int(eligible[i, available_indices].sum())
        gallery_count = len(gallery)
        no_hit = gallery_count - row["eligible_count"]
        listed = len(row["list5"])
        row.update(
            segment=camera.get("segment"), query_rgb_status=status,
            available_eligible_count=num_available, available_match=bool(num_available),
            ranked_candidates=len(available) if status == "PASS" else 0,
            nearest_translation_m=float(metres[i].min()) if gallery else None,
            nearest_horizontal_m=float(horizontal[i].min()) if gallery else None,
            nearest_rotation_deg=float(degrees[i].min()) if gallery else None,
            translation_only_count=int((metres[i] <= gate).sum()),
            horizontal_only_count=int((horizontal[i] <= gate).sum()),
            rotation_only_count=int((degrees[i] <= R_DEGREES).sum()),
            horizontal_and_rotation_count=int(((horizontal[i] <= gate) & (degrees[i] <= R_DEGREES)).sum()),
            shuffled_expected_top1=(row["eligible_count"] / gallery_count if listed else 0.0),
            shuffled_expected_top5=(1 - comb(no_hit, listed) / comb(gallery_count, listed) if listed else 0.0),
        )
        if row["best"] is not None:
            row["horizontal_m"] = float(horizontal[i, g_index[row["best"]]])
        else:
            row["horizontal_m"] = None
    return result


def summary(rows):
    return {
        **summarize(rows),
        "no_geometric_candidate": sum(not r["matchable"] for r in rows),
        "no_available_geometric_candidate": sum(not r["available_match"] for r in rows),
        "query_rgb_status": dict(Counter(r["query_rgb_status"] for r in rows)),
        "randomized_top1": rate(sum(r["random_top1"] for r in rows), len(rows)),
        "randomized_top5": rate(sum(r["random_top5"] for r in rows), len(rows)),
        "randomized_expected_top1_hits": sum(r["shuffled_expected_top1"] for r in rows),
        "randomized_expected_top5_hits": sum(r["shuffled_expected_top5"] for r in rows),
    }


def grouped(rows):
    ordered = sorted(rows, key=lambda row: str(row["segment"]))
    return {str(segment): list(items) for segment, items in groupby(ordered, key=lambda row: row["segment"])}


def report_scores(query, gallery, ranking, query_images, gallery_ids):
    distances = geometry(query, gallery)
    report = {}
    for gate in THRESHOLDS_M:
        rows = rows_for(query, gallery, ranking, query_images, gallery_ids, distances, gate)
        report[f"{gate:.2f}"] = {
            "all": summary(rows),
            "matchable": summary([r for r in rows if r["matchable"]]),
            "available_matchable": summary([r for r in rows if r["available_match"]]),
            "by_segment": {key: summary(items) for key, items in grouped(rows).items()},
            "rows": rows,
        }
    return report


def pair(left, right, metrics=("top1", "top5")):
    if [(r["id"], r["segment"]) for r in left] != [(r["id"], r["segment"]) for r in right]:
        raise ValueError("Paired rows have different query ids or segment memberships")
    outcomes = {}
    for metric in metrics:
        gained = [b["id"] for a, b in zip(left, right, strict=True) if not a[metric] and b[metric]]
        lost = [a["id"] for a, b in zip(left, right, strict=True) if a[metric] and not b[metric]]
        outcomes[metric] = {
            "n": len(left), "base": rate(sum(r[metric] for r in left), len(left)),
            "treatment": rate(sum(r[metric] for r in right), len(right)),
            "gains": gained, "losses": lost, "net": len(gained) - len(lost),
        }
    return outcomes


def local_summary(rows):
    return {
        "hit": rate(sum(r["hit"] for r in rows), len(rows)),
        "solved": rate(sum(r["status"] == "SOLVED" for r in rows), len(rows)),
        "status": dict(Counter(r["status"] for r in rows)),
        "attempt_status": dict(Counter(a["status"] for r in rows for a in r["attempts"])),
        "translation_m": quantiles(r["translation_m"] for r in rows),
        "rotation_deg": quantiles(r["rotation_deg"] for r in rows),
    }
