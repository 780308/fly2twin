"""Recover Phase II image-only motion evidence with explicit Phase III partitions."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from audit_clock import MAX_GAP_NS, WINDOWS, json_save, paths, read_csv, save_csv
from camera_clock import estimate_pairs


def run(window, root):
    directory = root / window
    _, _, p2 = paths(window)
    visual = p2 / "visual"
    rows = read_csv(visual / "frames.csv")
    camera = json.loads((visual / "camera.json").read_text())
    phase2 = {(int(r["start_sample"]), int(r["end_sample"])) for r in
              read_csv(p2 / "visual_clock/pair_residuals.csv")}
    cv2.setNumThreads(4)
    cv2.setRNGSeed(42)
    image_only = estimate_pairs(visual / "images", rows, np.array(camera["K_pinhole"]))
    with np.load(directory / "measurements.npz") as data:
        pose_ns = data["pose_ns"]
    times = np.array([int(row["header_ns"]) for row in rows])
    learned_edge_ids = set()
    nominal_holdout = {i for i, row in enumerate(rows) if row["spatial_fit"] == "False"}
    edge_records, partitions = [], {"train": [], "time_holdout": [], "spatial_holdout": []}
    for a, b, attitude, direction, n, essential, cheirality, grid in image_only:
        spatial_holdout = a in nominal_holdout or b in nominal_holdout
        temporal_holdout = a >= 420 and b >= 420
        # Preserve a common pose support domain over the historical full clock grid.
        support = times[a] - 300_000_000 >= pose_ns[0] and times[b] + 300_000_000 <= pose_ns[-1]
        for t in (times[a], times[b]):
            lo = np.searchsorted(pose_ns, t - 300_000_000, side="right") - 1
            hi = np.searchsorted(pose_ns, t + 300_000_000, side="right")
            support &= 0 <= lo < hi < len(pose_ns) and np.max(np.diff(pose_ns[lo:hi+1])) <= MAX_GAP_NS
        group = ("excluded_clock_support" if not support else "time_holdout" if temporal_holdout else
                 "spatial_holdout" if spatial_holdout else "train")
        if group == "train":
            learned_edge_ids.update((a, b))
        if support:
            partitions[group].append((a, b, attitude, direction))
        edge_records.append([a, b, rows[a]["image"], rows[b]["image"], times[a], times[b], group,
                             spatial_holdout, temporal_holdout, n, essential, cheirality, grid,
                             (a, b) in phase2])
    assert not learned_edge_ids & nominal_holdout
    assert max(learned_edge_ids) < 420
    save_csv(directory / "observation_manifest.csv", [
        "left", "right", "left_image", "right_image", "left_header_ns", "right_header_ns",
        "partition", "spatial_holdout_endpoint", "both_temporal_holdout", "mutual_matches",
        "essential_inliers", "cheirality_inliers", "grid_bins", "in_phaseII_clock_pairs",
    ], edge_records)
    for group, values in partitions.items():
        a, b, matrices, directions = zip(*values)
        ids = np.column_stack([a, b])
        np.savez(directory / f"pairs_{group}.npz", ids=ids, times_ns=times[ids],
                 rotation=np.array(matrices), direction=np.array(directions))
    counts = Counter(row[6] for row in edge_records)
    historical_train = {edge for edge in phase2 if edge[1] < 420}
    summary = {
        "phaseII_frozen_rgb_count": len(rows),
        "phaseII_spatial_holdout_count": len(nominal_holdout),
        "phaseII_temporal_cut_sample": 420,
        "two_view_attempted_pairs": sum(not (a < 420 <= a + step)
                                        for a in range(3, len(rows) - 8, 3) for step in (2, 4, 7)),
        "high_quality_image_only": len(image_only),
        "partition_counts": dict(counts),
        "train_endpoints": len(learned_edge_ids),
        "train_endpoint_intersect_with_spatial_holdout": sorted(learned_edge_ids & nominal_holdout),
        "train_endpoint_intersect_with_temporal_holdout": sorted(i for i in learned_edge_ids if i >= 420),
        "phaseII_historical_clock_train_edges": len(historical_train),
        "phaseII_historical_clock_train_edges_touching_spatial_holdout": sum(
            any(i in nominal_holdout for i in edge) for edge in historical_train),
        "phaseII_historical_clock_train_unique_spatial_holdout_frames": len(
            {i for edge in historical_train for i in edge if i in nominal_holdout}),
    }
    json_save(directory / "observations.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("window", choices=WINDOWS)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.window, args.out)
