"""Freeze TUM development and new same-sequence holdout cameras from metadata."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts/phase9/t3"))
from freeze_holdout import digest, index, poses


def csv_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def blocks(rows):
    timestamps = np.array([float(row["rgb_s"]) for row in rows])
    edges = np.linspace(timestamps[0], timestamps[-1], 6)
    membership = np.searchsorted(edges[1:-1], timestamps, side="right") + 1
    return {
        "edges_rgb_s": edges.tolist(),
        "frame_ids": {
            str(i): [int(row["frame_id"]) for row, block in zip(rows, membership, strict=True) if block == i]
            for i in range(1, 6)
        },
    }


def mocap_gaps(mocap_times, times):
    right = np.searchsorted(mocap_times, times)
    inside = (right > 0) & (right < len(mocap_times))
    right = np.clip(right, 1, len(mocap_times) - 1)
    return np.where(inside, mocap_times[right] - mocap_times[right - 1], np.inf)


def match_pairs(root, rgb_time, rgb_files, depth_time, depth_files, rgb_gaps, depth_gaps, used):
    candidates = []
    for i, timestamp in enumerate(rgb_time):
        if rgb_files[i] in used or rgb_gaps[i] > 0.040 or not (root / rgb_files[i]).is_file():
            continue
        lo, hi = np.searchsorted(depth_time, [timestamp - 0.025, timestamp + 0.025], side="left")
        for j in range(lo, hi):
            if depth_files[j] in used or depth_gaps[j] > 0.040 or not (root / depth_files[j]).is_file():
                continue
            candidates.append((abs(timestamp - depth_time[j]), i, j))
    matching = []
    used_rgb, used_depth = set(), set()
    for _, i, j in sorted(candidates):
        if i not in used_rgb and j not in used_depth:
            used_rgb.add(i)
            used_depth.add(j)
            matching.append((i, j))
    return sorted(matching)


def nearest_training(row, pose, training, training_poses):
    train_times = np.array([float(train["rgb_s"]) for train in training])
    distances = np.linalg.norm(training_poses[:, :3, 3] - pose[:3, 3], axis=1)
    relative_rotation = np.matmul(training_poses[:, :3, :3].transpose(0, 2, 1), pose[:3, :3])
    rotation_cos = (np.trace(relative_rotation, axis1=1, axis2=2) - 1) / 2
    angles = np.degrees(np.arccos(np.clip(rotation_cos, -1, 1)))
    delays = 1000 * abs(train_times - row["rgb_s"])
    nearest = {}
    for label, value in (("time", delays), ("space", distances), ("angle", angles)):
        i = np.argmin(value)
        nearest.update({
            f"nearest_{label}_train_id": int(training[i]["frame_id"]),
            f"nearest_{label}_rgb_ms": float(delays[i]),
            f"nearest_{label}_translation_m": float(distances[i]),
            f"nearest_{label}_rotation_deg": float(angles[i]),
        })
    return nearest


def freeze(work, output):
    original = work / "phase2_20261201/m6_public_rgbd_01/survey"
    phase9 = work / "phase9_20261211"
    completion = work / "phase9_completion_20261211"
    extra = completion / "t3_holdout_001"
    notes = REPO / "study/phase9/2026-12-11"
    base_protocol = notes / "P0_tum_3dgs/configs/protocol.json"
    phase9_protocol = json.loads(base_protocol.read_text())
    for name in ("frames.csv", "survey.npz", "survey.json"):
        if digest(original / name) != phase9_protocol["frozen_survey_sha256"][name]:
            raise ValueError(f"Changed historical survey metadata: {name}")
    receipt = json.loads((extra / "freeze_receipt.json").read_text())
    for name in ("frames.csv", "survey.npz"):
        if digest(extra / name) != receipt["frozen_sha256"][name]:
            raise ValueError(f"Changed extra evaluation metadata: {name}")
    if digest(extra / "frames.csv") != digest(notes / "supplement/t3/extra_91_frames.csv"):
        raise ValueError("Committed extra evaluation list does not match actual extra survey")

    raw = Path(json.loads((original / "survey.json").read_text())["dataset_root"])
    old = csv_rows(original / "frames.csv")
    training = [row for row in old if row["training"] == "True"]
    legacy = [row for row in old if row["training"] == "False"]
    extra_rows = csv_rows(extra / "frames.csv")
    if (len(training), len(legacy), len(extra_rows)) != (362, 91, 91):
        raise ValueError("Unexpected historical split counts")
    known_rgb = {row["rgb"] for row in old + extra_rows}
    known_depth = {row["depth"] for row in old + extra_rows}
    if len(known_rgb) != 544 or len(known_depth) != 544:
        raise ValueError("Overlap in frozen historical surveys")
    diagnostics = Path(__file__).with_name("diagnostics.json")
    diagnostic_data = json.loads(diagnostics.read_text())
    for role, rows in (("train", training), ("extra", extra_rows)):
        if set(map(int, diagnostic_data["known_views"][role])) - {int(row["frame_id"]) for row in rows}:
            raise ValueError(f"Diagnostics outside intended role: {role}")
    eval_report = notes / "supplement/t3/gallery/evaluation.json"
    time_blocks = {"legacy": blocks(legacy), "extra": blocks(extra_rows)}
    old_edges = json.loads(eval_report.read_text())["time_block_edges_rgb_s"]
    for role, block in time_blocks.items():
        if block["edges_rgb_s"] != old_edges[role]:
            raise ValueError(f"Historical time block boundary changed: {role}")

    rgb_metadata, depth_metadata, mocap_metadata = (raw / n for n in ("rgb.txt", "depth.txt", "groundtruth.txt"))
    rgb_time, rgb_files = index(raw, rgb_metadata.name)
    depth_time, depth_files = index(raw, depth_metadata.name)
    mocap = np.loadtxt(mocap_metadata)
    if not np.all(np.diff(mocap[:, 0]) > 0):
        raise ValueError("Motion capture timestamps must be strictly increasing")
    rgb_gaps = mocap_gaps(mocap[:, 0], rgb_time)
    depth_gaps = mocap_gaps(mocap[:, 0], depth_time)
    with np.load(original / "survey.npz", allow_pickle=False) as source:
        transform = source["T_world_from_mocap"]
        K = source["K"]
        train_ids = [int(row["frame_id"]) for row in training]
        np.testing.assert_array_equal(source["train"], train_ids)
        np.testing.assert_array_equal(source["holdout"], [int(row["frame_id"]) for row in legacy])
        training_poses = source["rgb_c2w"][source["train"]]
    for survey, rows in ((original, old), (extra, extra_rows)):
        with np.load(survey / "survey.npz", allow_pickle=False) as source:
            np.testing.assert_array_equal(K, source["K"])
            np.testing.assert_array_equal(transform, source["T_world_from_mocap"])
            for stream in ("rgb", "depth"):
                times = [float(row[f"{stream}_s"]) for row in rows]
                np.testing.assert_allclose(poses(mocap, np.array(times), transform), source[f"{stream}_c2w"],
                                           rtol=0, atol=1e-9)

    vggt_manifest = work / "phase2_20261201/m6_tum_vggt_01/prepared/manifest.json"
    vggt_rgb = {str(Path(frame["path"]).relative_to(raw))
                for frame in json.loads(vggt_manifest.read_text())["frames"]}
    phase9_visual_identity = phase9 / "visual_prepare_001/raw_inputs.sha256"
    phase9_visual_paths = {line.split()[1] for line in phase9_visual_identity.read_text().splitlines()}
    phase9_score_identity = notes / "supplement/t3/receipts/evaluated_raw_inputs.sha256"
    phase9_score_paths = {line.split()[1] for line in phase9_score_identity.read_text().splitlines()}
    visual_used = known_rgb | known_depth | vggt_rgb | phase9_visual_paths | phase9_score_paths
    map_manifests = {
        "strict_001": phase9 / "nav_tum_map_001/input_depth_manifest.csv",
        "strict_002": phase9 / "nav_tum_map_002/input_depth_manifest.csv",
        "engineering_001": phase9 / "eng_map_001/native_depth_evidence.csv",
        "strict_review": phase9 / "review_001/tum_strict_replay/input_depth_manifest.csv",
        "engineering_review": phase9 / "review_001/engineering_map_replay/native_depth_evidence.csv",
    }
    map_depth_used = {key: {row["depth_file"] for row in csv_rows(path)} for key, path in map_manifests.items()}
    all_map_depth = set().union(*map_depth_used.values())
    unseen_depth = {file for file, gap in zip(depth_files, depth_gaps, strict=True) if gap <= 0.040} - (
        visual_used | all_map_depth
    )
    matching = match_pairs(raw, rgb_time, rgb_files, depth_time, depth_files, rgb_gaps, depth_gaps, visual_used)

    # Select one metadata-eligible camera from each equally spaced time stratum.
    match_times = rgb_time[[i for i, _ in matching]]
    edges = np.linspace(match_times[0], np.nextafter(match_times[-1], np.inf), 49)
    chosen = []
    for start, end in zip(edges, edges[1:]):
        options = np.flatnonzero((match_times >= start) & (match_times < end))
        if not len(options):
            raise ValueError("Empty holdout time bin")
        choice = options[np.argmin(abs(match_times[options] - (start + end) / 2))]
        chosen.append(matching[choice])
    rgb_poses = poses(mocap, rgb_time[[i for i, _ in chosen]], transform)
    depth_poses = poses(mocap, depth_time[[j for _, j in chosen]], transform)
    holdout = []
    for n, (i, j) in enumerate(chosen):
        row = dict(frame_id=n, rgb=rgb_files[i], depth=depth_files[j], raw_index=i,
                   rgb_s=float(rgb_time[i]), depth_s=float(depth_time[j]),
                   pose_gap_s=float(max(rgb_gaps[i], depth_gaps[j])), training=False)
        holdout.append(row | nearest_training(row, rgb_poses[n], training, training_poses))

    output.mkdir(parents=True, exist_ok=True)
    blind = output / "blind"
    blind.mkdir(exist_ok=False)
    with (blind / "frames.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=holdout[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(holdout)
    np.savez(blind / "survey.npz", K=K, rgb_c2w=rgb_poses, depth_c2w=depth_poses, T_world_from_mocap=transform,
             train=np.empty(0, dtype=int), holdout=np.arange(len(holdout)))
    for role, rows in (("train", training), ("legacy", legacy), ("extra", extra_rows)):
        with (output / f"{role}.csv").open("x", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    sources = [original / name for name in ("frames.csv", "survey.npz", "survey.json")]
    sources += [extra / name for name in ("frames.csv", "survey.npz", "freeze_receipt.json")]
    sources += [rgb_metadata, depth_metadata, mocap_metadata, base_protocol, diagnostics, eval_report,
                vggt_manifest, phase9_visual_identity, phase9_score_identity, *map_manifests.values(), Path(__file__)]
    holdout_depth = {row["depth"] for row in holdout}
    write_json(output / "split.json", {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(raw),
        "status": "BLIND_PIXELS_SEALED_UNTIL_DECISION_LOCK",
        "historical_survey": str(original),
        "extra_survey": str(extra),
        "train_frames": len(training),
        "train_ids": train_ids,
        "dev": time_blocks,
        "diagnostics_sha256": digest(diagnostics),
        "training_order": "Preserve the audited historical chronological train ID array, and restrict inputs to that array",
        "rgb_depth_max_skew_s": 0.025,
        "max_mocap_gap_s": 0.040,
        "indexed_raw_rgb": len(rgb_files),
        "indexed_raw_depth": len(depth_files),
        "mocap_qualified_depth": int((depth_gaps <= 0.040).sum()),
        "visual_known_mocap_qualified_depth": len(visual_used & {
            file for file, gap in zip(depth_files, depth_gaps, strict=True) if gap <= 0.040
        }),
        "prior_vggt_rgb_count": len(vggt_rgb),
        "prior_vggt_rgb_outside_old_and_extra": len(vggt_rgb - known_rgb),
        "prior_navigation_depth_count_by_manifest": {key: len(files) for key, files in map_depth_used.items()},
        "prior_navigation_depth_overlap_by_manifest": {key: len(holdout_depth & files)
                                                        for key, files in map_depth_used.items()},
        "qualified_depth_unused_in_visual_and_nav": len(unseen_depth),
        "visual_only_candidate_unique_matches": len(matching),
        "visual_only_sealed_pairs": len(holdout),
        "selected_rgb_depth_skew_ms_min_median_max": np.percentile(
            [1000 * abs(row["rgb_s"] - row["depth_s"]) for row in holdout], [0, 50, 100]
        ).tolist(),
        "nearest_train_min_median_max": {
            key: np.percentile([row[key] for row in holdout], [0, 50, 100]).tolist()
            for key in ("nearest_time_rgb_ms", "nearest_time_translation_m", "nearest_time_rotation_deg",
                        "nearest_space_translation_m", "nearest_angle_rotation_deg")
        },
        "selection": ("Same-sequence visual-only holdout selected solely from indexed filenames, timestamps, and mocap. "
                      "Exclude all known historical visual use, then greedily pair by absolute timestamp skew. "
                      "Pick the closest pair to each of 48 equal-duration bin centers."),
        "scope": ("Visual interpolation on adjacent trajectory observations. Navigation used candidate depth already. "
                  "Visual holdout geometry can score a candidate with audited train-only visual lineage, but the "
                  "depth is not an independent test of navigation or visualizations using the navigation map."),
        "blind_time_blocks": blocks(holdout),
        "source_metadata_sha256": {str(path): digest(path) for path in sources},
        "frozen_output_sha256": {str(path.relative_to(output)): digest(path)
                                 for path in (blind / "frames.csv", blind / "survey.npz", output / "train.csv",
                                              output / "legacy.csv", output / "extra.csv")},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--work", type=Path, default=REPO.parent / "fly2twin_work")
    args = parser.parse_args()
    freeze(args.work.resolve(), args.output.resolve())
