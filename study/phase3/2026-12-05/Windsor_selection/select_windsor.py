#!/usr/bin/env python3
"""Choose three train-only candidates per Windsor PTS bin and optimize the path."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from fractions import Fraction
from importlib import import_module
import itertools
import json
from pathlib import Path
import re
import subprocess
import time

import cv2 as cv
import numpy as np

from recon.io.common import digest, dump, load_json
from recon.video.extract_frames import is_hdr, probe

BINS, SOURCE_FRAMES, PTS_STEP = 176, 3400, 512
WIDTH, HEIGHT, FEATURE_COUNT = 640, 360, 650
TIME_BASE = Fraction(1, 12288)
FROZEN_HASHES = {"windsor.mp4": "577496bcc26d2558b230faa479db9119b1cddf7452d91cf6eeddcf375241a302",
                 "frame_manifest.csv": "5bd9cda492ed9a8d9890c6a1d5ea1773b636b1e1b08b0ca5346d19eb3c86246f",
                 "extract/decoded_scan.npz": "1624e0cd1afc0c8388d5b0e12e3fedbcf5b4406d75df413c1fe630f4548929f6"}
MIN_MATCHES, INLIER_PX, LOW_PARALLAX_DEG = 24, 1.0, .5
K = np.array([[1.2 * WIDTH, 0, (WIDTH - 1) / 2],
              [0, 1.2 * WIDTH, (HEIGHT - 1) / 2], [0, 0, 1]])


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def freeze_inputs(a, verify_development_bytes=True):
    source = load_json(a / "source_manifest.json")
    ledger_path, times_path = a / "extract/candidates.csv", a / "extract/timestamps.json"
    video = a / "windsor.mp4"
    hashed = {str(p.relative_to(a)): digest(p) for p in (video, ledger_path, times_path, a / "source_ffprobe.json")}
    if (hashed["windsor.mp4"] != source["sha256"] or video.stat().st_size != source["bytes"]
            or hashed["extract/candidates.csv"] != source["decoded_ledger_sha256"]
            or hashed["extract/timestamps.json"] != source["extract_metadata_sha256"]
            or hashed["source_ffprobe.json"] != source["ffprobe_sha256"]):
        raise ValueError("Frozen M7 source or decode receipt changed")
    ledger = [{"frame_id": int(row["source_frame"]), "pts": int(row["pts"]),
               "pts_bin": int(row["bin"]), "sharpness": float(row["laplacian_variance"]),
               "selected_A": bool(int(row["selected"])), "time_base": row["time_base"]}
              for row in read_csv(ledger_path)]
    pts = np.arange(SOURCE_FRAMES) * PTS_STEP
    bins = np.searchsorted(np.linspace(0, pts[-1] + 1, BINS + 1)[1:], pts, side="right")
    with np.load(a / "extract/decoded_scan.npz", allow_pickle=False) as scan:
        if (not np.array_equal(scan["pts"], pts) or int(scan["scan_width"]) != 384
                or str(scan["time_base"]) != str(TIME_BASE)
                or not np.array_equal(scan["scores"], [row["sharpness"] for row in ledger])):
            raise ValueError("Archived PyAV scan changed or disagrees with the CSV")
    if (len(ledger) != SOURCE_FRAMES or [r["frame_id"] for r in ledger] != list(range(SOURCE_FRAMES))
            or not np.array_equal(pts, [r["pts"] for r in ledger])
            or not np.array_equal(bins, [r["pts_bin"] for r in ledger])
            or any(not np.isfinite(r["sharpness"]) or Fraction(r["time_base"]) != TIME_BASE for r in ledger)):
        raise ValueError("Invalid fully decoded Windsor frame or bin ledger")
    selected = load_json(a / "selected_source_frames.json")["rows"]
    partition = load_json(a / "camera/registered_partition.json")
    source_pts_log = (a / "extract/selected-showinfo.log").read_text()
    manifest = read_csv(a / "frame_manifest.csv")
    if len(selected) != BINS or len(manifest) != BINS or partition["dropped_frame_ids"]:
        raise ValueError("Incomplete M7 fixed selection or registration")
    by_bin = defaultdict(list)
    for row in ledger:
        by_bin[row["pts_bin"]].append(row)
    held = []
    for number, (saved, lineage) in enumerate(zip(selected, manifest)):
        row = max(by_bin[number], key=lambda candidate: candidate["sharpness"])
        frame, pts = row["frame_id"], row["pts"]
        split = "holdout" if number % 8 == 7 else "train"
        jpeg = a / "extract/frames_sfm" / f"{frame:05d}.jpg"
        if (not row["selected_A"] or saved["frame_id"] != frame or saved["source_frame_index"] != frame
                or saved["pts"] != pts or saved["pts_bin"] != number or saved["sharpness"] != row["sharpness"]
                or saved["timestamp_ns"] != round(pts * TIME_BASE * 10**9) or saved["frozen_split"] != split
                or int(lineage["frame_id"]) != frame or int(lineage["source_pts"]) != pts
                or lineage["split"] != split or lineage["registered"] != "True"
                or lineage["sfm_rgb_sha256"] != saved["sfm_image_sha256"]
                or ((split == "train" or verify_development_bytes) and digest(jpeg) != saved["sfm_image_sha256"])):
            raise ValueError(f"M7 selection or original JPEG changed at PTS bin {number}")
        if split == "holdout":
            held.append(dict(row, sfm_image_sha256=saved["sfm_image_sha256"]))
    archived_pts = [int(v) for v in re.findall(r"\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:", source_pts_log)]
    if ([r["pts"] for r in selected] != archived_pts or sum(r["selected_A"] for r in ledger) != BINS
            or len(held) != 22 or partition["holdout_frame_ids"] != [r["frame_id"] for r in held]
            or partition["train_frame_ids"] != [r["frame_id"] for r in selected if r["frozen_split"] == "train"]):
        raise ValueError("M7 PTS trace and fixed train/development identities disagree")
    fixed = ["extract/decoded_scan.npz", "extract/selected-showinfo.log", "selected_source_frames.json",
             "frame_manifest.csv", "camera/registered_partition.json", "camera/sfm.json", "camera/adjacent_pts_geometry.csv"]
    hashed.update({name: digest(a / name) for name in fixed})
    hashed.update({str(p.relative_to(a)): digest(p) for p in sorted((a / "camera/shared").glob("*.bin"))})
    if any(hashed[name] != sha256 for name, sha256 in FROZEN_HASHES.items()):
        raise ValueError("Input differs from the pre-registered Phase III hashes")
    return by_bin, selected, held, hashed


def probe_packets(a, root):
    """Check exact packet PTS and dimensions through the FFmpeg used by M7."""
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_packets", "-show_streams",
               "-show_entries", "packet=pts:stream=width,height,avg_frame_rate,time_base,nb_frames,has_b_frames",
               "-of", "json", str(a / "windsor.mp4")]
    result = subprocess.run(command, capture_output=True, text=True)
    (root / "ffprobe_packets.json").write_text(result.stdout)
    (root / "ffprobe_packets.stderr").write_text(result.stderr)
    result.check_returncode()
    output = json.loads(result.stdout)
    stream, = output["streams"]
    if (stream["width"] != 3840 or stream["height"] != 2160 or stream["avg_frame_rate"] != "24/1"
            or stream["time_base"] != str(TIME_BASE) or int(stream["nb_frames"]) != SOURCE_FRAMES
            or stream["has_b_frames"] != 0 or [int(row["pts"]) for row in output["packets"]]
            != list(range(0, SOURCE_FRAMES * PTS_STEP, PTS_STEP))):
        raise ValueError("Packet metadata differs from the M7 full decoded PTS ledger")
    return {"command": command, "exit_code": result.returncode, "stream": stream,
            "packet_count": len(output["packets"]), "receipt_sha256": digest(root / "ffprobe_packets.json")}


def reduce_candidates(train_bins):
    candidates = []
    for number, frames in train_bins.items():
        ranked = sorted(frames, key=lambda row: (-row["sharpness"], row["frame_id"]))
        if len(ranked) < 3 or ranked[0]["sharpness"] <= 0:
            raise ValueError(f"PTS bin {number} lacks three clear candidates")
        candidates.extend(dict(row, sharpness_rank=rank + 1, sharpness_floor=ranked[2]["sharpness"],
                               sharpness_ratio=row["sharpness"] / ranked[0]["sharpness"])
                          for rank, row in enumerate(ranked[:3]))
    return sorted(candidates, key=lambda row: row["frame_id"])


def extract_candidates(a, root, candidates):
    m7_extract = import_module("study.phase2.2026-12-01.M7_raw_video.extract")
    folder = root / "candidate_rgb"
    folder.mkdir()
    (folder / "decoded_scan.npz").symlink_to(a / "extract/decoded_scan.npz")
    video = a / "windsor.mp4"
    source = probe(video)
    ids = [row["frame_id"] for row in candidates]
    extraction = m7_extract.extract(video, folder, ids, ids, source, is_hdr(source, "auto"), 1280, 2)
    reference = {int(r["frame_id"]): r["sfm_rgb_sha256"] for r in read_csv(a / "frame_manifest.csv") if r["split"] == "train"}
    for row in candidates:
        fid = row["frame_id"]
        file = folder / "frames_sfm" / f"{fid:05d}.jpg"
        row["source_jpeg_sha256"] = digest(file)
        if row["selected_A"] and row["source_jpeg_sha256"] != reference[fid]:
            raise ValueError(f"Phase III extraction does not match M7 JPEG bytes for training frame {fid}")
    dump(root / "candidate_extraction.json", dict(extraction, image_size=[1280, 720], jpeg_quality=2,
         duplicate_training_images_checked=len(reference), hdr_tonemapped=is_hdr(source, "auto"),
         selected_pts_log_sha256=digest(folder / "selected-showinfo.log")))
    return folder / "frames_sfm"


def extract_features(file):
    gray = cv.imread(str(file), cv.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != (720, 1280):
        raise ValueError(f"Unexpected 1280×720 input {file}")
    gray = cv.resize(gray, (WIDTH, HEIGHT), interpolation=cv.INTER_AREA)
    points, descriptors = cv.SIFT_create(nfeatures=FEATURE_COUNT).detectAndCompute(gray, None)
    if descriptors is None:
        return np.empty((0, 2)), np.empty((0, 128), np.float32)
    return np.array([point.pt for point in points], dtype=np.float64), descriptors


def match_ids(left, right):
    if min(len(left), len(right)) < 2:
        return np.empty((0, 2), np.int32)
    matcher = cv.BFMatcher(cv.NORM_L2)
    forward = {a.queryIdx: a.trainIdx for a, b in matcher.knnMatch(left, right, k=2) if a.distance < .77 * b.distance}
    backward = {a.queryIdx: a.trainIdx for a, b in matcher.knnMatch(right, left, k=2) if a.distance < .77 * b.distance}
    return np.array([(i, j) for i, j in forward.items() if backward.get(j) == i], dtype=np.int32).reshape(-1, 2)


def grid_coverage(points):
    if not len(points):
        return 0.0
    bins = np.floor(points / (WIDTH / 6, HEIGHT / 4)).astype(int)
    return len(np.unique(bins[:, 0] + 6 * bins[:, 1])) / 24


def rot_deg(rotation):
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))


def rotation_residual(left, right, rotation):
    inv = np.linalg.inv(K)
    x = np.column_stack((left, np.ones(len(left)))) @ inv.T
    y = np.column_stack((right, np.ones(len(right)))) @ inv.T @ rotation
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.sum(x * y, axis=1), -1, 1)))


def measure_pair(task):
    a, b, features = task
    left, desc1 = features[a]
    right, desc2 = features[b]
    matches = match_ids(desc1, desc2)
    row = dict(from_frame=a, to_frame=b, mutual_matches=len(matches), essential_inliers=0,
               essential_inlier_fraction=0.0, homography_inliers=0, cheirality_inliers=0, positive_depth_fraction=0.0,
               second_motion_inliers=0, left_grid_coverage=0.0, right_grid_coverage=0.0,
               rotation_deg=None, parallax_p10_deg=None, parallax_p50_deg=None, parallax_p90_deg=None,
               parallax_below_half_deg=None, relative_R=None, relative_t_unit=None, flags="")
    if len(matches) < MIN_MATCHES:
        return dict(row, flags="insufficient_features"), matches[:0]
    x, y = left[matches[:, 0]], right[matches[:, 1]]
    cv.setRNGSeed(5)
    essential, emask = cv.findEssentialMat(x, y, K, cv.RANSAC, .999, INLIER_PX, maxIters=1000)
    _, hmask = cv.findHomography(x, y, cv.USAC_MAGSAC, 1.5, maxIters=1000, confidence=.995)
    if hmask is not None:
        row["homography_inliers"] = int(np.count_nonzero(hmask))
    if essential is None or essential.shape != (3, 3) or np.count_nonzero(emask) < MIN_MATCHES:
        return dict(row, flags="insufficient_features;essential_geometry_failed"), matches[:0]
    essential_inliers = emask.ravel().astype(bool)
    essential_count = int(essential_inliers.sum())
    row.update(essential_inliers=essential_count, essential_inlier_fraction=essential_count / len(matches),
               left_grid_coverage=grid_coverage(x[essential_inliers]), right_grid_coverage=grid_coverage(y[essential_inliers]))
    kept, rotation, translation, valid, _ = cv.recoverPose(essential, x, y, K, distanceThresh=5000, mask=emask.copy())
    valid = valid.ravel().astype(bool)
    row.update(cheirality_inliers=int(kept), positive_depth_fraction=float(kept / essential_count))
    flags = []
    if kept >= MIN_MATCHES:
        angles = rotation_residual(x[valid], y[valid], rotation)
        lo, med, hi = np.percentile(angles, (10, 50, 90))
        row.update(rotation_deg=rot_deg(rotation), relative_R=rotation.ravel().tolist(),
                   relative_t_unit=translation.ravel().tolist(), parallax_p10_deg=float(lo),
                   parallax_p50_deg=float(med), parallax_p90_deg=float(hi),
                   parallax_below_half_deg=float(np.mean(angles < LOW_PARALLAX_DEG)))
    else:
        flags.append("ambiguous_relative_pose")
    if row["parallax_p50_deg"] is not None and row["parallax_p50_deg"] < LOW_PARALLAX_DEG:
        flags.append("low_parallax")
    # Fit a rotation from bearing correspondences when a homography nearly explains the E inliers.
    if hmask is not None and row["homography_inliers"] >= .9 * essential_count:
        hsel = hmask.ravel().astype(bool)
        xh = np.column_stack((x[hsel], np.ones(hsel.sum()))) @ np.linalg.inv(K).T
        yh = np.column_stack((y[hsel], np.ones(hsel.sum()))) @ np.linalg.inv(K).T
        xh /= np.linalg.norm(xh, axis=1, keepdims=True)
        yh /= np.linalg.norm(yh, axis=1, keepdims=True)
        u, _, vt = np.linalg.svd(yh.T @ xh)
        best_rotation = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
        if np.median(rotation_residual(x[hsel], y[hsel], best_rotation)) < .18:
            flags.append("rotation_only_plausible")
    # A comparable coherent second epipolar model with limited spatial spread is a motion warning.
    # Occlusion, rolling shutter and planarity can also produce it. No semantic labels are used.
    outliers = ~essential_inliers
    if outliers.sum() >= MIN_MATCHES and essential_count < .65 * len(matches):
        _, second = cv.findFundamentalMat(x[outliers], y[outliers], cv.USAC_MAGSAC, INLIER_PX, .995, 600)
        if second is not None:
            second = second.ravel().astype(bool)
            row["second_motion_inliers"] = int(second.sum())
            compact = min(grid_coverage(x[outliers][second]), grid_coverage(y[outliers][second])) <= .5
            if compact and second.sum() >= max(MIN_MATCHES, .65 * essential_count):
                flags.append("competing_motion_suspected")
    row["flags"] = ";".join(flags)
    return row, matches[essential_inliers]


def pair_terms(row, a, b, distance):
    angle = row["parallax_p50_deg"] or 0.0
    separation = (b["pts"] - a["pts"]) / (SOURCE_FRAMES * PTS_STEP / BINS)
    coverage = min(row["left_grid_coverage"], row["right_grid_coverage"])
    flags = row["flags"]
    return dict(parallax=1.60 * min(angle / 3, 1), pair_support=.90 * min(row["essential_inliers"] / 200, 1),
                spatial_support=.65 * coverage,
                very_short_pt_gap=-1.20 * max(0, (.5 - separation) / .5),
                pt_gap_uniformity=-.22 * abs(separation - distance),
                unreliable_pair=-1.3 * ("geometry_failed" in flags or "insufficient_features" in flags)
                                -.65 * ("ambiguous_relative_pose" in flags)
                                -.60 * ("rotation_only_plausible" in flags)
                                -.65 * ("competing_motion_suspected" in flags))


def triplet_terms(a, b, c, matches):
    first, second, skip = matches[a, b], matches[b, c], matches[a, c]
    if not (len(first) and len(second) and len(skip)):
        return 0, 0, dict(continued_tracks=0., three_view_track_closure=0.)
    second_map = dict(second.tolist())
    skip_map = dict(skip.tolist())
    continued = [(i, second_map[j]) for i, j in first.tolist() if j in second_map]
    closed = sum(skip_map.get(i) == k for i, k in continued)
    return len(continued), closed, dict(continued_tracks=.40 * min(len(continued) / 110, 1),
                                       three_view_track_closure=.80 * min(closed / 80, 1))


def is_reliable(row):
    return row["parallax_p50_deg"] is not None and row["positive_depth_fraction"] >= .25


def optimize(groups, candidates, pairs, matches):
    by_frame = {r["frame_id"]: r for r in candidates}
    def base(fid):
        row = by_frame[fid]
        return .25 * row["sharpness_ratio"], row["pts_bin"], row

    states = {(None, fid): (0, -base(fid)[0], (fid,)) for fid in groups[0]}
    scores = [dict(entering_frame=fid, from_frame=None, older_frame=None, sharpness_score=base(fid)[0],
                   **dict.fromkeys(("parallax", "pair_support", "spatial_support", "very_short_pt_gap",
                                    "pt_gap_uniformity", "unreliable_pair", "continued_tracks", "three_view_track_closure"), 0.),
                   continuing_match_count=0, three_view_closed_match_count=0, local_score=base(fid)[0],
                   cumulative_score=base(fid)[0], risk_transition=False, cumulative_risk_count=0,
                   fallback_to_sharpest=False, retained_state=True) for fid in groups[0]]
    for previous_group, group in zip(groups[:-1], groups[1:]):
        fallback = all(not is_reliable(pairs[a, b]) for a, b in itertools.product(previous_group, group))
        eligible = [min(group, key=lambda fid: by_frame[fid]["sharpness_rank"])] if fallback else group
        updated, row_of = {}, {}
        for (older, prev), (risk_count, neg_score, path) in states.items():
            for fid in eligible:
                sharpness, number, row = base(fid)
                _, prev_number, prev_row = base(prev)
                pair = pairs[prev, fid]
                risky = (not is_reliable(pair) or pair["parallax_p50_deg"] < LOW_PARALLAX_DEG
                         or "rotation_only_plausible" in pair["flags"] or "competing_motion_suspected" in pair["flags"])
                terms = pair_terms(pair, prev_row, row, number - prev_number)
                continued, closed, triplet = (triplet_terms(older, prev, fid, matches) if older is not None
                                               else (0, 0, dict(continued_tracks=0., three_view_track_closure=0.)))
                local_score = sharpness + sum(terms.values()) + sum(triplet.values())
                candidate = (risk_count + int(risky), neg_score - local_score, (*path, fid))
                state = (prev, fid)
                scores.append(dict(entering_frame=fid, from_frame=prev, older_frame=older, sharpness_score=sharpness,
                                   **terms, **triplet, continuing_match_count=continued, three_view_closed_match_count=closed,
                                   local_score=local_score, cumulative_score=-candidate[1], risk_transition=risky,
                                   cumulative_risk_count=candidate[0], fallback_to_sharpest=fallback, retained_state=False))
                if state not in updated or candidate < updated[state]:
                    updated[state], row_of[state] = candidate, scores[-1]
        for row in row_of.values():
            row["retained_state"] = True
        states = updated
    risk_count, neg_score, chosen = min(states.values())
    path_edges = {(chosen[i - 2] if i >= 2 else None, chosen[i - 1] if i >= 1 else None, fid)
                  for i, fid in enumerate(chosen)}
    for row in scores:
        row["selected_transition"] = (row["older_frame"], row["from_frame"], row["entering_frame"]) in path_edges
    return risk_count, -neg_score, chosen, scores


def select(a, root):
    started = time.monotonic()
    cv.setNumThreads(1)
    all_bins, selected_A, holdout, hashes = freeze_inputs(a, verify_development_bytes=False)
    train_bins = {n: rows for n, rows in all_bins.items() if n % 8 != 7}
    candidates = reduce_candidates(train_bins)
    if len(candidates) != 154 * 3 or any(r["pts_bin"] % 8 == 7 for r in candidates):
        raise ValueError("Candidate pool includes a development bin or the wrong number of training frames")
    img_dir = extract_candidates(a, root, candidates)
    group_map = defaultdict(list)
    for row in candidates:
        group_map[row["pts_bin"]].append(row["frame_id"])
    groups = list(group_map.values())
    with ThreadPoolExecutor(max_workers=8) as pool:
        features = dict(zip((row["frame_id"] for row in candidates),
                            pool.map(extract_features, (img_dir / f"{r['frame_id']:05d}.jpg" for r in candidates))))
        tasks = [(left, right, features) for i in range(len(groups)) for j in range(i + 1, min(i + 3, len(groups)))
                 for left, right in itertools.product(groups[i], groups[j])]
        pairs, matches = {}, {}
        for task, (row, verified) in zip(tasks, pool.map(measure_pair, tasks)):
            edge = task[:2]
            pairs[edge], matches[edge] = row, verified
    risk_count, total_score, selected_B, scores = optimize(groups, candidates, pairs, matches)
    chosen = set(selected_B)
    lookup = {row["frame_id"]: row for row in candidates}
    for (a_id, b_id), row in pairs.items():
        row.update(from_pts=lookup[a_id]["pts"], to_pts=lookup[b_id]["pts"],
                   bin_distance=lookup[b_id]["pts_bin"] - lookup[a_id]["pts_bin"])
    write_csv(root / "candidate_pairs.csv", list(pairs.values()))
    np.savez_compressed(root / "verified_match_tracks.npz", **{f"{a_id}_{b_id}": match for (a_id, b_id), match in matches.items()})
    incident = defaultdict(list)
    for edge, row in pairs.items():
        for fid in edge:
            incident[fid].append(row)
    for row in candidates:
        fid = row["frame_id"]
        labels = sorted({flag for pair in incident[fid] for flag in pair["flags"].split(";") if flag})
        row.update(feature_count=len(features[fid][0]), selected_B=fid in chosen, candidate_pair_count=len(incident[fid]),
                   affected_pairs=sum(bool(pair["flags"]) for pair in incident[fid]), failure_labels=";".join(labels))
    write_csv(root / "candidate_manifest.csv", candidates)
    write_csv(root / "selection_scores.csv", scores)
    write_csv(root / "frozen_development_pts.csv", holdout)
    print(f"Frozen selection B: {len(chosen)} train frames from {len(candidates)} candidates, {len(tasks)} pair fits", flush=True)
    if len(chosen) != 154 or set(chosen) & {r["frame_id"] for r in holdout}:
        raise ValueError("Selection path and frozen development identities overlap")
    times = load_json(a / "extract/timestamps.json")
    library_dirs = (cv.__version__, np.__version__, subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0])
    selection = {"training_frames_B": list(selected_B), "development_frames": holdout,
                 "training_frames_A": [r["frame_id"] for r in selected_A if r["frozen_split"] == "train"],
                 "development_rgb_opened_during_selection": False, "development_bins_excluded": True,
                 "candidate_frames": len(candidates), "pair_estimates": len(pairs), "total_dp_score": total_score,
                 "training_path_risk_count": risk_count,
                 "sharpness_fallback_count": sum(row["selected_transition"] and row["fallback_to_sharpest"] for row in scores),
                 "selection_config": {"sift_size": [WIDTH, HEIGHT], "sift_features": FEATURE_COUNT,
                    "intrinsics_source": "fixed generic f=1.2 × width and centered principal point; no M7 camera fit",
                    "intrinsic_matrix": K.tolist(), "pair_radius_training_bins": 2},
                 "phase2_input_sha256": hashes, "algorithm_outputs_sha256": {name: digest(root / name) for name in
                     ("candidate_manifest.csv", "candidate_pairs.csv", "selection_scores.csv", "verified_match_tracks.npz")},
                 "software_versions": dict(opencv=library_dirs[0], numpy=library_dirs[1], ffmpeg=library_dirs[2])}
    dump(root / "training_selection.json", selection)
    assemble_b(a, root, img_dir, times, candidates, selection)
    dump(root / "selection_resource.json", {"seconds": time.monotonic() - started, "candidate_threads": 8})


def assemble_b(a, root, img_dir, times, candidates, selection):
    """Add frozen development bytes only once the training selection is on disk."""
    b_root = root / "B"
    extraction = b_root / "extract"
    images = extraction / "frames_sfm"
    images.mkdir(parents=True)
    (extraction / "frames").symlink_to("frames_sfm", target_is_directory=True)
    chosen = set(selection["training_frames_B"])
    rows = [dict(r, split="train", sfm_image_sha256=r["source_jpeg_sha256"]) for r in candidates if r["frame_id"] in chosen]
    rows += [dict(r, split="holdout") for r in selection["development_frames"]]
    times["frames"] = []
    selected_rows = []
    for row in sorted(rows, key=lambda r: r["frame_id"]):
        fid = row["frame_id"]
        name = f"{fid:05d}.jpg"
        original = img_dir / name if row["split"] == "train" else a / "extract/frames_sfm" / name
        if digest(original) != row["sfm_image_sha256"]:
            raise ValueError(f"SfM source bytes changed for frame {fid}")
        (images / name).symlink_to(original)
        frame = dict(frame_id=fid, source_frame_index=fid, timestamp_ns=round(row["pts"] * TIME_BASE * 10**9),
                     pts=row["pts"], time_base=str(TIME_BASE), sharpness=row["sharpness"], path=str(images / name))
        times["frames"].append(frame)
        selected_rows.append(dict(frame, sfm_image_sha256=row["sfm_image_sha256"],
                                  pts_bin=row["pts_bin"], frozen_split=row["split"]))
    times.update(preprocessing="Phase III train-only SIFT geometry DP, M7 frozen development PTS; M7 1280px Lanczos q2 JPEG",
                 first_middle_last_bins=None, seconds=None, extraction=load_json(root / "candidate_extraction.json"))
    dump(extraction / "timestamps.json", times)
    dump(b_root / "selected_source_frames.json", {"partition": "22 M7 PTS; whole development bins excluded before training pick",
                                                  "rows": selected_rows})
    dump(b_root / "source_manifest.json", dict(load_json(a / "source_manifest.json"),
                                              phase3_selection_sha256=digest(root / "training_selection.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify", "select"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    a, root = args.baseline.resolve(strict=True), args.output.resolve(strict=True)
    if args.stage == "verify":
        _, selected, held, hashes = freeze_inputs(a)
        packet_receipt = probe_packets(a, root)
        dump(root / "frozen_input_receipt.json", {"source": str(a), "files_sha256": hashes,
             "packet_pts": packet_receipt, "A_train": [r for r in selected if r["frozen_split"] == "train"],
             "A_dev": held})
        write_csv(root / "frozen_development_pts.csv", held)
        print(f"Verified {SOURCE_FRAMES} PTS, all {len(selected)} A JPEG hashes, {len(held)} frozen development PTS", flush=True)
    else:
        select(a, root)


if __name__ == "__main__":
    main()
