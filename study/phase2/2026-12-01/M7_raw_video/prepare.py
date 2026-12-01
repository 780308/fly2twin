#!/usr/bin/env python3
"""Freeze source video and frame identities, then adapt the registered Windsor model."""

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pycolmap as pc

from recon.io.common import digest, dump
from scripts.truck.input_prepare import prepare


SOURCE_URL = "https://skysplat.net/DJI_20250731122012_0009_D_windsor_silo_new_small.mp4"
AUTHOR_PAGE = "https://skysplat.org/docs/skysplat-blender-walkthrough/"
SOURCE_BYTES = 1_260_154_527
FRAMES = 176


def read(path):
    return json.loads(path.read_text())


def freeze(root):
    source = root / "windsor.mp4"
    timestamps = read(root / "extract/timestamps.json")
    ffprobe = read(root / "source_ffprobe.json")
    stream, metadata = ffprobe["streams"][0], ffprobe["format"]
    frames = timestamps["frames"]
    supplied_sha = (root / "video.sha256").read_text().split()[0]
    if (source.stat().st_size != SOURCE_BYTES or int(metadata["size"]) != SOURCE_BYTES
            or digest(source) != supplied_sha or len(frames) != FRAMES
            or timestamps["extraction"]["ffmpeg_verified_pts"] != FRAMES):
        raise ValueError("Frozen source size, fingerprint or selected frame count differs")
    if (timestamps["source_frame_count"] != int(stream["nb_frames"])
            or Fraction(timestamps["time_base"]) != Fraction(stream["time_base"])):
        raise ValueError("Full decoded stream and ffprobe frame metadata disagree")
    with (root / "extract/candidates.csv").open(newline="") as file:
        candidates = list(csv.DictReader(file))
    pts = np.array([int(row["pts"]) for row in candidates], dtype=np.int64)
    sharp = np.array([float(row["laplacian_variance"]) for row in candidates])
    if (len(candidates) != timestamps["source_frame_count"] or not np.isfinite(sharp).all()
            or not (np.diff(pts) > 0).all() or [int(row["source_frame"]) for row in candidates] != list(range(len(pts)))):
        raise ValueError("Invalid complete decode ledger")
    if any(Fraction(row["time_base"]) != Fraction(stream["time_base"]) for row in candidates):
        raise ValueError("Candidate time base differs from source")
    edges = np.searchsorted(pts, np.linspace(pts[0], pts[-1] + 1, FRAMES + 1))
    expected = [int(start + np.argmax(sharp[start:end])) for start, end in zip(edges[:-1], edges[1:])]
    if expected != [int(f["source_frame_index"]) for f in frames] or expected != [int(r["source_frame"]) for r in candidates if int(r["selected"])]:
        raise ValueError("Selection does not reproduce all equal-PTS-bin sharpness maxima")
    selected = []
    base = Fraction(stream["time_base"])
    for index, frame in enumerate(frames):
        number = frame["source_frame_index"]
        path = Path(frame["path"])
        if (int(path.stem) != number or number != frame["frame_id"] or int(pts[number]) != frame["pts"]
                or frame["timestamp_ns"] != round(int(pts[number]) * base * 1_000_000_000)):
            raise ValueError(f"Source identity differed for {frame}")
        selected.append(dict(frame, sfm_image_sha256=digest(path), pts_bin=index,
                             frozen_split="holdout" if index % 8 == 7 else "train"))
    dump(root / "selected_source_frames.json", {"rows": selected, "partition": "every eighth selected PTS bin (7::8)"})
    dump(root / "source_manifest.json", {"scene": "Windsor silo", "source_url": SOURCE_URL, "author_page": AUTHOR_PAGE,
         "source_file": str(source), "bytes": SOURCE_BYTES, "sha256": supplied_sha,
         "source_kind": "Author's publicly offered drone video input for reconstruction",
         "catalogue_ground_truth": "no survey geometry used", "ffprobe_sha256": digest(root / "source_ffprobe.json"),
         "ffprobe": ffprobe, "full_decode_count": len(candidates), "first_pts": int(pts[0]), "last_pts": int(pts[-1]),
         "observed_pts_steps": np.unique(np.diff(pts)).tolist(), "time_base": str(base),
         "decoded_ledger_sha256": digest(root / "extract/candidates.csv"), "selected_rows": len(selected),
         "train_before_sfm": sum(f["frozen_split"] == "train" for f in selected),
         "holdout_before_sfm": sum(f["frozen_split"] == "holdout" for f in selected),
         "sharpness": "low-resolution luma Laplacian variance; one maximum per equally spaced PTS bin",
         "extract_metadata_sha256": digest(root / "extract/timestamps.json")})
    print(f"Verified full video identity, {len(candidates)} decoded timestamps and {len(selected)} frozen selections", flush=True)


def adapt(root):
    selected = read(root / "selected_source_frames.json")["rows"]
    camera = root / "camera"
    sfm = read(camera / "sfm.json")
    raw_model_dir = camera / "shared"
    model = pc.Reconstruction(raw_model_dir)
    raw_images = root / "extract/frames_sfm"
    original = {int(row["frame_id"]): row for row in selected}
    for number, row in original.items():
        if digest(Path(row["path"])) != row["sfm_image_sha256"]:
            raise ValueError(f"Selected RGB {number} changed after split freeze")
    reg = {int(Path(model.image(i).name).stem): model.image(i).image_id for i in model.reg_image_ids()}
    if not set(reg) <= set(original) or len(reg) != sfm["registered_frames"]:
        raise ValueError("Largest mapper model does not match source-frame accounting")
    retain = {kind: sorted(i for i in reg if original[i]["frozen_split"] == kind) for kind in ("train", "holdout")}
    if len(retain["train"]) < 8 or not retain["holdout"]:
        raise ValueError("No usable registered training / holdout partition")
    partition = camera / "registered_partition.json"
    dump(partition, {"train_frame_ids": retain["train"], "holdout_frame_ids": retain["holdout"],
                     "dropped_frame_ids": sorted(set(original) - set(reg)),
                     "source_selected_count": len(original), "original_holdout_count": sum(r["frozen_split"] == "holdout" for r in selected)})
    undistorted = camera / "undistorted"
    pc.undistort_images(undistorted, raw_model_dir, raw_images, num_threads=8)
    model_dir = undistorted / "sparse"
    adjusted = pc.Reconstruction(model_dir)
    adjusted_names = {int(Path(adjusted.image(i).name).stem) for i in adjusted.reg_image_ids()}
    if adjusted_names != set(reg):
        raise ValueError("Undistorted model changed registered frame identities")
    def calibrations(reconstruction):
        return [{"id": c.camera_id, "model": c.model_name, "size": [c.width, c.height], "params": c.params.tolist()}
                for c in reconstruction.cameras.values()]

    dump(camera / "calibrations.json", {"source": calibrations(model), "pinhole": calibrations(adjusted)})
    prepared = root / "prepared"
    prepare(SimpleNamespace(images=undistorted / "images", model=model_dir, output=prepared, version="Windsor silo",
                            selection=partition, timestamps=root / "extract/timestamps.json", depth_target=2.0))
    with (prepared / "frame_map.csv").open(newline="") as file:
        readback = {int(row["frame_id"]): row for row in csv.DictReader(file)}
    trace = []
    for row in selected:
        i = row["frame_id"]
        p = readback.get(i)
        if p and (int(p["source_pts"]) != row["pts"] or int(p["timestamp_ns"]) != row["timestamp_ns"]):
            raise ValueError("Prepared RGB changed source PTS mapping")
        trace.append({"frame_id": i, "source_frame_index": i, "source_pts": row["pts"], "time_base": row["time_base"],
                      "timestamp_ns": row["timestamp_ns"], "pts_bin": row["pts_bin"], "sharpness": row["sharpness"],
                      "sfm_rgb": row["path"], "sfm_rgb_sha256": row["sfm_image_sha256"], "split": row["frozen_split"],
                      "registered": p is not None, "prepared_rgb": p["path"] if p else None,
                      "prepared_rgb_sha256": p["image_sha256"] if p else None, "camera_index": p["camera_index"] if p else None,
                      "colmap_image_id": p["colmap_image_id"] if p else None})
    with (root / "frame_manifest.csv").open("w", newline="") as file:
        csv_writer = csv.DictWriter(file, fieldnames=list(trace[0]))
        csv_writer.writeheader()
        csv_writer.writerows(trace)
    print(f"Registered {len(reg)}/{len(original)}, train {len(retain['train'])}, fixed holdout {len(retain['holdout'])}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["freeze", "adapt"])
    p.add_argument("root", type=Path)
    a = p.parse_args()
    {"freeze": freeze, "adapt": adapt}[a.stage](a.root.resolve(strict=True))


if __name__ == "__main__":
    main()
