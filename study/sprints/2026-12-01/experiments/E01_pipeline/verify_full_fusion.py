"""Verify a fresh, full-D CPU fusion against the frozen D/E inputs and export."""
import argparse
import json
from pathlib import Path

import numpy as np

from recon.geometry.transforms import resize_K
from recon.io.common import digest, load_json
from recon.io.ply import point_vertices, read_ply


def check_files(frozen, replay):
    files = [path.relative_to(frozen) for path in sorted(frozen.rglob("*")) if path.is_file()]
    outputs = {path.relative_to(replay) for path in replay.rglob("*") if path.is_file()}
    if set(files) != outputs:
        raise ValueError("Frozen and replay artifact sets differ")
    hashes = {}
    for name in files:
        old, new = digest(frozen / name), digest(replay / name)
        hashes[name.as_posix()] = {"historical_sha256": old, "replay_sha256": new}
        if name == Path("report.json"):
            old_report, new_report = (load_json(folder / name) for folder in (frozen, replay))
            for report in (old_report, new_report):
                report.pop("seconds")
            if old_report != new_report:
                raise ValueError("A fusion report field other than elapsed time changed")
        elif old != new:
            raise ValueError(f"Replay differs from frozen file: {name}")
    return hashes


def check_cameras_and_cache(prep, replay, export):
    selection = load_json(prep / "selection.json")
    train, dev = selection["train_indices"], selection["test_indices"]
    with np.load(prep / "cameras.npz") as source, np.load(export / "cameras.npz") as saved:
        for field in ("frame_ids", "K", "c2w", "resolution", "timestamp_ns"):
            np.testing.assert_array_equal(source[field], saved[field])
        ids = source["frame_ids"]
        np.testing.assert_array_equal(ids[train], selection["train_frame_ids"])
        np.testing.assert_array_equal(ids[dev], selection["holdout_frame_ids"])
        np.testing.assert_array_equal(np.sort(np.r_[train, dev]), np.arange(251))
        with np.load(replay / "cache/frames.npz") as cache:
            np.testing.assert_array_equal(cache["frame_ids"], ids)
            expected_k = resize_K(source["K"], 518, 294, *source["resolution"])
            np.testing.assert_array_equal(cache["K"], expected_k)
    depth = np.load(replay / "cache/depth_m.npy", mmap_mode="r")
    good = np.load(replay / "cache/good.npy", mmap_mode="r")
    if depth.shape != (251, 294, 518) or good.shape != depth.shape or good.dtype != np.bool_:
        raise ValueError("Unexpected optical-z or validity cache layout")
    supported_count = np.count_nonzero(good, axis=(1, 2))
    np.testing.assert_array_equal(np.flatnonzero(supported_count), train)
    if np.count_nonzero(depth[dev]) or any(not np.isfinite(frame).all() for frame in depth):
        raise ValueError("Nonfinite depth or populated development depth slot")
    if any(np.any(depth[i][good[i]] <= 0) for i in train):
        raise ValueError("A valid training pixel has nonpositive optical depth")
    return {"frames": len(ids), "training_slots": len(train), "empty_development_slots": len(dev),
            "positive_mask_pixels": int(supported_count.sum()), "resolution_wh": [518, 294],
            "units": "arbitrary D working units; positive optical-z"}


def check_cloud(replay, export):
    with np.load(replay / "initial.npz") as initial:
        points, colors = initial["points"], initial["colors"]
    fused = read_ply(replay / "fused.ply")
    exported = read_ply(export / "cloud.ply")
    expected = point_vertices(points, colors)
    np.testing.assert_array_equal(expected, exported)
    for key in "xyz":
        np.testing.assert_array_equal(fused[key], expected[key])
    difference = np.column_stack([fused[c].astype(int) - exported[c] for c in ("red", "green", "blue")])
    rounded_input = colors * 255
    changed = difference != 0
    if np.abs(difference).max() > 1 or not np.all(rounded_input[changed] % 1 == 0.5):
        raise ValueError("Color differences exceed quantization at half-integers")
    return {"identical_xyz_rows": len(fused), "rgb_channels": difference.size,
            "different_rgb_channels": int(changed.sum()),
            "max_abs_difference_uint8": int(np.abs(difference).max()),
            "export_matches_quantized_float32_initial": True}


def verify(work, acceptance):
    frozen = work / "truck/D/fuse/vggt-1b"
    replay = acceptance / "full_fusion"
    history = work / "truck/runs/D-vggt-15000"
    prep = work / "data/prepared/D"
    hashes = check_files(frozen, replay)
    source = load_json(history / "train/identity.json")
    if source["initial_sha256"] != hashes["initial.npz"]["replay_sha256"]:
        raise ValueError("Replay does not match the training initializer")
    # The training ledger also fixes which views contributed optimizer updates.
    with np.load(history / "train/train_visits.npz") as visits:
        np.testing.assert_array_equal(visits["frame_ids"], source["train_ids"])
        if len(visits["visits"]) != 220 or np.any(visits["visits"] <= 0) or visits["visits"].sum() != 15000:
            raise ValueError("Training visits disagree with the frozen schedule")
    result = {"reconstruction_git": (acceptance / "source_commit.txt").read_text().strip(),
              "historical_source": str(frozen), "replay": str(replay),
              "cameras_and_cache": check_cameras_and_cache(prep, replay, history / "export"),
              "cloud": check_cloud(replay, history / "export"), "files": hashes,
              "report_equal_excluding": ["seconds"], "training_updates_in_historical_D": 15000,
              "total_fusion_output_bytes": sum((replay / key).stat().st_size for key in hashes)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("acceptance", type=Path)
    args = parser.parse_args()
    verify(args.work.resolve(), args.acceptance.resolve())
