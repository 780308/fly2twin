"""Verify D40 cloud-only training handoff and final fusion replay without CUDA."""

import argparse
from pathlib import Path
import sys

import numpy as np

from recon.geometry.transforms import resize_K

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "E01_pipeline"))
from run import WORK, read, sha, write


CAMERA_AND_CLOUD_FILES = (
    "cache/depth_m.npy", "cache/good.npy", "cache/frames.npz", "scales.npz",
    "fused.ply", "unfiltered.ply", "initial.npz", "depth-fusion.png",
)
ONE_CHANGE = {
    "voxel-003": "base_voxel_work",
    "support-3": "min_support",
    "agreement-0015": "support_log_ratio",
    "confidence-q25": "confidence_quantile",
    "revisit": "revisit",
}


def verify(prepared, used, replay):
    identities = {name: sha(prepared / name) for name in ("manifest.json", "selection.json", "cameras.npz")}
    manifest = read(prepared / "manifest.json")
    split = read(prepared / "selection.json")
    with np.load(prepared / "cameras.npz", allow_pickle=False) as subset:
        ids, K = subset["frame_ids"], subset["K"]
        with np.load(WORK / "data/prepared/D/cameras.npz", allow_pickle=False) as complete:
            i = np.searchsorted(complete["frame_ids"], ids)
            for key in ("frame_ids", "K", "c2w"):
                np.testing.assert_array_equal(subset[key], complete[key][i])
    train, dev = np.array(split["train_indices"]), np.array(split["test_indices"])
    names = sorted(f.parent.name for f in used.glob("*/report.json"))
    if names != sorted(f.parent.name for f in replay.glob("*/report.json")) or len(names) != 9:
        raise ValueError("The nine planned arms must all exist in both runs")
    base = read(replay / "baseline/report.json")
    settings = base["fusion_parameters"]
    files_info = {}
    for name in names:
        case = replay / name
        report = read(case / "report.json")
        assert report["input_identity"] == identities
        assert report["training_depth_slots"] == len(train) == 40
        assert report["evaluation_slot_count"] == len(dev) == 5
        assert report["evaluation_frame_ids"] == ids[dev].tolist()
        with np.load(case / "cache/frames.npz", allow_pickle=False) as cameras:
            np.testing.assert_array_equal(cameras["frame_ids"], ids)
            np.testing.assert_array_equal(cameras["K"], resize_K(K, *report["resolution"], *manifest["resolution"]))
        depth = np.load(case / "cache/depth_m.npy", mmap_mode="r", allow_pickle=False)
        valid = np.load(case / "cache/good.npy", mmap_mode="r", allow_pickle=False)
        assert not depth[dev].any() and not valid[dev].any()
        assert valid[train].any(axis=(1, 2)).all()
        hashes = {file: sha(case / file) for file in CAMERA_AND_CLOUD_FILES}
        assert hashes["initial.npz"] == report["initial_sha256"]
        for file, actual in hashes.items():
            assert actual == sha(used / name / file), (name, file)
        if name in ONE_CHANGE:
            assert report["window_prediction_sha256"] == base["window_prediction_sha256"]
            assert {key for key, v in report["fusion_parameters"].items() if settings[key] != v} == {ONE_CHANGE[name]}
        files_info[name] = dict(hashes=hashes, effective_fusion_parameters=report["fusion_parameters"],
                                points=report["points"], empty_dev_slots=len(dev))
    base_hash = files_info["baseline"]["hashes"]
    for name in ("support-3", "agreement-0015", "voxel-003"):
        for file in ("cache/depth_m.npy", "cache/good.npy", "cache/frames.npz"):
            assert files_info[name]["hashes"][file] == base_hash[file]
    assert files_info["confidence-q25"]["hashes"]["cache/good.npy"] != base_hash["cache/good.npy"]
    assert files_info["revisit"]["hashes"]["cache/depth_m.npy"] != base_hash["cache/depth_m.npy"]
    return dict(prepared=str(prepared), prepared_sha256=identities, used_training_cloud_source=str(used),
                final_replay=str(replay), bytewise_artifacts_checked_per_arm=len(CAMERA_AND_CLOUD_FILES), arms=files_info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("prepared", "used", "replay", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("Choose a new JSON destination")
    write(a.output, verify(a.prepared, a.used, a.replay))
