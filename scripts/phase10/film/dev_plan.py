"""Freeze unchanged TUM optical cameras and named diagnostic windows for native capture."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.phase9.visual.input_data import digest


def run(run_dir, survey, extra, diagnostics, output, all_known):
    protocol = json.loads(diagnostics.read_text())
    audit = run_dir / "audit"
    groups = {
        "train": (survey/"survey.npz", audit/"train.csv"),
        "extra": (extra/"survey.npz", audit/"extra.csv"),
    }
    groups["legacy"] = survey/"survey.npz", audit/"legacy.csv"
    result = []
    for split, (poses, ledger) in groups.items():
        with ledger.open(newline="") as stream:
            rows = {int(row["frame_id"]): row for row in csv.DictReader(stream)}
        with np.load(poses, allow_pickle=False) as dataset:
            K, world = dataset["K"], dataset["rgb_c2w"]
        named = protocol["known_views"].get(split, {})
        timestamp_order = sorted(rows, key=lambda frame: float(rows[frame]["rgb_s"]))
        if split == "train":
            strata = []
        elif all_known:
            strata = timestamp_order
        else:
            strata = [timestamp_order[(2*j+1)*len(timestamp_order)//16] for j in range(8)]
        ids = sorted(set(strata) | set(map(int, named)))
        for number in ids:
            key = f"{number:03}"
            note = named.get(key, {})
            result.append({"label": f"{split}_{key}", "split": split, "frame": number,
                           "rgb": rows[number]["rgb"], "timestamp_s": float(rows[number]["rgb_s"]),
                           "pose_camera_to_world_optical": world[number].tolist(), "intrinsic": K.tolist(),
                           "stratified_known_dev": number in strata,
                           "purpose": note.get("purpose"), "diagnostic_roi": note.get("crops", []),
                           "pose_file": str(poses), "pose_file_sha256": digest(poses)})
    receipt = {"resolution": [640, 480], "roi_scale": 2,
               "scope": "Known development bearings and diagnostic training views. Frozen blind set excluded.",
               "common_center_native_xyxy": [2*v for v in protocol["common_center_crop_xyxy"]],
               "selection": "All named diagnostic frames plus eight equal-rank timestamp strata midpoints per previously observed evaluation list. Training views are scored separately.",
               "frames": result, "diagnostic_rois_sha256": digest(diagnostics)}
    output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run_dir", "survey", "extra", "diagnostics", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--all-known", action="store_true")
    run(**vars(p.parse_args()))
