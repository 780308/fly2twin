#!/usr/bin/env python3
"""Adapt the frozen TUM survey to the training-only VGGT input contract."""
import argparse
import csv
from decimal import Decimal
from importlib import import_module
from pathlib import Path
import sys

import numpy as np

from recon.depth.backends import plan_windows
from recon.io.common import digest, dump, load_json


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
WORK = REPO.parent / "fly2twin_work"


def prepare(survey, out):
    identity = load_json(survey / "survey.json")
    dataset = Path(identity["dataset_root"])
    with (survey / "frames.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    with np.load(survey / "survey.npz", allow_pickle=False) as d:
        c2w, K, train, holdout = (d[k] for k in ("rgb_c2w", "K", "train", "holdout"))
    ids = np.array([int(r["frame_id"]) for r in rows], dtype=np.int64)
    if not np.array_equal(ids, np.arange(len(rows))) or len(train) != 362 or len(holdout) != 91:
        raise ValueError("Require the original 362/91 survey split")
    if not np.array_equal(train, np.flatnonzero([r["training"] == "True" for r in rows])) or np.intersect1d(train, holdout).size:
        raise ValueError("TUM survey split differs from its frame CSV")
    frames = [{"frame_id": i, "path": str((dataset / row["rgb"]).resolve(strict=True)),
               "timestamp_ns": int(Decimal(row["rgb_s"]) * 1_000_000_000)} for i, row in enumerate(rows)]
    prepared = out / "prepared"
    prepared.mkdir(parents=True)
    dump(prepared / "manifest.json", {"resolution": [640, 480], "frames": frames, "camera_units": "m",
                                       "scene": "TUM RGB-D fr1_room", "pose_source": "frozen interpolated mocap poses"})
    dump(prepared / "selection.json", {"train_indices": train.tolist(), "test_indices": holdout.tolist(),
                                       "train_frame_ids": train.tolist(), "test_frame_ids": holdout.tolist()})
    np.savez(prepared / "cameras.npz", frame_ids=ids, c2w=c2w, K=np.broadcast_to(K, (len(ids), 3, 3)),
             timestamp_ns=np.array([f["timestamp_ns"] for f in frames]))
    windows = plan_windows(train.tolist(), first=16, new=12, overlap=4)
    extents = []
    for w in windows:
        centers = c2w[w["idx"], :3, 3]
        extents.append(float(np.linalg.norm(centers - centers.mean(0), axis=1).max()))
    sys.path.insert(0, str(REPO / "scripts/truck"))
    from depth_inputs import Inputs
    contract = Inputs.load(prepared)
    dump(out / "input_identity.json", {"survey_path": str(survey), "survey_artifacts": {n: digest(survey / n) for n in
         ("survey.npz", "survey.json", "frames.csv")}, "prepared_identity": contract.identity,
         "metric_pose_source": "survey.npz:rgb_c2w; rigid floor transform, no scale change; integer-centered K",
         "windows": len(windows), "mocap_extent_m": dict(zip([w["id"] for w in windows], extents)),
         "anchors_above_0p3m_upper_bound": sum(x > .3 for x in extents), "train": len(train), "heldout": len(holdout)})


def infer(out, device):
    run_stage = import_module("study.phase2.2026-12-01.M4_gaussian.run_matrix").run_stage
    env = ["env", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=8", "PYTHONDONTWRITEBYTECODE=1",
           f"PYTHONPATH={REPO}:{WORK / 'environment/truck/depth/python'}"]
    if device == "cpu":
        env.append("CUDA_VISIBLE_DEVICES=")
    args = [*env, sys.executable, "-B", "-u", str(REPO / "scripts/truck/depth_vggt.py"),
            "--input", str(out / "prepared"), "--output", str(out / ("depth_" + device)),
            "--source", str(WORK / "environment/truck/depth/vggt-original-a288dd0"),
            "--weights", str(WORK / "models/vggt-1b-860abec/model.safetensors"),
            "--width", "392", "--first", "16", "--new", "12", "--overlap", "4", "--head-chunk", "2",
            "--device", device, "--precision", "bf16" if device == "cuda" else "fp32", "--threads", "8"]
    if device == "cuda":
        args.append("--offload")
    run_stage(out, out, "inference-" + device, args, gpu=device == "cuda")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("survey", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    out = args.out.resolve()
    if not (out / "input_identity.json").exists():
        prepare(args.survey.resolve(strict=True), out)
    infer(out, args.device)
