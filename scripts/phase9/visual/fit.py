"""Train TUM with the Phase II gsplat path and export full-SH PLY."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch

from recon.gaussian.train import train
from recon.io.common import dump
from recon.io.export import export_scene
from scripts.phase9.visual.input_data import Survey, digest


def fit(survey_path, init, output, config, arm, mode):
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("This Fly2Twin gsplat path needs CUDA")
    survey = Survey(survey_path, config)
    init_metadata = json.loads((init / "initialization.json").read_text())
    if init_metadata["training_frames"] != survey.train.tolist():
        raise ValueError("Initialization training roster differs from frozen roster")
    initial = init / f"{arm}.npz"
    if digest(initial) != init_metadata["initial_sha256"][arm]:
        raise ValueError("Initialization hash mismatch")
    with np.load(initial, allow_pickle=False) as seeds:
        points, colors = seeds["points"], seeds["colors"]
    with np.errstate(invalid="raise"):
        if not np.isfinite(points).all() or not np.isfinite(colors).all():
            raise ValueError("Non-finite Gaussian initialization")
    out_train, out_init, out_export = [output / item for item in ("train", "fuse", "export")]
    for path in (out_train, out_init, out_export):
        path.mkdir(parents=True)
    shutil.copyfile(initial, out_init / "initial.npz")
    profile = config[mode]
    width, height = profile["width"], profile["height"]
    # OpenCV K uses integer pixel centres. gsplat samples x + .5 and y + .5.
    K = survey.intrinsics(width, height).astype("f4")
    K[:2, 2] += .5
    ids = survey.train
    train_poses = survey.rgb_poses[ids].astype("f4")
    center = train_poses[:, :3, 3].mean(0)
    scale = float(np.percentile(np.linalg.norm(train_poses[:, :3, 3] - center, axis=1), 95))

    @lru_cache(maxsize=32)
    def rgb(frame, width, height):
        if frame not in survey.train_set:
            raise ValueError(f"Training RGB attempted holdout frame {frame}")
        return survey.rgb(frame, width, height)

    def measured_depth(local, width, height):
        return survey.registered_depth(int(ids[local]), width, height)

    data = dict(frame_ids=ids, c2w=torch.from_numpy(train_poses).cuda(),
                K=torch.from_numpy(np.repeat(K[None], len(ids), axis=0)).cuda(),
                train_indices=np.arange(len(ids)), test_indices=np.empty(0, dtype=int),
                width=width, height=height, group=arm, camera_group="TUM fixed RGB mocap",
                points=points, colors=colors, meters_per_unit=1., center=[0., 0., 0.],
                depth_source="Measured training Kinect optical-z / 5000, motion compensated to RGB",
                scene_scale=scale)
    if arm == "T2":
        data["external_prior"] = measured_depth
    settings = dict(steps=profile["steps"], exact_steps=True, scale_densification=False, sh_interval=profile["sh_interval"],
                    depth_lambda=config["depth_lambda"][arm], aniso_lambda=0., seed=config["seed"],
                    audit_updates=True, pose_opt=False)
    train(data, out_train, init, rgb, settings)
    actual = np.load(out_train / "frame_sequence.npy", allow_pickle=False)
    if not set(actual).issubset(survey.train_set):
        raise ValueError("Gaussian update consumed a holdout frame")
    if mode == "formal" and set(actual) != survey.train_set:
        raise ValueError("A training frame was skipped in the formal run")
    # Export only after training; retain all camera locations for fixed comparisons.
    data.update(frame_ids=np.arange(len(survey.rows)),
                c2w_m=survey.rgb_poses.astype("f4"), K_native=np.repeat(survey.K[None], len(survey.rows), axis=0),
                timestamp_ns=np.array([round(float(row["rgb_s"]) * 1e9) for row in survey.rows], dtype=np.int64),
                manifest={"resolution": [640, 480], "world_up": [0, 0, 1]}, train_indices=survey.train)
    title = {"T1": "T1 · RGB 3DGS", "T2": "T2 · RGB-D 3DGS"}
    export_scene(output, out_export, data, reference_drone=True, name=title[arm], subtitle="TUM Freiburg1 Room · mocap metres")
    dump(output / "identity.json", {
        "arm": arm, "mode": mode, "width": width, "height": height,
        "seed_count": len(points), "actual_distinct_training_frames": len(set(actual)),
        "init_sha256": digest(initial),
        "export_sha256": {path.name: digest(path) for path in sorted(out_export.iterdir())},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey", type=Path)
    parser.add_argument("initialization", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("arm", choices=("T1", "T2"))
    parser.add_argument("mode", choices=("smoke", "formal"))
    args = parser.parse_args()
    fit(args.survey, args.initialization, args.output, json.loads(args.config.read_text()), args.arm, args.mode)
