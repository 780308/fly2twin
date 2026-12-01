"""Verify the frozen D data and appearance handoff against the M0 CPU replay."""

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import cv2
import numpy as np
import torch

from recon.gaussian.schedule import schedule
from recon.gaussian.strategy import BaselineStrategy
from recon.io.common import digest
from recon.io.ply import read_ply
from scripts.truck.appearance import inputs


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def verify(work, replay):
    prep = work / "data/prepared/D"
    depth = work / "truck/D/depth/vggt-1b"
    frozen = work / "truck/runs/D-vggt-15000"
    rerender = work / "sprint_20261201/E01_truck_D_micro_r2/historical-D"
    reference = Path("study/sprints/2026-12-01/experiments/baseline")
    first_round = {row["path"]: row["sha256"] for row in rows(reference / "input_and_result_hashes.csv")}
    rerender_inputs = read(rerender / "inputs.json")
    window_plan = read(depth / "windows.json")
    train_id = read(frozen / "train/identity.json")
    config = read(frozen / "train/config.json")
    split = read(prep / "selection.json")
    train, dev = split["train_frame_ids"], split["holdout_frame_ids"]
    manifest = read(prep / "manifest.json")
    hashes = {}

    def record(path, *expected):
        relative = str(path.relative_to(work))
        actual = digest(path)
        references = list(expected)
        if relative in first_round:
            references.append(first_round[relative])
        if str(path) in rerender_inputs:
            references.append(rerender_inputs[str(path)])
        assert all(actual == item for item in references), relative
        hashes[relative] = {"bytes": path.stat().st_size, "sha256": actual, "matched_records": len(references)}
        return actual

    for filename, field in {"manifest.json": "manifest", "selection.json": "selection", "cameras.npz": "cameras"}.items():
        record(prep / filename, window_plan["input_identity"][filename], train_id[f"{field}_sha256"])
    assert train == train_id["train_ids"] == window_plan["train_rgb_frame_ids"]
    assert dev == train_id["dev_ids"] == window_plan["excluded_evaluation_frame_ids"]
    assert len(train) == 220 and len(dev) == 31 and not set(train) & set(dev)
    frame_map = {int(row["frame_id"]): row for row in rows(prep / "frame_map.csv")}
    record(prep / "frame_map.csv")
    for frame in manifest["frames"]:
        fid = frame["frame_id"]
        row = frame_map[fid]
        assert int(row["timestamp_ns"]) == frame["timestamp_ns"]
        assert row["timestamp_kind"] == manifest["timestamp_kind"] == "ordering_placeholder"
        rgb = Path(frame["path"])
        expected = [row["image_sha256"]]
        if fid in train:
            expected.append(window_plan["image_sha256"][str(fid)])
        record(rgb, *expected)
    assert len(frame_map) == len(manifest["frames"]) == 251

    record(depth / "windows.json")
    weight = work / f"models/vggt-1b-{window_plan['weight_revision'][:7]}/model.safetensors"
    record(weight, window_plan["weight_sha256"])
    groups = window_plan["windows"]
    assert len(groups) == 18 and [fid for group in groups for fid in group["new"]] == train
    for group in groups:
        folder = depth / group["id"]
        record(folder / "report.json")
        record(folder / "prediction.npz", read(folder / "report.json")["prediction_sha256"])
        with np.load(folder / "prediction.npz", allow_pickle=False) as prediction:
            np.testing.assert_array_equal(group["idx"], prediction["frame_ids"])
        assert len(group["idx"]) == 16 and not set(group["idx"]) & set(dev)
    assert all(len(set(a["idx"]) & set(b["idx"])) == 4 for a, b in zip(groups, groups[1:]))

    for name in ("train/identity.json", "train/config.json", "train/train_stats.json", "train/train_visits.npz",
                 "train/init_indices.npy", "train/prior_pixels.json", "train/final.pt", "export/scene.json",
                 "export/cameras.npz", "export/cloud.ply", "export/gaussians.ply"):
        record(frozen / name)
    record(frozen / "fuse/initial.npz", train_id["initial_sha256"])
    record(replay / "initial.npz", train_id["initial_sha256"])
    record(work / "truck/D/fuse/vggt-1b/initial.npz", train_id["initial_sha256"])
    for path, key in {"recon/gaussian/train.py": "trainer_sha256", "scripts/truck/appearance.py": "adapter_sha256"}.items():
        content = subprocess.check_output(["git", "show", f"{train_id['git']}:{path}"])
        assert hashlib.sha256(content).hexdigest() == train_id[key]

    # Only tensor placement is redirected for this read-only check of the regular input adapter.
    tensor = torch.tensor

    def cpu_tensor(*args, **kwargs):
        assert kwargs["device"] == "cuda"
        return tensor(*args, **dict(kwargs, device="cpu"))

    cv2.setNumThreads(1)
    with patch("scripts.truck.appearance.torch.tensor", side_effect=cpu_tensor):
        data, _, _, _, selected = inputs(prep, replay, train_id["width"], train_id["seed_cap"], train_id["pilot"])
    np.testing.assert_array_equal(selected, np.load(frozen / "train/init_indices.npy", allow_pickle=False))
    assert len(selected) == train_id["actual_seeds"] == 40000
    np.testing.assert_array_equal(data["frame_ids"][data["train_indices"]], train)
    np.testing.assert_array_equal(data["frame_ids"][data["test_indices"]], dev)
    assert [data["width"], data["height"]] == config["resolution"] == [640, 357]
    assert data["center"] == config["normalization_center"]
    assert data["meters_per_unit"] == config["sfm_units_per_normalized_unit"]
    assert data["scene_scale"] == config["scene_scale"] and "image_mask" not in data
    training_pixels = {}
    for index in data["train_indices"]:
        _, mask = data["external_prior"](index, data["width"], data["height"])
        training_pixels[str(data["frame_ids"][index])] = int(mask.sum())
    assert training_pixels == read(frozen / "train/prior_pixels.json")
    with np.load(frozen / "train/train_visits.npz", allow_pickle=False) as visits:
        np.testing.assert_array_equal(visits["frame_ids"], train)
        visits_summary = dict(steps=int(visits["visits"].sum()), minimum=int(visits["visits"].min()),
                              maximum=int(visits["visits"].max()))
    assert visits_summary == {"steps": 15000, "minimum": 68, "maximum": 69}

    plan = schedule(len(train), config["steps"], scale_densification=config["training_settings"]["scale_densification"])
    assert plan == train_id["schedule"]
    settings = config["training_settings"]
    strategy = asdict(BaselineStrategy(**plan["strategy"], reset_at_zero=settings.get("reset_at_zero", False),
                                        densification_enabled=settings.get("densification_enabled", True)))
    assert strategy.pop("densification_enabled") is True and strategy == config["strategy"]
    assert settings["depth_lambda"] == config["depth_lambda"] == 0.1

    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(frozen / "train/final.pt", map_location="cpu", weights_only=True)
    assert checkpoint["config"] == config
    scene = read(frozen / "export/scene.json")
    gaussians = read_ply(frozen / "export/gaussians.ply")
    cloud = read_ply(frozen / "export/cloud.ply")
    assert len(gaussians) == len(checkpoint["splats"]["means"]) == scene["gaussian_count"] == 1117101
    assert len(cloud) == 225802 and scene["units"] == "arbitrary"
    assert sum(name.startswith("f_dc_") for name in gaussians.dtype.names) == 3
    assert sum(name.startswith("f_rest_") for name in gaussians.dtype.names) == 45
    assert all(np.isfinite(gaussians[name]).all() for name in gaussians.dtype.names)
    assert data["center"] == scene["world_from_normalized"]["center"]
    assert data["meters_per_unit"] == scene["world_from_normalized"]["meters_per_unit"]

    reference_row = next(row for row in rows(reference / "historical_scores.csv") if row["run"] == frozen.name)
    metrics = {}
    for source, repeat in (("final", "checkpoint"), ("ply", "ply")):
        evaluation = frozen / "evaluation" / source
        repeated = rerender / "evaluation" / repeat
        for filename in ("views.csv", "summary.json"):
            record(evaluation / filename, record(repeated / filename))
        record(evaluation / "lpips.csv")
        record(evaluation / "lpips.json")
        view_rows, lpips_rows = rows(evaluation / "views.csv"), rows(evaluation / "lpips.csv")
        assert [int(row["frame_id"]) for row in view_rows] == [int(row["frame_id"]) for row in lpips_rows] == dev
        assert {int(row["valid_pixels"]) for row in view_rows} == {228480}
        assert {int(row["ssim_centers"]) for row in view_rows} == {218610}
        summary, lpips = read(evaluation / "summary.json"), read(evaluation / "lpips.json")
        assert summary["fixed_poses"] and summary["views"] == lpips["count"] == 31
        assert summary["resolution"] == lpips["resolution"] == [640, 357]
        means = {name: float(np.mean([float(row[name]) for row in view_rows])) for name in ("psnr", "ssim")}
        means["lpips"] = float(np.mean([float(row["lpips_alex"]) for row in lpips_rows]))
        np.testing.assert_allclose(list(means.values()), [summary["metrics"]["psnr"]["mean"],
                                                         summary["metrics"]["ssim"]["mean"], lpips["mean"]],
                                   rtol=0, atol=1e-12)
        if source == "final":
            np.testing.assert_allclose(list(means.values()), [float(reference_row[key]) for key in means],
                                       rtol=0, atol=1e-12)
        metrics[source] = dict(views=31, resolution=summary["resolution"], **means)
    reload_record = read(frozen / "evaluation/ply/reload.json")
    record(frozen / "evaluation/ply/reload.json", record(rerender / "evaluation/ply/reload.json"))
    assert reload_record["source_sha256"] == hashes[str((frozen / "export/gaussians.ply").relative_to(work))]["sha256"]

    return {"run": replay.parent.name, "rgb_count": len(frame_map), "train_frames": len(train), "dev_frames": len(dev),
            "window_count": len(groups), "raw_rgb_resolution": manifest["resolution"],
            "depth_resolution": window_plan["resolution"], "model_source_commit": window_plan["source_commit"],
            "historical_training_commit": train_id["git"], "initial_seeds": len(selected),
            "training_prior_masks_matched": len(training_pixels), "visits": visits_summary,
            "gaussians": len(gaussians), "cloud_points": len(cloud), "metrics": metrics, "ply_reload": reload_record,
            "files": hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("run", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(verify(arguments.work.resolve(), arguments.run.resolve() / "full_fusion"), indent=2))
