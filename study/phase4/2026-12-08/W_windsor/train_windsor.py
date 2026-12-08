"""Extend the Windsor M7 optimizer past its original 2,000-step schedule."""
import argparse
import hashlib
from importlib import import_module
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import cv2
import numpy as np
import torch

from recon.gaussian.schedule import schedule
from recon.geometry.transforms import resize_K
from recon.io.common import digest, dump, load_json
from scripts.truck.appearance import checkpoints, inputs


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
WORK = REPO.parent / "fly2twin_work"
PHASE = WORK / "phase4_20261208"
M7 = WORK / "phase2_20261201/m7_video_01"
HISTORICAL_STEPS = 2000
TOTAL_STEPS = 15000
TRAINER = import_module("recon.gaussian.train")
RESOURCE = import_module("study.phase2.2026-12-01.M4_gaussian.run_matrix")


class HistoricalMeanLR(torch.optim.lr_scheduler.ExponentialLR):
    """Decays exactly as M7 for 2k updates, then holds the attained LR."""

    def get_lr(self):
        if self.last_epoch > HISTORICAL_STEPS:
            return [group["lr"] for group in self.optimizer.param_groups]
        return super().get_lr()


def frozen_plan(count, steps=None, **kwargs):
    original = schedule(count, HISTORICAL_STEPS, **kwargs)
    return dict(original, steps=steps)


def verify_inputs(data, indices, source, historical, run):
    out = run / "train"
    manifest = load_json(source / "prepared/manifest.json")
    calibration = load_json(source / "camera/calibrations.json")["pinhole"][0]
    historical_data = historical["train_ids"], historical["dev_ids"]
    actual_data = [data["frame_ids"][data[k]].tolist() for k in ("train_indices", "test_indices")]
    if list(historical_data) != actual_data or [len(a) for a in actual_data] != [154, 22]:
        raise ValueError("Windsor split differs from Phase II")
    if not np.array_equal(indices, np.load(source / "asset/train/init_indices.npy", allow_pickle=False)):
        raise ValueError("The 40,000 initial point indices differ from M7")
    fx, fy, cx, cy = calibration["params"]
    w, h = data["width"], data["height"]
    native_w, native_h = manifest["resolution"]
    if (w, h) not in [(512, 288), (1024, 576)]:
        raise ValueError("Unexpected raster size")
    reference = np.array([[fx*w/native_w, 0, cx*w/native_w],
                          [0, fy*h/native_h, cy*h/native_h], [0, 0, 1]])
    actual_K = data["K"].cpu().numpy()
    np.testing.assert_allclose(actual_K, np.broadcast_to(reference, actual_K.shape), atol=1e-4, rtol=0)
    with np.load(source / "fusion/cache/frames.npz", allow_pickle=False) as cache:
        if not np.array_equal(cache["frame_ids"], data["frame_ids"]):
            raise ValueError("Depth slot order changed")
    np.savez(out / "cameras-raster.npz", frame_ids=data["frame_ids"], K_raster=actual_K,
             c2w_work=data["c2w_m"], resolution=[w, h])
    return dict(train_ids=actual_data[0], dev_ids=actual_data[1],
                raster_K_reference=reference.tolist(), raster_K_max_float32_error=float(np.max(np.abs(actual_K-reference))),
                source_K_colmap_edge_origin=calibration["params"], source_resolution=manifest["resolution"],
                depth_method="frozen nearest-neighbor optical-z and separate nearest uint8-based validity, finite and positive",
                depth_nonzero_holdout_slots=0, rgb_method="OpenCV INTER_AREA from fixed undistorted JPEGs")


def train(run, source, width, seed, save_intermediate=False):
    cv2.setNumThreads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Windsor uses exactly one local GPU")
    out = run / "train"
    out.mkdir()
    old = load_json(source / "asset/train/identity.json")
    core_files = {"recon/gaussian/train.py": "trainer_sha256", "scripts/truck/appearance.py": "adapter_sha256"}
    for file, key in core_files.items():
        if digest(REPO / file) != old[key]:
            raise ValueError(f"The baseline prefix requires the Phase II implementation of {file}")
    source_files = {"fusion/initial.npz": "initial_sha256", "prepared/manifest.json": "manifest_sha256",
                    "prepared/selection.json": "selection_sha256", "prepared/cameras.npz": "cameras_sha256"}
    for file, key in source_files.items():
        if digest(source / file) != old[key]:
            raise ValueError(f"Phase II input mismatch for {file}")
    data, image, _, _, indices = inputs(source / "prepared", source / "fusion", width, 40000)
    if width == 1024:
        # M7's generic auto-height rounds to 575 here. W2 uses exactly twice
        # the 512×288 raster, including anisotropic focal-length scaling.
        data["height"] = 576
        native_w, native_h = data["manifest"]["resolution"]
        K = resize_K(data["K_native"], width, data["height"], native_w, native_h)
        K[:, :2, 2] += .5
        data["K"] = torch.as_tensor(K, dtype=torch.float32, device="cuda")
    controls = verify_inputs(data, indices, source, old, run)
    old_settings = load_json(source / "asset/train/config.json")["training_settings"]
    settings = dict(old_settings, steps=TOTAL_STEPS, seed=seed, audit_updates=True)
    retained_steps = {2000, 8000} if (save_intermediate or (seed == 42 and width == 512)) else set()
    expected = frozen_plan(len(controls["train_ids"]), TOTAL_STEPS)
    if dict(expected, steps=HISTORICAL_STEPS) != old["schedule"]:
        raise ValueError("Phase II densification and SH schedules do not match")
    data.update(group="Windsor silo", camera_group="Windsor video SfM",
                depth_source="VGGT-1B optical-z in arbitrary working units")
    np.save(out / "init_indices.npy", indices)
    fusion_paths = ["fusion/" + name for name in ("initial.npz", "fused.ply", "report.json", "scale.json",
                    "scales.npz", "cache/frames.npz", "cache/depth_m.npy", "cache/good.npy")]
    paths = list(dict.fromkeys([*source_files, *fusion_paths, "depth_bf16/windows.json", "selected_source_frames.json",
                               "camera/calibrations.json", "asset/train/config.json", "asset/train/init_indices.npy"]))
    inputs_sha = {p: digest(source / p) for p in paths}
    manifest = load_json(source / "prepared/manifest.json")
    images = {str(row["frame_id"]): digest(Path(row["path"])) for row in manifest["frames"]}
    weights = WORK / "models/vggt-1b-860abec/model.safetensors"
    frozen_weights_sha = "f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e"
    if load_json(source / "depth_bf16/windows.json")["weight_sha256"] != frozen_weights_sha:
        raise ValueError("Unexpected VGGT model digest")
    measured_video = digest(source / "windsor.mp4")
    if measured_video != "577496bcc26d2558b230faa479db9119b1cddf7452d91cf6eeddcf375241a302":
        raise ValueError("Unexpected Windsor source MP4 digest")
    dump(out / "identity.json", dict(run=run.name, git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
         source=str(source), source_video_sha256=measured_video, depth_weights_path=str(weights), depth_weights_sha256=frozen_weights_sha,
         depth_inference_reused=True, settings=settings, schedule=expected, initial_sampling_seed=42,
         init_indices_sha256=digest(out / "init_indices.npy"), resolution=[width, data["height"]],
         source_sha256=inputs_sha, prepared_rgb_sha256=images, frozen_prefix_updates=HISTORICAL_STEPS,
         mean_lr_gamma=0.01**(1/HISTORICAL_STEPS), mean_lr_after_prefix="constant attained at end of update 2000",
         normalization=dict(center=data["center"], work_units_per_normalized_unit=data["meters_per_unit"],
                            scene_scale=data["scene_scale"]),
         code_sha256={p: digest(REPO / p) for p in [*core_files, "recon/gaussian/render.py",
                      "recon/gaussian/strategy.py", "recon/gaussian/schedule.py", str(Path(__file__).relative_to(REPO))]},
         retained_update_steps=[*sorted(retained_steps), TOTAL_STEPS],
         **controls))

    def record_initial(splats, plan):
        fields = {key: hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest()
                  for key, value in sorted(splats.items())}
        dump(out / "initial-model.json", dict(parameter_sha256=fields, plan=plan))

    data["record_initial"] = record_initial
    data["record_step"] = checkpoints(out, retained_steps, 250)

    def scheduler(optimizer, gamma):
        return HistoricalMeanLR(optimizer, gamma=0.01**(1/HISTORICAL_STEPS))

    with patch.object(TRAINER, "schedule", frozen_plan), patch.object(torch.optim.lr_scheduler, "ExponentialLR", scheduler):
        TRAINER.train(data, out, None, image, settings)
    config = load_json(out / "config.json")
    old_config = load_json(source / "asset/train/config.json")
    for field in ("strategy", "sh_degree_interval", "depth_lambda", "aniso_lambda", "torch_version", "gsplat_version"):
        if config[field] != old_config[field]:
            raise ValueError(f"Unexpected historical-prefix configuration change in {field}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=["train", "schedule"])
    parser.add_argument("run", type=Path)
    parser.add_argument("--width", type=int, choices=[512, 1024], required=True)
    parser.add_argument("--seed", type=int, choices=[42, 43], required=True)
    parser.add_argument("--save-intermediate", action="store_true", help="Also retain the 2k and 8k snapshots")
    args = parser.parse_args()
    run = args.run.resolve()
    if run.parent != PHASE or not run.name.startswith("w"):
        parser.error("Use an isolated Windsor run directory under the Phase IV work root")
    if args.op == "train":
        train(run, M7, args.width, args.seed, args.save_intermediate)
        return
    if not (PHASE / "w0_quality/2623-raw-4k.png").is_file():
        raise FileNotFoundError("Complete W0 before launching W1")
    run.mkdir(exist_ok=True)
    cmd = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "train", str(run),
           "--width", str(args.width), "--seed", str(args.seed)]
    if args.save_intermediate:
        cmd.append("--save-intermediate")
    RESOURCE.run_stage(run, run, "train", cmd, gpu=True)


if __name__ == "__main__":
    main()
