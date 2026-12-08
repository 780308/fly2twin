"""Export and score full SH3 Windsor PLYs on both fixed camera grids."""
import argparse
import hashlib
from importlib import import_module
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import cv2
import numpy as np
import torch

from recon.geometry.transforms import resize_K
from recon.io.common import digest, dump, load_json
from recon.io.export import export_scene
from scripts.reproduction.fit_scene import load_export
from scripts.truck.appearance import evaluate, inputs
from scripts.truck.display_metadata import update as display_metadata
from train_windsor import M7, PHASE, RESOURCE, TOTAL_STEPS, WORK

METRICS = import_module("study.sprints.2026-12-01.experiments.day5_gaussian.run_arm")


def model_directory(run, step):
    return run if step == TOTAL_STEPS else run / f"checkpoints/step-{step:05d}"


def export_models(run, steps):
    with np.load(M7 / "prepared/cameras.npz", allow_pickle=False) as camera:
        data = dict(frame_ids=camera["frame_ids"], timestamp_ns=camera["timestamp_ns"],
                    c2w_m=camera["c2w"], K_native=camera["K"])
    identity = load_json(run / "train/identity.json")
    norm = identity["normalization"]
    data.update(manifest=load_json(M7 / "prepared/manifest.json"), arbitrary_scale=True, center=norm["center"],
                meters_per_unit=norm["work_units_per_normalized_unit"],
                train_indices=np.array(load_json(M7 / "prepared/selection.json")["train_indices"]))
    old_cameras = M7 / "asset/export/cameras.npz"
    for step in steps:
        destination = model_directory(run, step)
        if step != TOTAL_STEPS:
            (destination / "train").mkdir(parents=True)
            checkpoint = run / f"train/step-{step}.pt"
            (destination / "train/final.pt").symlink_to(checkpoint)
        else:
            checkpoint = run / "train/final.pt"
        (destination / "fuse").mkdir()
        (destination / "fuse/initial.npz").symlink_to(M7 / "fusion/initial.npz")
        out = destination / "export"
        out.mkdir()
        load_torch = torch.load

        def add_config(path, **kwargs):
            state = load_torch(path, **kwargs)
            if Path(path).resolve() != checkpoint.resolve():
                raise ValueError("Export read an unexpected checkpoint")
            if step != TOTAL_STEPS:
                if state["degree"] != 3 or state["step"] != step:
                    raise ValueError("Intermediate checkpoint lacks full trained SH3")
                state["config"] = {"sh_degree": 3}
            return state

        with patch.object(torch, "load", add_config):
            export_scene(destination, out, data, name="Windsor silo",
                         subtitle=f"{identity['resolution'][0]}×{identity['resolution'][1]} · {step:,} updates · seed {identity['settings']['seed']}")
        display_metadata(out)
        with np.load(old_cameras) as old, np.load(out / "cameras.npz") as new:
            if any(not np.array_equal(new[key], old[key]) for key in old.files):
                raise ValueError("Export cameras differ from the Phase II bundle")
        # Preserve historical fused PLY byte-for-byte alongside the newly exported Gaussian.
        if digest(out / "cloud.ply") != digest(M7 / "asset/export/cloud.ply"):
            raise ValueError("Export cloud differs from original asset cloud")
        dump(out / "phase4-export.json", dict(step=step, source_checkpoint=str(checkpoint),
             checkpoint_sha256=digest(checkpoint), sh_degree=3, cameras_equal_archived_M7=True,
             files={name: digest(out / name) for name in ("gaussians.ply", "cloud.ply", "cameras.npz", "scene.json")}))


def model_stats(path, model):
    if model["sh0"].shape[1:] != (1, 3) or model["shN"].shape[1:] != (15, 3):
        raise ValueError(f"Expected all 48 color coefficients in {path}")
    if any(not torch.isfinite(x).all().item() for x in model.values()):
        raise ValueError(f"Nonfinite Gaussian parameter in {path}")
    return dict(gaussians=len(model["means"]), sh_degree=3, gaussian_ply_bytes=path.stat().st_size,
                full_sh_color_coefficients_per_gaussian=48, source_sha256=digest(path))


def summarize(rows, target, direct_resolution, reload):
    metrics = {}
    for key in ("psnr", "ssim", "lpips_alex", "alpha_above_half"):
        values = np.array([float(row[key]) for row in rows])
        metrics[key] = dict(mean=float(values.mean()), median=float(np.median(values)),
                            p10=float(np.percentile(values, 10)), p90=float(np.percentile(values, 90)),
                            worst_5_mean=float(np.sort(values)[-5:].mean() if key == "lpips_alex"
                                               else np.sort(values)[:5].mean()))
    targets = {int(r["frame_id"]): r for r in rows}
    dump(target, dict(count=len(rows), metrics=metrics, evaluation_resolution=direct_resolution,
         worst_5_psnr=sorted(rows, key=lambda row: float(row["psnr"]))[:5],
         worst_5_ssim=sorted(rows, key=lambda row: float(row["ssim"]))[:5],
         worst_5_lpips=sorted(rows, key=lambda row: -float(row["lpips_alex"]))[:5], key_view=targets[2623], **reload))


def read_view_rows(path):
    import csv
    with path.open() as source:
        rows = list(csv.DictReader(source))
    return [{key: int(value) if key in ("frame_id", "valid_pixels", "ssim_centers") else float(value)
             for key, value in item.items()} for item in rows]


def reopen(model_dirs, evaluation_dirs):
    cv2.setNumThreads(1)
    data, image, _, _, _ = inputs(M7 / "prepared", M7 / "fusion", 512, 40000)
    c2w = data["c2w_m"]
    test_ids = data["frame_ids"][data["test_indices"]]
    perceptual = METRICS.perceptual_metric()
    lpips_weights = Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth"
    state = perceptual.state_dict()
    lpips_state_hash = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        lpips_state_hash.update(name.encode())
        lpips_state_hash.update(tensor.detach().cpu().numpy().tobytes())
    metric_info = dict(backbone="torchmetrics LPIPS AlexNet with normalize=True",
                       backbone_sha256=digest(lpips_weights), metric_state_sha256=lpips_state_hash.hexdigest(),
                       psnr="full-canvas RGB float32; mean of frame scores",
                       ssim="11×11 Gaussian σ1.5, valid centers 5 pixels from image boundary; mean of frame scores")
    for model_dir, result in zip(model_dirs, evaluation_dirs, strict=True):
        export = model_dir / "export"
        path = export / "gaussians.ply"
        scene = load_json(export / "scene.json")
        norm = scene["world_from_normalized"]
        if scene["units"] != "arbitrary" or scene["preferred_model"]["sh_degree"] != 3:
            raise ValueError("Only the full SH3 model in the frozen working units is eligible")
        if not np.array_equal(norm["center"], data["center"]) or norm["meters_per_unit"] != data["meters_per_unit"]:
            raise ValueError("Gaussian source and evaluation cameras use different normalization")
        with np.load(export / "cameras.npz") as camera:
            for actual, expected in [(camera["c2w"], c2w), (camera["K"], data["K_native"]),
                                     (camera["frame_ids"], data["frame_ids"])]:
                if not np.array_equal(actual, expected):
                    raise ValueError("Export camera identity mismatch")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        model = load_export(path, norm["center"], norm["meters_per_unit"])
        torch.cuda.synchronize()
        stats = dict(load_seconds=time.perf_counter()-started, **model_stats(path, model))
        if scene["gaussian_count"] != stats["gaussians"]:
            raise ValueError("PLY count differs from scene metadata")
        for w, h in ((512, 288), (1024, 576)):
            native_w, native_h = data["manifest"]["resolution"]
            K = resize_K(data["K_native"], w, h, native_w, native_h)
            K[:, :2, 2] += .5
            eval_data = dict(data, width=w, height=h, K=torch.from_numpy(K).to("cuda", dtype=torch.float32))
            label = f"ply-{w}"
            start_eval = time.perf_counter()
            evaluate(result, eval_data, image, model, label, 3, perceptual=perceptual)
            path_eval = result / "evaluation" / label
            seen = read_view_rows(path_eval / "views.csv")
            if not np.array_equal([row["frame_id"] for row in seen], test_ids):
                raise ValueError("The complete set of 22 holdout images was not reopened")
            summarize(seen, path_eval / "quality.json", [w, h], dict(
                stats, fixed_camera_rgb_holdout=True, total_evaluation_seconds=time.perf_counter()-start_eval,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30, metric_protocol=metric_info,
                source_ply=str(path), camera_sha256=digest(export / "cameras.npz"), raster_K=K[0].tolist()))
        del model


def stage(run, name, command, gpu):
    RESOURCE.run_stage(run, run, name, [sys.executable, "-B", "-u", *map(str, command)], gpu=gpu)


def main():
    # Keep W's exact sm_120 build stable while S uses another Ninja version.
    cached = PHASE / "w_jit_cache"
    shared = WORK / "environment/torch_extensions"
    if os.environ.get("TORCH_EXTENSIONS_DIR") == str(shared) and (cached / "gsplat_cuda/gsplat_cuda.so").is_file():
        os.environ["TORCH_EXTENSIONS_DIR"] = str(cached)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["export", "reopen", "run", "historical", "historical-run",
                                         "video", "verify-ply", "read-ply"])
    parser.add_argument("run", type=Path)
    parser.add_argument("--steps", nargs="+", type=int, choices=[2000, 8000, TOTAL_STEPS], default=[TOTAL_STEPS])
    parser.add_argument("--output", type=Path, help="New output directory for verify-ply")
    args = parser.parse_args()
    run = args.run.resolve()
    if args.mode == "verify-ply":
        if args.output is None:
            parser.error("verify-ply requires --output in a new writable directory")
        output = args.output.resolve()
        output.mkdir()
        stage(output, "verify-ply", [Path(__file__).resolve(), "read-ply", run, "--output", output], True)
        return
    if args.mode == "read-ply":
        if args.output is None or not args.output.is_dir():
            parser.error("read-ply requires an existing output directory")
        reopen([run], [args.output.resolve(strict=True)])
        return
    if run.parent != PHASE or not run.name.startswith("w"):
        parser.error("Use an isolated Windsor run directory under the Phase IV work root")
    run.mkdir(exist_ok=True)
    checkpoints = [model_directory(run, step) for step in args.steps]
    if args.mode == "export":
        export_models(run, args.steps)
    elif args.mode == "reopen":
        reopen(checkpoints, checkpoints)
    elif args.mode == "historical":
        reopen([M7 / "asset"], [run])
    elif args.mode == "historical-run":
        stage(run, "reopen", [Path(__file__).resolve(), "historical", run], True)
    elif args.mode == "run":
        self = Path(__file__).resolve()
        stages = ["--steps", *args.steps]
        stage(run, "export", [self, "export", run, *stages], False)
        stage(run, "reopen", [self, "reopen", run, *stages], True)
    elif args.mode == "video":
        for folder in checkpoints:
            stage(folder, "video", ["-m", "scripts.truck.walkthrough", folder,
                                    "--width", "640", "--fps", "24", "--seconds", "30", "--pts"], True)


if __name__ == "__main__":
    main()
