"""Optimize, export, and independently reopen a registered Truck D40 Gaussian arm."""

import argparse
import hashlib
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch

from recon.gaussian.render import render
from recon.gaussian.train import train, memory_stats
from recon.io.common import digest, dump
from recon.io.export import export_scene
from scripts.reproduction.fit_scene import load_export
from scripts.truck.appearance import evaluate, inputs, read, table
from scripts.truck.display_metadata import update as display_metadata


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
FUSION_ARMS = {"voxel-003", "support-3", "agreement-0015", "confidence-q25", "revisit"}


def distribution(splats, work_per_normalized):
    opacity = splats["opacities"].detach().sigmoid().cpu().numpy()
    axes = splats["scales"].detach().exp().cpu().numpy() * work_per_normalized
    if not np.isfinite(axes).all() or not np.isfinite(opacity).all():
        raise ValueError("Nonfinite Gaussian axes or opacity")
    axis_max, axis_min = axes.max(1), axes.min(1)
    return dict(count=len(opacity), opacity=opacity, axis_max_work=axis_max, axis_min_work=axis_min,
                axis_ratio=axis_max / axis_min)


def write_distribution(out, label, splats, work_per_normalized):
    hist = distribution(splats, work_per_normalized)
    np.savez_compressed(out / f"{label}-statistics.npz", **hist)
    dump(out / f"{label}-statistics.json", dict(count=hist.pop("count"),
         quantiles=[0, 10, 25, 50, 75, 90, 99, 100],
         **{key: np.percentile(values, [0, 10, 25, 50, 75, 90, 99, 100]).tolist()
            for key, values in hist.items()}))


def callbacks(data, run, eval_data, image):
    rows = []
    out = run / "train"

    def initial(splats, _plan):
        write_distribution(out, "initial", splats, data["meters_per_unit"])
        with torch.inference_mode():
            evaluate(run, eval_data, image, splats, "initial", 0)
        # Clear cached allocations from initial evaluation before training measurement.
        torch.cuda.empty_cache()

    def step(step_id, splats, plan, loss, rgb, depth, aniso, start):
        import time
        if step_id in (1, plan["steps"]) or step_id % 5 == 0:
            torch.cuda.synchronize()
            rows.append(dict(step=step_id, seconds=time.perf_counter() - start, total=float(loss.detach()),
                             rgb=float(rgb.detach()), depth=float(depth.detach()), aniso=float(aniso.detach()),
                             gaussians=len(splats["means"]), **memory_stats()))
            if step_id in (1, plan["steps"]) or step_id % 50 == 0:
                table(out / "curve.csv", rows)
    return initial, step


def evaluation_data(data, width):
    from recon.geometry.transforms import resize_K
    native_w, native_h = data["manifest"]["resolution"]
    height = round(native_h * width / native_w)
    K = resize_K(data["K_native"], width, height, native_w, native_h)
    K[:, :2, 2] += 0.5
    return dict(data, width=width, height=height, K=torch.as_tensor(K, dtype=torch.float32, device="cuda"))


def identity(prepared, baseline, cloud, run, values, data, indices, geometry):
    files = [prepared / name for name in ("manifest.json", "selection.json", "cameras.npz")]
    files += [baseline / "report.json", cloud / "report.json", cloud / "initial.npz"]
    files += [baseline / "cache" / name for name in ("frames.npz", "depth_m.npy", "good.npy")]
    files += [geometry / name for name in ("geometry.json", "fixed-laser-depth.npz")]
    files += [HERE / "matrix.json", Path(__file__), REPO / "recon/gaussian/train.py",
              REPO / "recon/gaussian/strategy.py", REPO / "scripts/truck/appearance.py"]
    ids = data["frame_ids"]
    train_ids, eval_ids = (ids[data[key]].tolist() for key in ("train_indices", "test_indices"))
    return dict(arm=run.name, settings=values, inputs={str(path): digest(path) for path in files},
                git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                git_status=subprocess.check_output(["git", "status", "--short"], cwd=REPO, text=True).splitlines(),
                normalization=dict(center=data["center"], work_per_normalized_unit=data["meters_per_unit"],
                                   scene_scale=data["scene_scale"]),
                actual_initial=len(indices), seed_index_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
                train_frame_ids=train_ids, fixed_dev_frame_ids=eval_ids, initial_cloud=str(cloud),
                depth_cache=str(baseline / "cache"))


@torch.inference_mode()
def rendered_geometry(run, eval_data, splats, geometry):
    metadata = read(geometry / "geometry.json")
    with np.load(geometry / "fixed-laser-depth.npz", allow_pickle=False) as z:
        depths = dict(zip(z["frame_ids"], z["optical_z_m"]))
    meters_per_normalized = eval_data["meters_per_unit"] * metadata["meters_per_work_unit"]
    w, h = eval_data["width"], eval_data["height"]
    if [w, h] != metadata["resolution"]:
        raise ValueError("Laser reference resolution mismatch")
    records = []
    for index in eval_data["test_indices"]:
        fid = int(eval_data["frame_ids"][index])
        gt = depths[fid]
        valid = np.isfinite(gt)
        pred, alpha, _ = render(splats, eval_data["c2w"][index:index+1], eval_data["K"][index:index+1],
                                w, h, degree=3, depth=True)
        z_m = pred[0, ..., 3].cpu().numpy() * meters_per_normalized
        alpha = alpha[0, ..., 0].cpu().numpy()
        covered = valid & np.isfinite(z_m) & (z_m > 0) & (alpha >= metadata["alpha_threshold"])
        err = np.abs(z_m[covered] - gt[covered])
        row = dict(frame_id=fid, laser_pixels=int(valid.sum()), covered_pixels=int(covered.sum()),
                   hits_5cm=int(np.count_nonzero(err < metadata["match_threshold_m"])),
                   median_abs_err_m=float(np.median(err)) if err.size else None,
                   p90_abs_err_m=float(np.percentile(err, 90)) if err.size else None)
        records.append(row)
    table(run / "evaluation" / "geometry.csv", records)


def init_and_train(run, prepared, baseline, cloud, geometry, values, data, eval_data, image, indices):
    out = run / "train"
    out.mkdir()
    digest_record = identity(prepared, baseline, cloud, run, values, data, indices, geometry)
    if len(indices) != values["initial_cap"]:
        raise ValueError(f"Initializer has only {len(indices)} of {values['initial_cap']} requested points")
    dump(out / "identity.json", digest_record)
    np.save(out / "init_indices.npy", indices)
    data["record_initial"], data["record_step"] = callbacks(data, run, eval_data, image)
    data["depth_source"] = "D40 baseline fused VGGT-1B optical-z prior in arbitrary SfM working units"
    config_keys = ("steps", "seed", "depth_lambda", "aniso_lambda", "densification_enabled")
    train(data, out, None, image, {**{key: values[key] for key in config_keys}, "audit_updates": True})
    (run / "fuse").mkdir()
    (run / "fuse" / "initial.npz").symlink_to(cloud / "initial.npz")
    (run / "export").mkdir()
    export_scene(run, run / "export", data, name=f"Truck D40 · {run.name}", subtitle=data["depth_source"])
    display_metadata(run / "export")


def perceptual_metric():
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    from torchvision.models import AlexNet_Weights

    cache = Path(torch.hub.get_dir()) / "checkpoints" / Path(AlexNet_Weights.DEFAULT.url).name
    if not cache.is_file():
        raise FileNotFoundError(f"LPIPS backbone is missing: {cache}")
    model = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).cuda().eval()
    return model.requires_grad_(False)


def reopen(run, eval_data, image, geometry):
    out = run / "train"
    registered = read(out / "identity.json")
    for file, sha in registered["inputs"].items():
        if digest(Path(file)) != sha:
            raise ValueError(f"Registered input changed: {file}")
    scene = read(run / "export" / "scene.json")
    if scene["units"] != "arbitrary" or scene["preferred_model"]["sh_degree"] != 3:
        raise ValueError("Expected exported Truck D40 arbitrary-unit SH3 scene")
    lpips = perceptual_metric()
    checkpoint = torch.load(out / "final.pt", map_location="cpu", weights_only=False)
    eval_folder = run / "evaluation"
    model = {key: value.cuda() for key, value in checkpoint["splats"].items()}
    evaluate(run, eval_data, image, model, "final", 3, perceptual=lpips)
    del model, checkpoint
    normalization = scene["world_from_normalized"]
    model = load_export(run / "export" / scene["preferred_model"]["path"], normalization["center"],
                        normalization["work_units_per_normalized_unit"])
    if len(model["means"]) != scene["gaussian_count"]:
        raise ValueError("Independent full-SH PLY point count differs from scene.json")
    evaluate(run, eval_data, image, model, "ply", 3, reference=eval_folder / "final", perceptual=lpips)
    write_distribution(out, "final", model, eval_data["meters_per_unit"])
    rendered_geometry(run, eval_data, model, geometry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("train", "reopen"))
    for key in ("run", "prepared", "fusion", "geometry"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    matrix = read(HERE / "matrix.json")
    arms = matrix.pop("arms")
    values = dict(matrix, **arms[args.run.name])
    baseline = args.fusion / "baseline"
    cloud = args.fusion / (args.run.name if args.run.name in FUSION_ARMS else "baseline")
    cv2.setNumThreads(1)
    data, image, _, _, indices = inputs(args.prepared, baseline, values["train_width"], values["initial_cap"],
                                      initial_path=cloud / "initial.npz", nested_sampling_seed=values["seed"])
    eval_data = evaluation_data(data, values["eval_width"])
    if args.operation == "train":
        init_and_train(args.run, args.prepared, baseline, cloud, args.geometry, values, data, eval_data, image, indices)
    else:
        reopen(args.run, eval_data, image, args.geometry)
