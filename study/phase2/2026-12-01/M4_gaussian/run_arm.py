"""Train and evaluate one full-scale Truck D Gaussian run."""

import argparse
import hashlib
from importlib import import_module
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from recon.gaussian.render import render
from recon.gaussian.train import train
from recon.geometry.transforms import resize_K
from recon.io.common import digest, dump
from recon.io.export import export_scene
from scripts.reproduction.fit_scene import load_export
from scripts.truck.appearance import checkpoints, evaluate, inputs, read, table
from scripts.truck.display_metadata import update as display_metadata


perceptual_metric = import_module("study.sprints.2026-12-01.experiments.day5_gaussian.run_arm").perceptual_metric


def train_arm(run, matrix, arm, seed):
    baseline = Path(matrix["baseline"])
    cloud = Path(matrix["support3"]) if arm == "G2" else baseline
    data, image, _, _, indices = inputs(Path(matrix["prepared"]), baseline, matrix["width"], matrix["initial_cap"],
                                       initial_path=cloud / "initial.npz")
    train_ids = data["frame_ids"][data["train_indices"]].tolist()
    dev_ids = data["frame_ids"][data["test_indices"]].tolist()
    if len(indices) != 40000 or len(train_ids) != 220 or len(dev_ids) != 31:
        raise ValueError("The initializer or D split differs from the formal matrix")
    out = run / "train"
    out.mkdir()
    np.save(out / "init_indices.npy", indices)
    data["depth_source"] = f"{matrix['candidate']} VGGT-1B fixed support-2 optical-z prior in arbitrary SfM work units"
    settings = dict(steps=15000, seed=seed, scale_densification=True, depth_lambda=0.0 if arm == "G1" else 0.1,
                    aniso_lambda=0.1, audit_updates=True)
    identity = dict(run=run.name, arm=arm, seed=seed, settings=settings, initial_sampling_seed=42,
                    initial_cloud=str(cloud / "initial.npz"), initial_sha256=digest(cloud / "initial.npz"),
                    initial_indices_sha256=digest(out / "init_indices.npy"), initial_points=len(indices),
                    depth_cache=str(baseline / "cache"), prepared=matrix["prepared"], train_ids=train_ids, dev_ids=dev_ids,
                    registered_matrix_sha256=digest(run.parent / "frozen.json"), git=matrix["git"],
                    normalization=dict(center=data["center"], work_units_per_normalized_unit=data["meters_per_unit"],
                                       scene_scale=data["scene_scale"]))
    dump(out / "identity.json", identity)

    def record_initial(splats, plan):
        fields = {key: hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest()
                  for key, value in sorted(splats.items())}
        dump(out / "initial_model.json", dict(parameter_sha256=fields, plan=plan))

    data["record_initial"] = record_initial
    data["record_step"] = checkpoints(out, {2000, 4000}, 250)
    train(data, out, None, image, settings)
    (run / "fuse").mkdir()
    (run / "fuse/initial.npz").symlink_to(cloud / "initial.npz")


def export_arm(run, matrix):
    identity = read(run / "train/identity.json")
    prepared = Path(matrix["prepared"])
    manifest = read(prepared / "manifest.json")
    split = read(prepared / "selection.json")
    with np.load(prepared / "cameras.npz", allow_pickle=False) as cameras:
        data = dict(manifest=manifest, frame_ids=cameras["frame_ids"], timestamp_ns=cameras["timestamp_ns"],
                    c2w_m=cameras["c2w"], K_native=cameras["K"], train_indices=np.array(split["train_indices"]),
                    arbitrary_scale=True, center=identity["normalization"]["center"],
                    meters_per_unit=identity["normalization"]["work_units_per_normalized_unit"])
    out = run / "export"
    out.mkdir()
    export_scene(run, out, data, name=f"Truck D · {run.name}", subtitle=f"{matrix['candidate']} · 15,000 updates")
    display_metadata(out)


def evaluation_data(run, matrix):
    export = run / "export"
    scene = read(export / "scene.json")
    prepared = Path(matrix["prepared"])
    manifest = read(prepared / "manifest.json")
    split = read(prepared / "selection.json")
    norm = scene["world_from_normalized"]
    radius = norm["work_units_per_normalized_unit"]
    with np.load(export / scene["cameras"], allow_pickle=False) as cameras:
        ids, poses, K_native = cameras["frame_ids"], cameras["c2w"], cameras["K"]
        native_w, native_h = cameras["resolution"]
        with np.load(prepared / "cameras.npz", allow_pickle=False) as fixed:
            for key in ("frame_ids", "c2w", "K", "resolution", "timestamp_ns"):
                np.testing.assert_array_equal(cameras[key], fixed[key])
    width = matrix["width"]
    height = round(width * native_h / native_w)
    K = resize_K(K_native, width, height, native_w, native_h)
    K[:, :2, 2] += .5
    normalized = poses.copy()
    normalized[:, :3, 3] = (poses[:, :3, 3] - norm["center"]) / radius
    data = dict(width=width, height=height, meters_per_unit=radius, frame_ids=ids,
                test_indices=np.array(split["test_indices"]),
                c2w=torch.as_tensor(normalized, dtype=torch.float32, device="cuda"),
                K=torch.as_tensor(K, dtype=torch.float32, device="cuda"))
    rgb_paths = {row["frame_id"]: prepared / row["path"] for row in manifest["frames"]}

    def image(fid, w, h):
        rgb = cv2.imread(str(rgb_paths[fid]))
        if rgb is None:
            raise FileNotFoundError(rgb_paths[fid])
        return cv2.cvtColor(cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

    return data, image, scene


@torch.inference_mode()
def depth_geometry(run, eval_data, splats, reference):
    metadata = read(reference / "geometry.json")
    meters_per_normalized = eval_data["meters_per_unit"] * metadata["meters_per_work_unit"]
    width, height = eval_data["width"], eval_data["height"]
    if [width, height] != metadata["resolution"]:
        raise ValueError("Fixed laser and RGB evaluation grids differ")
    with np.load(reference / "fixed-laser-depth.npz", allow_pickle=False) as saved:
        ids = eval_data["frame_ids"][eval_data["test_indices"]]
        np.testing.assert_array_equal(saved["frame_ids"], ids)
        depths = saved["optical_z_m"]
    rows = []
    for index, fid, gt in zip(eval_data["test_indices"], ids, depths):
        valid = np.isfinite(gt)
        pred, alpha, _ = render(splats, eval_data["c2w"][index:index+1], eval_data["K"][index:index+1],
                                width, height, degree=3, depth=True)
        z_m = pred[0, ..., 3].cpu().numpy() * meters_per_normalized
        alpha = alpha[0, ..., 0].cpu().numpy()
        covered = valid & np.isfinite(z_m) & (z_m > 0) & (alpha >= metadata["alpha_threshold"])
        err = np.abs(z_m[covered] - gt[covered])
        rows.append(dict(frame_id=int(fid), laser_pixels=int(valid.sum()), covered_pixels=int(covered.sum()),
                         hits_5cm=int(np.count_nonzero(err < .05)), hits_10cm=int(np.count_nonzero(err < .10)),
                         median_abs_err_m=float(np.median(err)) if err.size else None,
                         p90_abs_err_m=float(np.percentile(err, 90)) if err.size else None))
    table(run / "evaluation/geometry.csv", rows)


def evaluate_arm(run, matrix, mode):
    data, image, scene = evaluation_data(run, matrix)
    norm = scene["world_from_normalized"]
    model_info = scene["preferred_model"]
    if scene["units"] != "arbitrary" or model_info["sh_degree"] != 3 or not model_info["full_sh"]:
        raise ValueError("Invalid full SH3 export")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if mode == "checkpoint":
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            checkpoint = torch.load(run / "train/final.pt", map_location="cpu", weights_only=True)
        model = {key: value.cuda() for key, value in checkpoint["splats"].items()}
        del checkpoint
        label, comparison = "final", None
    else:
        model = load_export(run / "export" / model_info["path"], norm["center"], norm["work_units_per_normalized_unit"])
        label, comparison = "ply", run / "evaluation/final"
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    if len(model["means"]) != scene["gaussian_count"] or not all(torch.isfinite(x).all().item() for x in model.values()):
        raise ValueError("The loaded model count or finite-value check failed")
    evaluate(run, data, image, model, label, 3, reference=comparison, perceptual=perceptual_metric())
    if mode == "reopen":
        depth_geometry(run, data, model, Path(matrix["reference"]))
    torch.cuda.synchronize()
    dump(run / "evaluation" / label / "cost.json", dict(load_seconds=loaded-start,
         validation_and_evaluation_seconds=time.perf_counter()-loaded,
         peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
         peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
         model_bytes=(run / "export" / model_info["path"]).stat().st_size if mode == "reopen" else
         (run / "train/final.pt").stat().st_size))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "export", "checkpoint", "reopen"))
    parser.add_argument("run", type=Path)
    parser.add_argument("arm", choices=("G0", "G1", "G2"))
    parser.add_argument("seed", type=int, choices=(42, 43))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    frozen = read(args.run.parent / "frozen.json")
    if args.stage == "train":
        train_arm(args.run, frozen, args.arm, args.seed)
    elif args.stage == "export":
        export_arm(args.run, frozen)
    else:
        evaluate_arm(args.run, frozen, args.stage)
