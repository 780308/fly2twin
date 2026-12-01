"""Train/reopen a full-SH Fly2Twin Gaussian on the measured and admitted TUM room."""

import argparse
from collections import OrderedDict
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from recon.gaussian.render import render
from recon.gaussian.train import train
from recon.geometry.transforms import resize_K
from recon.io.export import export_scene
from recon.io.ply import read_ply


def run(survey, out):
    cfg = json.loads((survey / "survey.json").read_text())
    if cfg["metric_registration_gate"] != "PASS":
        raise RuntimeError("TUM held-out metric registration did not pass")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in nominated Fly2Twin environment")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    with (survey / "frames.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    root = Path(cfg["dataset_root"])
    samples = np.load(survey / "survey.npz")
    if out.exists():
        raise FileExistsError(out)
    fit_dir, init_dir, eval_dir, export_dir = (out / name for name in ("train", "fuse", "eval", "export"))
    for directory in (fit_dir, init_dir, eval_dir, export_dir):
        directory.mkdir(parents=True)
    measured = samples["points"]
    color = samples["colors"]
    rng = np.random.default_rng(42)
    selected = rng.choice(len(measured), min(len(measured), 60000), replace=False)
    initial, initial_colors = measured[selected], color[selected]
    np.savez(init_dir / "initial.npz", points=initial, colors=initial_colors)
    native_cam = np.repeat(samples["K"][None], len(rows), axis=0).astype(np.float32)
    width, height = 320, 240
    scaled_cam = np.array([resize_K(k, width, height, 640, 480) for k in native_cam]).astype(np.float32)
    c2w = samples["rgb_c2w"].astype(np.float32)
    train_ids, holdout_ids = samples["train"], samples["holdout"]
    cache = OrderedDict()

    def image(index, w, h):
        key = (index, w, h)
        if key not in cache:
            bgr = cv2.imread(str(root / rows[index]["rgb"]), cv2.IMREAD_COLOR)
            cache[key] = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            if len(cache) > 32:
                cache.popitem(last=False)
        return cache[key]

    def depth(index, w, h):
        item = cv2.imread(str(root / rows[index]["depth"]), cv2.IMREAD_UNCHANGED)
        z = cv2.resize(item, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 5000
        return z, (z >= .5) & (z <= 6)

    data = dict(frame_ids=np.arange(len(rows), dtype=np.int64),
                timestamp_ns=np.array([round(float(r["rgb_s"]) * 1e9) for r in rows], dtype=np.int64),
                c2w=torch.from_numpy(c2w).cuda(), c2w_m=c2w,
                K=torch.from_numpy(scaled_cam).cuda(), K_native=native_cam, train_indices=train_ids,
                test_indices=holdout_ids, manifest={"resolution": [640, 480], "world_up": [0, 0, 1]},
                width=width, height=height, group="m6_tum_registered_RGBD", camera_group="TUM Kinect and mocap",
                points=initial, colors=initial_colors, meters_per_unit=1., center=[0., 0., 0.],
                depth_source="measured TUM Kinect depth PNG / 5000", external_prior=depth,
                scene_scale=float(np.percentile(np.linalg.norm(c2w[train_ids, :3, 3], axis=1), 95)))
    settings = dict(steps=2000, exact_steps=True, scale_densification=False, sh_interval=500,
                    depth_lambda=.10, aniso_lambda=.10, seed=42, audit_updates=True, pose_opt=False)
    train(data, fit_dir, survey, image, settings)
    export_scene(out, export_dir, data, reference_drone=True,
                 name="TUM freiburg1 room", subtitle="Registered metric RGB-D and mocap")
    # Reopen the exact exported INRIA Gaussian, independently of the checkpoint.
    info = json.loads((export_dir / "scene.json").read_text())
    vertices = read_ply(export_dir / "gaussians.ply")
    if not isinstance(vertices, np.ndarray):
        raise ValueError("Unexpected Gaussian PLY reader payload")
    coeff = np.column_stack([vertices[f"f_rest_{i}"] for i in range(45)])
    rebuilt = {
        "means": np.column_stack([vertices[k] for k in ("x", "y", "z")]),
        "scales": np.column_stack([vertices[f"scale_{i}"] for i in range(3)]),
        "quats": np.column_stack([vertices[f"rot_{i}"] for i in range(4)]),
        "opacities": np.asarray(vertices["opacity"]).copy(),
        "sh0": np.column_stack([vertices[f"f_dc_{i}"] for i in range(3)])[:, None, :],
        "shN": coeff.reshape(-1, 3, 15).transpose(0, 2, 1).copy(),
    }
    splats = {k: torch.from_numpy(v).cuda() for k, v in rebuilt.items()}
    results = []
    images = []
    figures = set(np.linspace(0, len(holdout_ids) - 1, 5).astype(int).tolist())
    with torch.no_grad():
        for j, idx in enumerate(holdout_ids):
            gt = image(int(idx), width, height)
            d, valid = depth(int(idx), width, height)
            pred, alpha, _ = render(splats, data["c2w"][idx:idx + 1], data["K"][idx:idx + 1],
                                    width, height, degree=3, depth=True)
            array = pred[0].detach().cpu().numpy()
            rgb = np.clip(array[..., :3], 0, 1)
            dep = array[..., 3]
            support = valid & np.isfinite(dep) & (alpha[0, ..., 0].cpu().numpy() >= .6)
            err = abs(dep[support] - d[support])
            error_p50, error_p90 = np.percentile(err, [50, 90]).tolist() if len(err) else (None, None)
            mse = ((gt.astype(np.float32) / 255.0 - rgb) ** 2).mean()
            results.append(dict(frame_id=int(idx), psnr_db=float(-10 * np.log10(max(mse, 1e-12))),
                                measured_depth_pixels=int(valid.sum()), metric_paired_pixels=int(support.sum()),
                                depth_error_m_p50=error_p50, depth_error_m_p90=error_p90))
            if j in figures:
                images.append(np.hstack((gt, (rgb * 255).astype(np.uint8))))
    with (eval_dir / "heldout.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    cv2.imwrite(str(eval_dir / "reopened_holdout.jpg"), cv2.cvtColor(np.vstack(images), cv2.COLOR_RGB2BGR))
    summary = dict(metric_coordinate_reopen=info["world_from_normalized"], reopened_gaussians=len(vertices),
                   fixed_holdout_views=len(results), mean_psnr_db=float(np.mean([r["psnr_db"] for r in results])),
                   paired_depth_coverage=sum(r["metric_paired_pixels"] for r in results) /
                   sum(r["measured_depth_pixels"] for r in results),
                   heldout_depth_median_view_p50_m=float(np.median([r["depth_error_m_p50"] for r in results
                                                                  if r["depth_error_m_p50"] is not None])),
                   heldout_depth_median_view_p90_m=float(np.median([r["depth_error_m_p90"] for r in results
                                                                  if r["depth_error_m_p90"] is not None])))
    (eval_dir / "reopened.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.survey, args.out)
