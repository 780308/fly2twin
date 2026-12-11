"""Score frozen cameras, with identical RGB domains and common depth/normal support."""

import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
from torchmetrics.functional.image import structural_similarity_index_measure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from recon.io.common import dump
from scripts.phase9.visual.input_data import Survey, backproject, digest
from scripts.phase9.visual.render_views import evaluation_ids


ARMS = ("T0", "T1", "T2")


def write_rows(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def depth_stats(diff):
    if not len(diff):
        return dict(n=0, mae_m=None, p50_m=None, p90_m=None, rmse_m=None)
    p50, p90 = np.percentile(abs(diff), [50, 90])
    return dict(n=len(diff), mae_m=float(np.mean(abs(diff))), p50_m=float(p50),
                p90_m=float(p90), rmse_m=float(np.sqrt(np.mean(np.square(diff)))))


def normals(depth, mask, rays, max_jump):
    cloud = rays * depth[..., None]
    dx = cloud[1:-1, 2:] - cloud[1:-1, :-2]
    dy = cloud[2:, 1:-1] - cloud[:-2, 1:-1]
    center = depth[1:-1, 1:-1]
    good = mask[1:-1, 1:-1].copy()
    for near, valid in ((depth[1:-1, 2:], mask[1:-1, 2:]), (depth[1:-1, :-2], mask[1:-1, :-2]),
                        (depth[2:, 1:-1], mask[2:, 1:-1]), (depth[:-2, 1:-1], mask[:-2, 1:-1])):
        good &= valid & (abs(near - center) <= max_jump)
    unit = np.cross(dx, dy)
    length = np.linalg.norm(unit, axis=-1)
    good &= length > 1e-10
    unit /= np.maximum(length[..., None], 1e-10)
    return unit, good


def rgb_stats(predictions, target, lpips):
    images = np.ascontiguousarray(np.stack(predictions).transpose(0, 3, 1, 2))
    targets = np.ascontiguousarray(np.repeat(target[None], len(predictions), axis=0).transpose(0, 3, 1, 2))
    pred, truth = torch.from_numpy(images), torch.from_numpy(targets)
    mse = (pred - truth).square().mean(dim=(1, 2, 3)).numpy()
    ssim = structural_similarity_index_measure(pred, truth, data_range=1., reduction="none").numpy()
    scores = dict(psnr_db=-10. * np.log10(np.maximum(mse, 1e-12)), ssim=ssim)
    lpips_values = []
    for index in range(len(predictions)):
        lpips_values.append(float(lpips(pred[index:index+1], truth[index:index+1])))
        lpips.reset()
    scores["lpips_alex"] = lpips_values
    return scores


def depth_image(z, mask):
    value = np.rint(np.clip((z - .5) / (6. - .5), 0, 1) * 255).astype("u1")
    rgb = cv2.cvtColor(cv2.applyColorMap(value, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    rgb[~mask] = 0
    return rgb


def board(path, arrays, labels):
    panels = np.concatenate(arrays, axis=1)
    board = Image.new("RGB", (panels.shape[1], panels.shape[0] + 25), "#181c21")
    board.paste(Image.fromarray(panels), (0, 25))
    draw = ImageDraw.Draw(board)
    for col, label in enumerate(labels):
        draw.text((col * arrays[0].shape[1] + 8, 7), label, fill="white")
    board.save(path, quality=89)


def run(survey_path, render_paths, output, config, models):
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    start = time.perf_counter()
    survey = Survey(survey_path, config)
    output.mkdir(parents=True)
    gallery = output / "frames"
    gallery.mkdir()
    profile = config["formal"]
    width, height = profile["width"], profile["height"]
    ray_grid = backproject(width, height, survey.intrinsics(width, height)).astype("f4")
    ordinals = config["witness_holdout_ordinals"]
    example_ids = set(survey.holdout[ordinals]) | set(survey.train[config["witness_training_ordinals"]])
    metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).eval()
    metric.requires_grad_(False)
    rows = []
    errors = {arm: {"common": [], "own": [], "normals": []} for arm in ARMS}
    roi = config["local_roi"]
    ys, xs = slice(roi[1], roi[3]), slice(roi[0], roi[2])

    @torch.inference_mode()
    def measure(predictions, truth):
        return rgb_stats(predictions, truth, metric), rgb_stats([im[ys, xs] for im in predictions], truth[ys, xs], metric)

    def load_renders(index):
        renders = []
        for path in render_paths:
            with np.load(path / f"{index:03d}.npz", allow_pickle=False) as data:
                renders.append(tuple(data[key] for key in ("rgb", "depth", "alpha")))
        return zip(*renders)

    def preview(index, truth, gt_z, gt_valid, rgbs, depths, support):
        labels = ("Ground truth", "T0 TSDF", "T1 3DGS RGB", "T2 3DGS RGB-D")
        imgs = [np.rint(im * 255).astype("u1") for im in (truth, *rgbs)]
        board(gallery / f"{index:03d}_rgb.webp", imgs, labels)
        board(gallery / f"{index:03d}_roi.webp", [cv2.resize(im[ys, xs], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
                                                 for im in imgs], labels)
        board(gallery / f"{index:03d}_depth.webp", [depth_image(gt_z, gt_valid)] +
              [depth_image(z, valid) for z, valid in zip(depths, support)], labels)

    for index in evaluation_ids(survey):
        truth = survey.rgb(index, width, height).astype(np.float32) / 255
        gt_z, gt_valid = survey.registered_depth(index, width, height)
        rgbs, depths, alphas = load_renders(index)
        support = [(a >= config["prediction_alpha_min"]) & (z > 0) for z, a in zip(depths, alphas)]
        if index in example_ids:
            preview(index, truth, gt_z, gt_valid, rgbs, depths, support)
        if index not in survey.holdout_set:
            continue
        common = gt_valid & np.logical_and.reduce(support)
        rgb_full, rgb_roi = measure(rgbs, truth)
        jump = config["normal_stencil_max_depth_jump_m"]
        gt_n, gt_n_valid = normals(gt_z, gt_valid, ray_grid, jump)
        n_results = [normals(z, valid, ray_grid, jump) for z, valid in zip(depths, support)]
        common_n = gt_n_valid & np.logical_and.reduce([valid for _, valid in n_results])
        for local, (arm, z, valid, (n, _)) in enumerate(zip(ARMS, depths, support, n_results)):
            own_delta = z[gt_valid & valid] - gt_z[gt_valid & valid]
            common_delta = z[common] - gt_z[common]
            dot = (gt_n[common_n] * n[common_n]).sum(axis=-1)
            angle = np.rad2deg(np.arccos(np.clip(dot, -1, 1)))
            errors[arm]["common"].append(common_delta)
            errors[arm]["own"].append(own_delta)
            errors[arm]["normals"].append(angle)
            row = dict(frame_id=int(index), arm=arm, rgb_pixels=width*height, rgb_roi_pixels=truth[ys, xs, 0].size,
                       depth_measured_pixels=int(gt_valid.sum()), depth_common_pixels=int(common.sum()),
                       gaussian_or_mesh_rgb_supported_pixels=int(valid.sum()),
                       depth_own_pixels=len(own_delta), normal_common_pixels=len(angle), source_rgb=survey.rows[index]["rgb"])
            row.update({name: float(values[local]) for name, values in rgb_full.items()})
            row.update({f"roi_{name}": float(values[local]) for name, values in rgb_roi.items()})
            row.update({f"depth_common_{key}": val for key, val in depth_stats(common_delta).items() if key != "n"})
            row.update({f"depth_own_{key}": val for key, val in depth_stats(own_delta).items() if key != "n"})
            row["normal_common_p50_deg"] = float(np.median(angle)) if len(angle) else None
            rows.append(row)

    source_hub = Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth"
    summary = []
    witnesses = {int(index): "持出" for index in survey.holdout[ordinals]}
    witnesses.update({int(index): "训练" for index in survey.train[config["witness_training_ordinals"]]})
    for arm, model in zip(ARMS, models):
        group = [row for row in rows if row["arm"] == arm]
        worst = min(group, key=lambda row: row["psnr_db"])["frame_id"]
        if not (gallery / f"{worst:03d}_rgb.webp").exists():
            truth = survey.rgb(worst, width, height).astype("f4") / 255
            gt_z, gt_valid = survey.registered_depth(worst, width, height)
            rgbs, depths, alphas = load_renders(worst)
            support = [(a >= config["prediction_alpha_min"]) & (z > 0) for z, a in zip(depths, alphas)]
            preview(worst, truth, gt_z, gt_valid, rgbs, depths, support)
        witnesses[worst] = f"{witnesses.get(worst, '持出')} · {arm} 最低 PSNR"
        p = {key: np.concatenate(values) for key, values in errors[arm].items()}
        measured = sum(row["depth_measured_pixels"] for row in group)
        result = dict(arm=arm, heldout_frames=len(group), rgb_pixels_per_frame=width*height,
                      **{f"{key}_mean": float(np.mean([row[key] for row in group]))
                         for key in ("psnr_db", "ssim", "lpips_alex", "roi_psnr_db", "roi_ssim", "roi_lpips_alex")})
        result.update(depth_measured_pixels=measured, depth_common_coverage=len(p["common"])/measured,
                      depth_own_coverage=len(p["own"])/measured,
                      **{f"depth_common_{key}": value for key, value in depth_stats(p["common"]).items()},
                      **{f"depth_own_{key}": value for key, value in depth_stats(p["own"]).items()},
                      normal_common_n=len(p["normals"]),
                      normal_common_p50_deg=float(np.median(p["normals"])),
                      normal_common_p90_deg=float(np.percentile(p["normals"], 90)),
                      normal_common_mean_cosine=float(np.mean(np.cos(np.deg2rad(p["normals"])))),
                      worst_psnr_frame=worst, asset_bytes=model.stat().st_size)
        if arm == "T0":
            result.update(gaussians=None, triangles=601282, train_seconds=None, peak_allocated_gib=None,
                          peak_reserved_gib=None)
        else:
            stats = json.loads((model.parent.parent / "train/train_stats.json").read_text())
            result.update(gaussians=stats["final_gaussians"], triangles=None, **{key: stats[key] for key in
                          ("train_seconds", "peak_allocated_gib", "peak_reserved_gib")})
        summary.append(result)

    write_rows(output / "metrics.csv", summary)
    write_rows(output / "heldout_per_frame.csv", rows)
    dump(output / "evaluation.json", {
        "heldout": survey.holdout.tolist(), "training_witnesses": survey.train[config["witness_training_ordinals"]].tolist(),
        "resolution": [width, height], "roi_xyxy": roi, "alpha_min": config["prediction_alpha_min"],
        "rgb_domain": "All pixels with black background for unrendered pixels; same sRGB reference and no color alignment",
        "ssim": "TorchMetrics 1.7.4 Gaussian-window SSIM, data_range=1",
        "lpips_alex_weights_sha256": digest(source_hub),
        "lpips_alex_learned_weights_sha256": digest(Path(__import__("torchmetrics").__file__).parent / "functional/image/lpips_models/alex.pth"),
        "depth": "PNG / 5000 optical z, transformed to RGB pose using the independent depth and RGB mocap timestamps",
        "common_depth_support": "All three predictions observed and finite positive depth, and valid Kinect measured depth",
        "normals": "Optical-z backprojection with centred 5-pixel finite differences, common validity and same 9 cm max jump on each surface; angle to measured oriented stencil normals",
        "depth_aggregation": "Pixel-pooled and per-frame stats both retained",
        "frames_for_preview": witnesses,
        "elapsed_seconds": time.perf_counter()-start,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--renders", nargs=3, type=Path, required=True)
    parser.add_argument("--models", nargs=3, type=Path, required=True)
    args = parser.parse_args()
    run(args.survey, args.renders, args.output, json.loads(args.config.read_text()), args.models)
