"""Measure T0, T2 and T3 across two fixed lists of Freiburg1 Room cameras."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
import torch
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from recon.io.common import dump
from scripts.phase9.t3.render_holdouts import ExtraHoldout, read_json
from scripts.phase9.visual.geometry import distributions
from scripts.phase9.visual.input_data import Survey, backproject, digest
from scripts.phase9.visual.score import board, depth_image, depth_stats, normals, rgb_stats, write_rows


ARMS = ("T0", "T2", "T3")
GEOMETRY_STRIDE = 6
RGB_KEYS = ("psnr_db", "ssim", "lpips_alex")
DEPTH_KEYS = ("depth_common", "depth_pair", "depth_own")
GEO_KEYS = ("pred_to_raw", "raw_to_pred", "pred_to_tsdf")


def require_render_lists(render_paths, history, surveys, K, shape):
    for arm, path in zip(ARMS, render_paths, strict=True):
        signed = read_json(path / "render_receipt.json")
        if (signed["arm"] != arm or signed["resolution"] != shape
                or not np.array_equal(signed["camera_K"], K)
                or signed["extra_camera_sha256"] != digest(surveys["extra"].path / "survey.npz")
                or signed["frames"]["extra"] != surveys["extra"].holdout.tolist()):
            raise ValueError(f"Incorrect extra render contract for {arm}")
        if arm == "T3" and (signed["legacy_camera_sha256"] != digest(surveys["legacy"].path / "survey.npz")
                             or signed["frames"]["legacy"] != surveys["legacy"].holdout.tolist()):
            raise ValueError("Incorrect legacy T3 render contract")
    for arm, path in zip(ARMS[:2], history, strict=True):
        signed = read_json(path / "render_receipt.json")
        if (signed["arm"] != arm or signed["resolution"] != shape
                or not np.array_equal(signed["camera_K"], K)
                or not set(surveys["legacy"].holdout).issubset(signed["frames"])):
            raise ValueError(f"Incorrect legacy render contract for {arm}")


def data_for_frame(paths, index, width, height):
    outputs = []
    for path in paths:
        with np.load(path / f"{index:03d}.npz", allow_pickle=False) as data:
            rgb, depth, alpha = (data[k] for k in ("rgb", "depth", "alpha"))
        if (rgb.shape != (height, width, 3) or depth.shape != (height, width) or alpha.shape != depth.shape
                or not all(np.isfinite(value).all() for value in (rgb, depth, alpha))):
            raise ValueError(f"Invalid rendered frame {path}/{index}")
        outputs.append((rgb, depth, alpha))
    return tuple(zip(*outputs, strict=True))


def geometry_samples(scene, pose, rays, gt_z, depths, common):
    stride = np.s_[::GEOMETRY_STRIDE, ::GEOMETRY_STRIDE]
    sample = common[stride]
    origin = pose[:3, 3].astype("f4")
    world_rays = rays[stride][sample] @ pose[:3, :3].astype("f4").T
    raw = origin + world_rays * gt_z[stride][sample, None]
    raw_tree = cKDTree(raw)
    batches = []
    for depth in depths:
        predicted = origin + world_rays * depth[stride][sample, None]
        if len(predicted) == 0:
            batches.append(dict.fromkeys(GEO_KEYS, np.empty(0)))
            continue
        pred_tree = cKDTree(predicted)
        batches.append(dict(zip(GEO_KEYS, (raw_tree.query(predicted, workers=1)[0],
                                           pred_tree.query(raw, workers=1)[0],
                                           scene.compute_distance(o3d.core.Tensor(predicted), nthreads=2).numpy()), strict=True)))
    return batches


def preview(gallery, index, truth, rgb, gt_z, gt_valid, depths, support, common, roi):
    labels = ("Kinect", "T0 TSDF", "T2 RGB-D 3DGS", "T3 metric depth 3DGS")
    imgs = [np.rint(im * 255).astype("u1") for im in (truth, *rgb)]
    board(gallery / f"{index:03d}_rgb.webp", imgs, labels)
    x0, y0, x1, y1 = roi
    crops = [cv2.resize(im[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST) for im in imgs]
    board(gallery / f"{index:03d}_roi.webp", crops, labels)
    board(gallery / f"{index:03d}_depth.webp", [depth_image(gt_z, gt_valid)] +
          [depth_image(z, valid) for z, valid in zip(depths, support, strict=True)], labels)
    error_images = []
    for depth in depths:
        mapped = np.rint(np.clip(abs(depth-gt_z)/.30, 0, 1)*255).astype("u1")
        error = cv2.cvtColor(cv2.applyColorMap(mapped, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        error[~common] = 0
        error_images.append(error)
    board(gallery / f"{index:03d}_error.webp", [depth_image(gt_z, common), *error_images],
          ("Common Kinect coverage", "T0 |z error|", "T2 |z error|", "T3 |z error|"))


def merged_metrics(row, arrays):
    for key, samples in arrays.items():
        if key in DEPTH_KEYS:
            stats = depth_stats(samples)
        elif key in GEO_KEYS:
            stats = distributions(samples)
        else:
            stats = dict(n=len(samples), p50_deg=None, p90_deg=None)
            if len(samples):
                stats["p50_deg"], stats["p90_deg"] = map(float, np.percentile(samples, [50, 90]))
        row.update({f"{key}_{stat}": value for stat, value in stats.items()})
    row["depth_own_coverage"] = row["depth_own_n"] / row["depth_measured_pixels"]
    row["depth_common_coverage"] = row["depth_common_n"] / row["depth_measured_pixels"]
    return row


def grouped(rows, samples):
    first = rows[0]
    result = dict(split=first["split"], block=first["block"], arm=first["arm"], frames=len(rows),
                  first_rgb_s=first["rgb_s"], last_rgb_s=rows[-1]["rgb_s"],
                  rgb_pixels_per_frame=first["rgb_pixels_per_frame"],
                  depth_measured_pixels=sum(row["depth_measured_pixels"] for row in rows),
                  worst_psnr_frame=min(rows, key=lambda row: row["psnr_db"])["frame_id"],
                  worst_depth_p90_frame=max(rows, key=lambda row: row["depth_common_p90_m"] or -1)["frame_id"],
                  **{key: float(np.mean([row[key] for row in rows])) for key in RGB_KEYS})
    return merged_metrics(result, {key: np.concatenate(values) for key, values in samples.items()})


def paired(a, b):
    return dict(common_p50_improvement_fraction=1.-b["depth_common_p50_m"]/a["depth_common_p50_m"],
                own_depth_coverage_drop=a["depth_own_coverage"]-b["depth_own_coverage"],
                common_p90_increase_m=b["depth_common_p90_m"]-a["depth_common_p90_m"],
                rgb_psnr_decrease_db=a["psnr_db"]-b["psnr_db"],
                lpips_alex_increase=b["lpips_alex"]-a["lpips_alex"],
                pair_p50_improvement_fraction=1.-b["depth_pair_p50_m"]/a["depth_pair_p50_m"],
                pair_p90_increase_m=b["depth_pair_p90_m"]-a["depth_pair_p90_m"])


@torch.inference_mode()
def run(survey_path, frozen, output, base_path, protocol_path, renders, history):
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    start = perf_counter()
    config, protocol = read_json(base_path), read_json(protocol_path)
    if digest(base_path) != protocol["training"]["base_protocol_sha256"]:
        raise ValueError("Historical evaluation protocol differs")
    old = Survey(survey_path, config)
    surveys = {"extra": ExtraHoldout(old, frozen, protocol_path), "legacy": old}
    width, height = (config["formal"][name] for name in ("width", "height"))
    K = old.intrinsics(width, height)
    rays = backproject(width, height, K).astype("f4")
    mesh_path = survey_path / "registered_rgbd_tsdf.ply"
    if digest(mesh_path) != config["frozen_survey_sha256"][mesh_path.name]:
        raise ValueError("Wrong historical TSDF reference")
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(o3d.io.read_triangle_mesh(str(mesh_path))))
    require_render_lists(renders, history, surveys, K, [width, height])
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).eval()
    output.mkdir(parents=True)
    all_rows, summary, block_rows, deltas, frame_deltas = [], [], [], [], []
    block_edges = {}
    raw_hashes = []
    for split, survey in surveys.items():
        paths = [path / "extra" for path in renders] if split == "extra" else [*history, renders[-1] / "legacy"]
        gallery = output / "frames" / split
        gallery.mkdir(parents=True)
        timestamps = np.array([float(survey.rows[i]["rgb_s"]) for i in survey.holdout])
        edges = np.linspace(timestamps[0], timestamps[-1], protocol["evaluation"]["time_blocks"]+1)
        blocks = np.searchsorted(edges[1:-1], timestamps, side="right") + 1
        block_edges[split] = edges.tolist()
        groups = defaultdict(list)
        for index, timestamp, block in zip(survey.holdout, timestamps, blocks, strict=True):
            src = survey.rows[index]
            raw_hashes.extend((digest(survey.root / src[key]), src[key]) for key in ("rgb", "depth"))
            truth = survey.rgb(index, width, height).astype("f4") / 255
            gt_z, gt_valid = survey.registered_depth(index, width, height)
            rgb, depths, alphas = data_for_frame(paths, index, width, height)
            support = [(a >= config["prediction_alpha_min"]) & (z > 0) for z, a in zip(depths, alphas, strict=True)]
            common = gt_valid & np.logical_and.reduce(support)
            pair = gt_valid & support[1] & support[2]
            scores = rgb_stats(rgb, truth, lpips)
            jump = config["normal_stencil_max_depth_jump_m"]
            gt_normal, gt_normal_valid = normals(gt_z, gt_valid, rays, jump)
            candidates = [normals(z, valid, rays, jump) for z, valid in zip(depths, support, strict=True)]
            normal_common = gt_normal_valid & np.logical_and.reduce([valid for _, valid in candidates])
            geo = geometry_samples(scene, survey.rgb_poses[index], rays, gt_z, depths, common)
            frame_rows = []
            for n, arm in enumerate(ARMS):
                z = depths[n]
                own = gt_valid & support[n]
                dot = np.sum(gt_normal[normal_common] * candidates[n][0][normal_common], axis=-1)
                normal = np.rad2deg(np.arccos(np.clip(dot, -1, 1)))
                arrays = dict(depth_common=z[common]-gt_z[common], depth_own=z[own]-gt_z[own],
                              depth_pair=z[pair]-gt_z[pair] if arm != "T0" else np.empty(0),
                              normal_common=normal, **geo[n])
                row = dict(split=split, block=int(block), frame_id=int(index), rgb_s=float(timestamp), arm=arm,
                           rgb_pixels_per_frame=width*height, depth_measured_pixels=int(gt_valid.sum()),
                           source_rgb=src["rgb"], source_depth=src["depth"],
                           **{key: float(vals[n]) for key, vals in scores.items()})
                merged_metrics(row, arrays)
                all_rows.append(row)
                frame_rows.append(row)
                groups[arm].append((row, arrays))
            frame_deltas.append(dict(split=split, block=int(block), frame_id=int(index), rgb_s=float(timestamp),
                                     **paired(*frame_rows[1:])))
            preview(gallery, index, truth, rgb, gt_z, gt_valid, depths, support, common, config["local_roi"])

        for target, block in [(summary, 0)] + [(block_rows, block) for block in sorted(set(blocks))]:
            group_summary = []
            for arm in ARMS:
                selected = [(row, samples) for row, samples in groups[arm] if not block or row["block"] == block]
                rows = [row for row, _ in selected]
                parts = {key: [sample[key] for _, sample in selected] for key in selected[0][1]}
                result = grouped(rows, parts)
                result["block"] = int(block)
                target.append(result)
                group_summary.append(result)
            deltas.append(dict(split=split, block=int(block), frames=group_summary[0]["frames"],
                               **paired(*group_summary[1:])))
        print(f"{split}: scored {len(survey.holdout)} fixed cameras", flush=True)

    threshold = protocol["evaluation"]["primary_quality_gates_relative_to_t2"]
    primary = deltas[0]
    gates = {}
    for key, limit in threshold.items():
        direction, metric = key.split("_", 1)
        actual = primary[metric]
        bounds_ok = actual >= limit if direction == "minimum" else actual <= limit
        gates[key] = dict(value=actual, threshold=limit, pass_gate=bounds_ok)
    candidate = "T3" if all(g["pass_gate"] for g in gates.values()) else "T2"
    worst_psnr_delta = max((row for row in frame_deltas if row["split"] == "extra"),
                           key=lambda row: row["rgb_psnr_decrease_db"])["frame_id"]
    for name, rows in (("metrics.csv", summary), ("time_blocks.csv", block_rows), ("per_frame.csv", all_rows),
                       ("paired_deltas.csv", deltas), ("paired_per_frame.csv", frame_deltas)):
        write_rows(output / name, rows)
    with (output / "raw_inputs.sha256").open("x") as stream:
        for sha, path in raw_hashes:
            stream.write(f"{sha}  {path}\n")
    packages = Path(__import__("torchmetrics").__file__).parent
    dump(output / "evaluation.json", {
        "plate_resolution": [width, height], "intrinsics": K.tolist(), "stencil_depth_jump_m": jump,
        "prediction_alpha_min": config["prediction_alpha_min"], "measured_depth_range_m": config["depth_range_m"],
        "new_holdout_ids": surveys["extra"].holdout.tolist(), "legacy_holdout_ids": old.holdout.tolist(),
        "common_depth_support": "Registered Kinect mask intersected with finite positive optical z and alpha >= 0.6 from all three arms",
        "pair_depth_support": "Registered Kinect mask intersected with T2 and T3 support; supplemental",
        "own_coverage": "Arm's valid predictions on Kinect mask / registered valid Kinect pixels",
        "rgb_domain": "Full 320x240 sRGB image including black rendered background, no color or test alignment",
        "rgb_aggregation": "Arithmetic mean of per-frame RGB metrics", "depth_aggregation": "Pixel pooled",
        "camera_convention": "Metric world and unchanged RGB camera-to-world; OpenCV +z optical depth, raw depth / 5000, registered using separate timestamps",
        "time_blocks": "Five equal-duration windows over selected RGB timestamps, left-closed/right-open except final endpoint",
        "time_block_edges_rgb_s": block_edges,
        "geometry": "Common-mask visible points, per-frame two nearest neighbour directions against registered Kinect and nearest exact TSDF surface, view-conditioned",
        "geometry_stride_pixels": GEOMETRY_STRIDE,
        "protocol_sha256": digest(protocol_path), "base_protocol_sha256": digest(base_path),
        "tsdf_sha256": digest(mesh_path), "raw_inputs_manifest_sha256": digest(output / "raw_inputs.sha256"),
        "lpips_alex_weights_sha256": digest(Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth"),
        "lpips_alex_learned_weights_sha256": digest(packages / "functional/image/lpips_models/alex.pth"),
        "primary_gates": gates, "gaussian_motion_candidate": candidate,
        "worst_relative_psnr_extra_frame": worst_psnr_delta,
        "elapsed_seconds": perf_counter()-start,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("survey", "frozen", "output", "base", "protocol"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--renders", nargs=3, type=Path, required=True)
    parser.add_argument("--history", nargs=2, type=Path, required=True)
    args = parser.parse_args()
    run(args.survey, args.frozen, args.output, args.base, args.protocol, args.renders, args.history)
