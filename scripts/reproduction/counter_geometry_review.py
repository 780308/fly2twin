#!/usr/bin/env python3
"""Generate the Counter input and geometry checks without modifying either cloud."""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from recon_core import fusion
from scripts.reproduction import counter_geometry as counter


STRIDE = counter.DEPTH_STRIDE
ARMS = ("off", "on")


def load_cloud(path):
    with np.load(path, allow_pickle=False) as source:
        points, colors = source["points"], source["colors"]
    if points.dtype != np.float32 or colors.dtype != np.uint8 or points.shape != colors.shape:
        raise ValueError(f"Unexpected point cloud format at {path}")
    return points, colors


def original_depth(view):
    with np.load(view["depth"], allow_pickle=False) as source:
        return source["camera_z"][::STRIDE, ::STRIDE].copy(), source["alpha"][::STRIDE, ::STRIDE].copy()


def image_rgb(view):
    with Image.open(view["image"]) as picture:
        return np.asarray(picture.convert("RGB"))[::STRIDE, ::STRIDE]


def plot_input(run, views):
    train = [view for view in views if view["split"] == "train"]
    tests = [view for view in views if view["split"] == "test"]
    centers = counter.read_json(run / "input/trajectory.json")["all_registered"]
    full = np.array([row["center"] for row in centers])
    train_xyz, test_xyz = [np.stack([np.array(row["c2w"])[:3, 3] for row in group]) for group in (train, tests)]
    samples = [train[index] for index in (0, 19, 39, 59, 79)]
    fig, axes = plt.subplots(4, len(samples), figsize=(15, 9.7), height_ratios=[1.3, 1, 1, 1],
                             constrained_layout=True)
    for column, (first, second) in enumerate(((0, 1), (0, 2), (1, 2))):
        axis = axes[0, column]
        axis.plot(full[:, first], full[:, second], color="#999999", lw=0.7)
        axis.scatter(train_xyz[:, first], train_xyz[:, second], c=[row["window_id"] for row in train],
                     s=14, cmap="tab10", vmin=0, vmax=9, label="train")
        axis.scatter(test_xyz[:, first], test_xyz[:, second], color="#191919", s=10, marker="+", label="test")
        axis.set_aspect("equal")
        axis.set_xlabel("XYZ"[first])
        axis.set_ylabel("XYZ"[second])
        axis.set_title("Camera trajectory")
    axes[0, 0].legend(frameon=False, loc="lower left", fontsize=7)
    arc = np.array([row["trajectory_arc_scene_units"] for row in train])
    target = np.array([row["target_arc_scene_units"] for row in train])
    axes[0, 3].scatter(arc, arc - target, c=[row["window_id"] for row in train],
                       s=12, cmap="tab10", vmin=0, vmax=9)
    axes[0, 3].axhline(0, c="#777777", linewidth=0.7)
    axes[0, 3].set_xlabel("Cumulative train arc")
    axes[0, 3].set_ylabel("Selected minus target")
    axes[0, 3].set_title("Arc selection error")
    axes[0, 4].set_axis_off()
    axes[0, 4].text(0, 0.82, "80 train views from 210\n30 fixed evaluation views\n8 groups of 10 train views\n\nCOLMAP scene units", va="top")
    depth_plot = None
    for col, row in enumerate(samples):
        depth, alpha = original_depth(row)
        axes[1, col].imshow(image_rgb(row))
        axes[1, col].set_title(f"{Path(row['name']).stem}  ·  group {row['window_id'] + 1}", fontsize=10)
        depth_plot = axes[2, col].imshow(np.ma.masked_where(depth <= 0, depth), cmap="viridis",
                                         vmin=0.6, vmax=8, interpolation="nearest")
        axes[3, col].imshow(alpha, cmap="gray", vmin=0.5, vmax=1, interpolation="nearest")
        for axis in axes[1:, col]:
            axis.set_xticks([])
            axis.set_yticks([])
    for axis, label in zip(axes[1:, 0], ("Source RGB", "PGSR camera z", "PGSR alpha")):
        axis.set_ylabel(label)
    fig.colorbar(depth_plot, ax=axes[2, :], label="Camera z in scene units", location="right", shrink=0.76)
    fig.suptitle("Counter input · frozen cameras and sampled historical PGSR training depths", fontsize=14)
    fig.savefig(run / "input/review.png", dpi=130)
    plt.close(fig)


def rasterize(points, colors, view):
    """Return the nearest projected point and its color at each stride-three pixel."""
    K = np.diag([1 / STRIDE, 1 / STRIDE, 1]) @ np.asarray(view["K"])
    width, height = [(view[axis] + STRIDE - 1) // STRIDE for axis in ("width", "height")]
    projected, z = counter.project(points, np.asarray(view["c2w"]), K)
    front = z > 0.2
    uv = np.rint(projected[front]).astype(np.int64)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    xy = uv[inside]
    depth = z[front][inside]
    rgb = colors[front][inside]
    pixel = xy[:, 1] * width + xy[:, 0]
    sort = np.lexsort((depth, pixel))
    first = np.r_[True, np.diff(pixel[sort]) != 0] if len(sort) else np.empty(0, dtype=bool)
    visible = sort[first]
    canvas = np.zeros((height * width, 3), dtype=np.uint8)
    depth_map = np.zeros(height * width, dtype=np.float32)
    canvas[pixel[visible]], depth_map[pixel[visible]] = rgb[visible], depth[visible]
    return canvas.reshape(height, width, 3), depth_map.reshape(height, width), int(len(inside.nonzero()[0]))


def splat_colors(rgb, z):
    valid = z > 0
    distance, nearest = distance_transform_edt(~valid, return_indices=True)
    covered = distance <= np.sqrt(2)
    out = np.full_like(rgb, 30)
    out[covered] = rgb[tuple(nearest[:, covered])]
    return out, covered


def compare_projections(run, views, clouds):
    rows = []
    depth_scale = counter.read_json(run / "geometry/scale_corrections.json")
    scale_by_id = {row["id"]: row["on"] for row in depth_scale["by_view"]}
    for arm in ARMS:
        (run / f"geometry/{arm}/projections").mkdir(parents=True, exist_ok=True)
    for view in views:
        row = {key: view[key] for key in ("id", "name", "split")}
        if view["split"] == "train":
            source_depth, alpha = original_depth(view)
            valid_depth = (source_depth > 0.6) & (source_depth < 8.0) & (alpha >= 0.5)
            row["source_range_pixels"] = int(valid_depth.sum())
        for arm, (points, colors) in clouds.items():
            raster_rgb, depth, inside = rasterize(points, colors, view)
            image, covered = splat_colors(raster_rgb, depth)
            center = depth > 0
            row[arm] = {
                "points_in_camera": inside, "projected_pixel_centers": int(center.sum()),
                "covered_3x3_pixels": int(covered.sum()), "raster_pixels": int(depth.size),
                "projected_pixel_center_fraction": float(center.mean()), "covered_3x3_fraction": float(covered.mean()),
            }
            if view["split"] == "test":
                Image.fromarray(image).save(run / f"geometry/{arm}/projections/{view['id']}.png")
            else:
                compare = center & valid_depth
                with np.errstate(divide="ignore", invalid="ignore"):
                    relative = np.abs(np.log(depth[compare] / source_depth[compare]))
                plan_depth = source_depth if arm == "off" else source_depth * scale_by_id[view["id"]]
                with np.errstate(divide="ignore", invalid="ignore"):
                    self_relative = np.abs(np.log(depth[compare] / plan_depth[compare]))
                row[arm].update({
                    "common_raw_pgsr_depth_pixels": int(compare.sum()),
                    "valid_source_depth_center_overlap_fraction": float(compare.sum() / max(1, valid_depth.sum())),
                    "abs_log_camera_z_difference_original_pgsr": counter.stat(relative),
                    "abs_log_camera_z_difference_arm_pgsr": counter.stat(self_relative),
                })
        row["on_minus_off_3x3_fraction"] = row["on"]["covered_3x3_fraction"] - row["off"]["covered_3x3_fraction"]
        rows.append(row)
    groups = {split: [row for row in rows if row["split"] == split] for split in ("train", "test")}
    aggregate = {}
    for split, group in groups.items():
        aggregate[split] = {
            "views": len(group),
            **{arm: {kind: counter.stat([row[arm][kind] for row in group]) for kind in
                     ("projected_pixel_center_fraction", "covered_3x3_fraction")}
               for arm in ARMS},
            "on_minus_off_3x3_fraction": counter.stat([row["on_minus_off_3x3_fraction"] for row in group]),
        }
    counter.write_json(run / "geometry/projection_metrics.json", {
        "method": "Original fixed camera K/c2w, 520×346 raster, z-buffered nearest point per rounded pixel, then "
                  "nearest visible point color within sqrt(2) pixels of a projected center for 3×3 coverage.",
        "scope": "Geometric camera coverage without reference geometry. Training raster camera-z comparisons reuse "
                 "the observed PGSR source, and evaluation uses only the frozen evaluation camera geometry.",
        "coverage": aggregate, "by_view": rows,
    })
    tests = sorted(groups["test"], key=lambda row: row["off"]["covered_3x3_fraction"])
    sample_ids = [tests[index]["id"] for index in (0, len(tests) // 2, -1)]
    lookup = {view["id"]: view for view in views}
    selected = [next(row for row in tests if row["id"] == key) for key in sample_ids]
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), constrained_layout=True)
    for index, row in enumerate(selected):
        view = lookup[row["id"]]
        axes[index, 0].imshow(image_rgb(view))
        axes[index, 0].set_title(f"{Path(view['name']).stem} · evaluation RGB", fontsize=10)
        for col, arm in enumerate(ARMS, start=1):
            image = run / f"geometry/{arm}/projections/{view['id']}.png"
            with Image.open(image) as picture:
                axes[index, col].imshow(np.asarray(picture.convert("RGB")))
            axes[index, col].set_title(f"Revisit {arm} · {row[arm]['covered_3x3_fraction']:.1%} footprint", fontsize=10)
        for axis in axes[index]:
            axis.axis("off")
    fig.suptitle("Counter point cloud projections · lowest, middle and highest baseline coverage", fontsize=14)
    fig.savefig(run / "geometry/review.png", dpi=130)
    plt.close(fig)
    return aggregate, selected


def compare_world(run, clouds, voxel):
    off, on = (clouds[arm][0] for arm in ARMS)
    off_on = cKDTree(on).query(off, workers=2)[0]
    on_off = cKDTree(off).query(on, workers=2)[0]
    origin = np.minimum(off.min(0), on.min(0)) - voxel / 2
    fields = [np.floor((points - origin) / voxel).astype(np.int64) for points in (off, on)]
    keys = [np.unique((field[:, 0] << 42) | (field[:, 1] << 21) | field[:, 2]) for field in fields]
    common = len(np.intersect1d(*keys))
    different = len(np.union1d(*keys))
    result = {
        "scope": "Relative cloud disagreement and occupied-cell overlap in the original scene coordinate system.",
        "nearest_neighbor_scene_units": {"off_to_on": counter.stat(off_on), "on_to_off": counter.stat(on_off)},
        "common_grid": {"voxel_scene_units": voxel, "origin": origin.tolist(), "off_cells": len(keys[0]),
                        "on_cells": len(keys[1]), "shared_cells": common, "union_cells": different,
                        "jaccard": common / different},
    }
    counter.write_json(run / "geometry/world_comparison.json", result)
    return result


def window_growth(run, views, off_cloud, voxel):
    train = [view for view in views if view["split"] == "train"]
    out = run / "geometry/growth"
    out.mkdir(parents=True, exist_ok=True)
    inventory = {row["path"]: row for row in counter.read_json(run / "geometry/depth_manifest.json")["diagnostics"]}
    with ThreadPoolExecutor(max_workers=4) as pool:
        payloads = list(pool.map(lambda row: counter.read_depth(row, inventory), train))
    depths, good, _ = zip(*payloads)
    depths, good = np.stack(depths), np.stack(good)
    poses = np.stack([row["c2w"] for row in train])
    poses[:, :3, 3] *= counter.CORE_PER_SCENE
    intrinsics = np.diag([1 / STRIDE, 1 / STRIDE, 1]) @ np.stack([row["K"] for row in train])
    points, colors, by_view = counter.support_cloud(train, poses, intrinsics, depths, good)
    entries = []
    count_by_frame = np.cumsum([row["supported_points"] for row in by_view])
    window_ids = np.array([row["window_id"] for row in train])
    for window in np.unique(window_ids):
        end = np.flatnonzero(window_ids == window)[-1]
        count = int(count_by_frame[end])
        source_points, source_colors = fusion.voxel_down_sample(points[:count], colors[:count], fusion.VOXEL_M)
        if voxel > fusion.VOXEL_M / counter.CORE_PER_SCENE:
            source_points, source_colors = fusion.voxel_down_sample(source_points, source_colors, voxel * counter.CORE_PER_SCENE)
        xyz = (source_points / counter.CORE_PER_SCENE).astype(np.float32)
        rgb = np.rint(np.clip(source_colors, 0, 1) * 255).astype(np.uint8)
        cloud = out / f"{window + 1:02d}.npz"
        np.savez_compressed(cloud, points=xyz, colors=rgb)
        entries.append({"window": int(window + 1), "until_frame_count": int(end + 1), "supported_samples": count,
                        "point_count": len(xyz), "cloud": cloud.relative_to(run).as_posix(),
                        "last_view": train[end]["name"]})
    if not all(np.array_equal(left, right) for left, right in zip((xyz, rgb), off_cloud)):
        raise ValueError("The final growth cloud did not reproduce the baseline")
    counter.write_json(out / "index.json", {
        "method": "Log the cumulative contributions to the off branch through each capture group. "
                  "Multiview support uses the full frozen set of 80 training cameras in every preview.",
        "voxel_scene_units": voxel,
        "last_cloud_arrays_match_off": True, "windows": entries,
    })
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    started = time.perf_counter()
    run = args.run.resolve()
    views = json.loads((run / "input/views.json").read_text())
    summary = counter.read_json(run / "geometry/summary.json")
    clouds = {}
    for arm in ARMS:
        source = run / f"geometry/{arm}/initial.npz"
        if counter.file_identity(source) != summary["arms"][arm]["npz"]:
            raise ValueError(f"Geometry changed at {source}")
        clouds[arm] = load_cloud(source)
    plot_input(run, views)
    aggregate, selected = compare_projections(run, views, clouds)
    voxel = summary["export_voxel_scene_units"]
    world = compare_world(run, clouds, voxel)
    growth = window_growth(run, views, clouds["off"], voxel)
    counter.write_json(run / "geometry/review_manifest.json", {
        "artifacts": [counter.file_identity(run / name) for name in
                      ["input/review.png", "geometry/review.png", "geometry/projection_metrics.json",
                       "geometry/world_comparison.json", "geometry/growth/index.json"]],
        "sources": [counter.file_identity(Path(name)) for name in (__file__, counter.__file__)],
        "clouds": {arm: summary["arms"][arm]["npz"] for arm in ARMS},
        "argv": [sys.executable, "-m", "scripts.reproduction.counter_geometry_review", *sys.argv[1:]],
        "seconds": time.perf_counter() - started,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "review_projection_view_ids": [row["id"] for row in selected],
    })
    print(json.dumps({"coverage": aggregate, "world": world, "growth": growth}, indent=2), flush=True)


if __name__ == "__main__":
    main()
