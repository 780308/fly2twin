#!/usr/bin/env python3
"""Evaluate native stage trajectories, all adjacent edges, and frozen D depth support."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pycolmap as pc

from trace import ANOMALIES, HISTORIC_CODE, csv_file, fit_sim3, native_poses, sha, write
from analyze import edges, metric_pair_rows, reprojection

sys.path.insert(0, str(HISTORIC_CODE.parent / "day3_ba"))
from fixed_depth_sensitivity import transformed_candidate  # noqa: E402
from recon.geometry.transforms import resize_K  # noqa: E402
from recon_core import fusion  # noqa: E402


def depth_support(work, frames, model_dirs, out):
    prepared = work / "data/prepared/D"
    cache = work / "truck/D/fuse/vggt-1b/cache"
    selection = json.loads((prepared / "selection.json").read_text())
    manifest = json.loads((prepared / "manifest.json").read_text())
    train = np.array(selection["train_indices"])
    with np.load(prepared / "cameras.npz", allow_pickle=False) as inputs:
        ids, poses, intrinsics = inputs["frame_ids"], inputs["c2w"], inputs["K"]
    if not np.array_equal(ids, [f["frame_id"] for f in frames]):
        raise ValueError("Frozen D and E03 frame ordering differs")
    with np.load(cache / "frames.npz", allow_pickle=False) as inputs:
        depth_rows = {frame_id: i for i, frame_id in enumerate(inputs["frame_ids"])}
    indices = [depth_rows[frame_id] for frame_id in ids[train]]
    depth = np.load(cache / "depth_m.npy", mmap_mode="r")[indices]
    valid = np.load(cache / "good.npy", mmap_mode="r")[indices]
    height, width = depth.shape[1:]
    neighbors = fusion.partners(poses[train])
    important = {frame for f in ANOMALIES for frame in range(f - 1, f + 3)}
    positions = sorted(set(range(0, len(train), 12)) | {j for j, i in enumerate(train) if ids[i] in important})
    v, u = (x.ravel() for x in np.mgrid[:height:4, :width:4])
    options = {"historical_D_depth_camera": (poses[train], resize_K(intrinsics[train], width, height,
                                                                  *manifest["resolution"]), {"scale": 1})}
    options.update({name: transformed_candidate(path, frames, poses, train, manifest["resolution"], width, height)
                    for name, path in model_dirs.items()})
    rows, summaries = [], {}
    for name, (p, k, transform) in options.items():
        grouped = []
        for j in positions:
            z = depth[j, v, u]
            denominator = int(np.count_nonzero(valid[j, v, u] & (z > .3) & (z < 4)))
            _, keep = fusion.supported_points(j, p, k, depth, valid, neighbors, v, u)
            numerator = int(keep.sum())
            if numerator > denominator:
                raise ValueError("Support predicate accepted a sample outside the frozen denominator")
            grouped.append({"route": name, "frame": int(ids[train[j]]), "neighbor_count": len(neighbors[j]),
                            "valid_depth_pixels": denominator, "supported_pixels": numerator,
                            "support_fraction": numerator / denominator if denominator else None})
        denominator = sum(row["valid_depth_pixels"] for row in grouped)
        numerator = sum(row["supported_pixels"] for row in grouped)
        rows.extend(grouped)
        summaries[name] = {"candidate_pixels": denominator, "supported_pixels": numerator,
                           "fraction": numerator / denominator, "frames": len(positions), "native_to_D": transform}
    inputs = [prepared / name for name in ("cameras.npz", "selection.json", "manifest.json")]
    inputs += [cache / name for name in ("depth_m.npy", "good.npy", "frames.npz")]
    csv_file(out / "depth_frame_support.csv", rows)
    write(out / "depth_support.json", {"data": "D VGGT-1B training depth, fixed D neighborhood and sampling mask",
                                       "depth_window_D_units": [.3, 4], "grid_stride": 4,
                                       "input_sha256": {str(p): sha(p) for p in inputs}, "routes": summaries})


def compare(args):
    frames = json.loads((args.e03 / "frames.json").read_text())
    model_paths = {"UNIFORM": args.baseline / "export", "INLIER_MATCH_COUNT": args.weighted / "export",
                   "E03_incremental": args.e03 / "incremental/models/0"}
    models = {name: pc.Reconstruction(path) for name, path in model_paths.items()}
    train = np.array([frame["split"] == "train" for frame in frames])
    poses = {name: native_poses(model, frames)[0] for name, model in models.items()}
    reference = poses["E03_incremental"][:, :3, 3]
    raw = metric_pair_rows(args.e03 / "frozen.db")
    all_rows, stats = [], {}
    for name, model in models.items():
        coords = poses[name][:, :3, 3]
        scale, matrix, shift = fit_sim3(coords[train], reference[train])
        center_error = np.linalg.norm(scale * coords @ matrix.T + shift - reference, axis=1)
        rel_rotations = poses[name][:, :3, :3].transpose((0, 2, 1)) @ matrix.T @ poses["E03_incremental"][:, :3, :3]
        angles = np.degrees(np.arccos(np.clip((np.trace(rel_rotations, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        rows, diagnostics = edges(name, "phase2", frames, poses[name], raw)
        all_rows.extend(rows)
        points = {i: p.xyz for i, p in model.points3D.items()}
        errors = np.concatenate([reprojection(model.find_image_with_name(f["name"]), points)[0]
                                 for f in frames if f["split"] == "train"])
        stats[name] = {**diagnostics, "registered": model.num_reg_images(), "points": model.num_points3D(),
                       "observations": model.compute_num_observations(), "train_observations_scored": len(errors),
                       "reprojection_error_median_px": float(np.median(errors)),
                       "reprojection_error_p90_px": float(np.quantile(errors, .9)),
                       "D_aligned_development_center_error_median": float(np.median(center_error[~train])),
                       "D_aligned_development_center_error_p90": float(np.quantile(center_error[~train], .9)),
                       "D_aligned_development_rotation_error_median_deg": float(np.median(angles[~train])),
                       "D_aligned_development_rotation_error_p90_deg": float(np.quantile(angles[~train], .9)),
                       "flagged_pairs": [[r["from_id"], r["to_id"]] for r in rows if r["flagged"]]}
    csv_file(args.out / "adjacent_edges.csv", all_rows)
    write(args.out / "mapper_comparison.json", stats)
    plot(args, frames, poses, train)
    depth_support(args.work, frames, model_paths, args.out)


def plot(args, frames, poses, train):
    reference = poses["E03_incremental"][:, :3, 3]
    center = np.mean(reference, axis=0)
    plane = np.linalg.svd(reference - center, full_matrices=False)[2][:2].T
    gp = pc.Reconstruction(args.baseline / "progress_00")
    poses["UNIFORM after global positioning"] = native_poses(gp, frames)[0]
    positions = {}
    for name, pose in poses.items():
        coords = pose[:, :3, 3]
        scale, matrix, shift = fit_sim3(coords[train], reference[train])
        positions[name] = (scale * coords @ matrix.T + shift - center) @ plane

    figure = plt.figure(figsize=(13.5, 6.5), layout="constrained")
    grid = figure.add_gridspec(2, 6, height_ratios=(1.5, 1))
    colors = {"E03_incremental": "#14673b", "UNIFORM after global positioning": "#78428e", "UNIFORM": "#af391e",
              "INLIER_MATCH_COUNT": "#215994"}
    labels = {"E03_incremental": "Incremental (D)", "UNIFORM after global positioning": "Uniform after positioning",
              "UNIFORM": "Uniform final", "INLIER_MATCH_COUNT": "Inlier-count final"}
    for column, frame in enumerate(sorted(ANOMALIES)):
        indices = [j for j, candidate in enumerate(frames) if frame - 2 <= candidate["frame_id"] <= frame + 3]
        a, b = [next(j for j, info in enumerate(frames) if info["frame_id"] == i) for i in range(frame, frame + 2)]
        axes = figure.add_subplot(grid[0, 2 * column:2 * column + 2])
        for name, color in colors.items():
            samples = positions[name]
            axes.plot(samples[indices, 0], samples[indices, 1], "o-", markersize=4, linewidth=1.15, color=color,
                      alpha=.9, label=labels[name])
            axes.plot(samples[[a, b], 0], samples[[a, b], 1], "o-", markersize=5, linewidth=2.5, color=color)
        axes.set_title(f"{frame} → {frame + 1}", loc="left", weight="bold")
        axes.set_aspect("equal")
        axes.grid(alpha=.2)
        axes.tick_params(labelsize=7)
        if column == 0:
            axes.set_ylabel("D model units", fontsize=9)
            axes.legend(fontsize=7, loc="best")
        for slot, index in enumerate((a, b)):
            image_axes = figure.add_subplot(grid[1, 2 * column + slot])
            with Image.open(frames[index]["path"]) as image:
                image_axes.imshow(image)
            image_axes.set_title(frames[index]["name"], fontsize=9)
            image_axes.set_axis_off()
    figure.suptitle("Truck camera centers around the three original discontinuities", weight="bold")
    figure.savefig(args.out / "local_trajectories.png", dpi=155)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "e03", "baseline", "weighted", "out"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=True)
    args = parser.parse_args()
    args.out.mkdir()
    compare(args)


if __name__ == "__main__":
    main()
