#!/usr/bin/env python3
"""Measure selected PTS increments, reconstructed baselines, and common-track ray angles."""

import argparse
import csv
from pathlib import Path

import numpy as np


def measure(root):
    import pycolmap

    from recon.io.common import dump

    with np.load(root / "prepared/cameras.npz", allow_pickle=False) as data:
        poses, ids, ticks = (data[key] for key in ("c2w", "frame_ids", "timestamp_ns"))
    with (root / "frame_manifest.csv").open(newline="") as source:
        lineage = {int(row["frame_id"]): row for row in csv.DictReader(source)}
    native = pycolmap.Reconstruction(root / "camera/undistorted/sparse")
    images = {int(Path(native.image(i).name).stem): native.image(i) for i in native.reg_image_ids()}
    points = {i: point.xyz for i, point in native.points3D.items()}
    rows = []
    for index, (a, b) in enumerate(zip(ids[:-1], ids[1:])):
        left, right = images[a], images[b]
        lm, rm = (set(p.point3D_id for p in image.get_observation_points2D()) for image in (left, right))
        shared = sorted(lm & rm)
        ang = None
        if shared:
            xyz = np.stack([points[i] for i in shared])
            x, y = xyz - left.projection_center(), xyz - right.projection_center()
            cosines = (x * y).sum(axis=1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
            ang = float(np.median(np.degrees(np.arccos(np.clip(cosines, -1, 1)))))
        rows.append({"from_frame": int(a), "to_frame": int(b), "elapsed_pts_s": float(ticks[index+1] - ticks[index]) / 1e9,
                     "camera_translation_work": float(np.linalg.norm(poses[index+1, :3, 3] - poses[index, :3, 3])),
                     "mean_sharpness": (float(lineage[a]["sharpness"]) + float(lineage[b]["sharpness"])) / 2,
                     "shared_sparse_tracks": len(shared), "median_shared_track_ray_angle_deg": ang})
    with (root / "camera/adjacent_pts_geometry.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    distribution = {}
    for key in ("elapsed_pts_s", "camera_translation_work", "shared_sparse_tracks", "median_shared_track_ray_angle_deg"):
        observed = [r[key] for r in rows if r[key] is not None]
        distribution[key] = {"count": len(observed), **dict(zip(("min", "p50", "p90", "max"),
                                                              np.percentile(observed, [0, 50, 90, 100]).tolist()))}
    dump(root / "camera/adjacent_pts_geometry.json", {"registered_adjacent_pairs": len(rows), "distributions": distribution,
        "parallax_definition": "median angle subtended by the two calibrated camera rays to their same sparse reconstructed points",
        "path_units": "arbitrary work coordinates", "registration_includes_holdout_RGB": True})


def plot(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(root / "prepared/cameras.npz", allow_pickle=False) as data:
        centers, time = data["c2w"][:, :3, 3], data["timestamp_ns"] / 1e9
    with (root / "camera/adjacent_pts_geometry.csv").open(newline="") as source:
        pairs = list(csv.DictReader(source))
    centered = centers - centers.mean(axis=0)
    plane = centered @ np.linalg.svd(centered, full_matrices=False)[2][:2].T
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.3), layout="constrained")
    axes[0].plot(plane[:, 0], plane[:, 1], "-", color="#8f9d98", alpha=.5)
    times = axes[0].scatter(plane[:, 0], plane[:, 1], c=time, cmap="viridis", s=13)
    axes[0].set_aspect("equal")
    axes[0].set(title="Registered cameras in trajectory plane", xlabel="PCA axis 1 (work units)", ylabel="PCA axis 2 (work units)")
    fig.colorbar(times, ax=axes[0], shrink=.75, label="Source PTS (s)")
    axes[1].scatter([float(r["elapsed_pts_s"]) for r in pairs], [float(r["camera_translation_work"]) for r in pairs],
                    s=14, color="#247866", alpha=.65)
    axes[1].set(title="Time spacing and baseline", xlabel="Selected-frame PTS interval (s)", ylabel="Translation (work units)")
    usable = [r for r in pairs if r["median_shared_track_ray_angle_deg"]]
    axes[2].scatter([float(r["mean_sharpness"]) for r in usable], [float(r["median_shared_track_ray_angle_deg"]) for r in usable],
                    s=14, color="#a85533", alpha=.65)
    axes[2].set(title="Image sharpness and parallax", xlabel="Mean luma Laplacian variance", ylabel="Median shared-track ray angle (degrees)")
    for ax in axes:
        ax.grid(alpha=.18)
    fig.savefig(root / "camera/pts_trajectory.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("measure", "plot"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    {"measure": measure, "plot": plot}[args.stage](args.root.resolve(strict=True))
