"""Score the published Truck COLMAP reference using its supplied transform to the laser scan."""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import scipy
from scipy.spatial import cKDTree

from scripts.truck.geometry_score import sha


def read_cloud(path, crop, voxel_m, transform=None):
    cloud = o3d.io.read_point_cloud(str(path))
    if cloud.is_empty() or not np.isfinite(np.asarray(cloud.points)).all():
        raise ValueError(f"Invalid point cloud at {path}")
    if transform is not None:
        cloud.transform(transform)
    clipped = crop.crop_point_cloud(cloud)
    downsampled = clipped.voxel_down_sample(voxel_m)
    if downsampled.is_empty():
        raise ValueError(f"Empty laser-frame evaluation domain for {path}")
    sizes = dict(original=len(cloud.points), cropped=len(clipped.points), scored=len(downsampled.points))
    return np.asarray(downsampled.points).copy(), sizes


def score_sample(source, laser, forward_distances, threshold_m, workers):
    reverse = cKDTree(source).query(laser, distance_upper_bound=threshold_m, workers=workers)[0]
    forward_hits = int(np.count_nonzero(forward_distances < threshold_m))
    reverse_hits = int(np.count_nonzero(reverse < threshold_m))
    precision = forward_hits / len(source)
    recall = reverse_hits / len(laser)
    return dict(source_points=len(source), laser_points=len(laser), source_hits=forward_hits,
                laser_hits=reverse_hits, precision=precision, recall=recall,
                fscore=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                source_to_laser_median_m=float(np.median(forward_distances)),
                source_to_laser_p90_m=float(np.percentile(forward_distances, 90)))


def evaluate(work, workers):
    directory = work / "data/sources/truck_tnt_gt"
    baseline_path = work / "truck/D/laser/vggt-1b/summary.json"
    baseline = json.loads(baseline_path.read_text())
    inputs = {name: sha(directory / name) for name in
              ("Truck_COLMAP.ply", "Truck.ply", "Truck_trans.txt", "Truck.json")}
    if inputs["Truck.ply"] != baseline["gt_sha256"] or inputs["Truck.json"] != baseline["crop_sha256"]:
        raise ValueError("The D run and reference use different laser or crop files")
    if inputs["Truck_COLMAP.ply"] == inputs["Truck.ply"]:
        raise ValueError("Reference reconstruction and laser scan are identical")
    threshold, voxel = baseline["threshold_m"], baseline["voxel_m"]
    if (threshold, voxel) != (0.005, 0.0025):
        raise ValueError("The comparison requires the Truck 5 mm threshold and 2.5 mm voxel")
    transform = np.loadtxt(directory / "Truck_trans.txt")
    scale = np.cbrt(np.linalg.det(transform[:3, :3]))
    rotation = transform[:3, :3] / scale
    if (scale <= 0 or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3))):
        raise ValueError("Invalid reference-to-laser similarity matrix")
    crop = o3d.visualization.read_selection_polygon_volume(str(directory / "Truck.json"))
    laser, laser_counts = read_cloud(directory / "Truck.ply", crop, voxel)
    source, source_counts = read_cloud(directory / "Truck_COLMAP.ply", crop, voxel, transform)
    if len(laser) != baseline["laser_points"]:
        raise ValueError("Laser voxel count differs from D")

    # Define a stable population order for sampling independently of Open3D's hash-table order.
    order = np.lexsort((source[:, 2], source[:, 1], source[:, 0]))
    source = source[order]
    forward = cKDTree(laser).query(source, workers=workers)[0]
    full = score_sample(source, laser, forward, threshold, workers)
    samples = []
    for seed in (42, 43, 44):
        rows = np.random.default_rng(seed).choice(len(source), baseline["reconstructed_points"], replace=False)
        samples.append(dict(seed=seed, **score_sample(source[rows], laser, forward[rows], threshold, workers)))

    return dict(
        prediction="Tanks and Temples published Truck COLMAP reference reconstruction (Truck_COLMAP.ply)",
        ground_truth="Tanks and Temples Truck laser scan (Truck.ply)",
        transform_convention="laser_homogeneous = Truck_trans.txt @ reference_COLMAP_homogeneous",
        reference_to_laser=transform.tolist(), reference_unit_in_m=float(scale), icp_iterations=0,
        protocol="Transform into the laser frame, apply Truck.json, voxelize separately, then score symmetric strict nearest-neighbor hits.",
        toolbox_reference="https://github.com/isl-org/TanksAndTemples/tree/2a0d1b25/python_toolbox/evaluation",
        threshold_m=threshold, voxel_m=voxel, inputs_sha256=inputs,
        source_counts=source_counts, laser_counts=laser_counts, full=full,
        density_control="Uniform random subsets without replacement of the lexicographically sorted reference voxel centroids. Laser domain and alignment stay fixed.",
        d_fused_summary=str(baseline_path.relative_to(work)), d_fused_summary_sha256=sha(baseline_path),
        matched_samples=samples, software=dict(open3d=o3d.__version__, scipy=scipy.__version__, numpy=np.__version__),
        script_sha256=sha(Path(__file__)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    report = evaluate(args.work, args.threads)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
