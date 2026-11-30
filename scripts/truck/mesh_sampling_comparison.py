"""Measure the effect of mesh sampling on Truck's existing 5 mm laser evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from scripts.truck.geometry_score import sha


def compare(work):
    run = work / "truck/runs/D-vggt-15000"
    reference_path = work / "truck/D/laser/vggt-1b-mesh/summary.json"
    ref = json.loads(reference_path.read_text())
    gt = work / "data/sources/truck_tnt_gt"
    collision = run / "surface/collision.obj"
    for path, field in [(gt / "Truck.json", "crop_sha256"), (gt / "Truck.ply", "gt_sha256"),
                        (collision, "mesh_sha256")]:
        if sha(path) != ref[field]:
            raise ValueError(f"Reference asset changed: {path}")
    transform = np.asarray(ref["work_to_gt_final"])
    crop = o3d.visualization.read_selection_polygon_volume(str(gt / "Truck.json"))
    laser = crop.crop_point_cloud(o3d.io.read_point_cloud(str(gt / "Truck.ply")))
    laser_xyz = np.asarray(laser.voxel_down_sample(ref["voxel_m"]).points).copy()
    if len(laser_xyz) != ref["laser_points"]:
        raise ValueError("Different laser evaluation domain")
    laser_tree = cKDTree(laser_xyz)
    rows = []
    for path in [collision, run / "surface/observed-raw.ply"]:
        mesh = o3d.io.read_triangle_mesh(str(path))
        mesh.remove_unreferenced_vertices()
        for mode in ["vertices", "uniform"]:
            if mode == "vertices":
                cloud = o3d.geometry.PointCloud(mesh.vertices)
            else:
                o3d.utility.random.seed(ref["sampling_seed"])
                cloud = mesh.sample_points_uniformly(ref["mesh_samples"])
            initial_points = len(cloud.points)
            crop_cloud = crop.crop_point_cloud(cloud.transform(transform)).voxel_down_sample(ref["voxel_m"])
            xyz = np.asarray(crop_cloud.points)
            forward = laser_tree.query(xyz, workers=4)[0]
            backward = cKDTree(xyz).query(laser_xyz, workers=4)[0]
            precision = float(np.mean(forward < ref["threshold_m"]))
            recall = float(np.mean(backward < ref["threshold_m"]))
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            if path == collision and mode == "uniform" and abs(f1 - ref["fscore"]) > 1e-5:
                raise ValueError("Uniform samples did not reproduce the frozen mesh score")
            rows.append(dict(mesh=path.name, mesh_sha256=sha(path), sampling=mode,
                             initial_points=initial_points, scored_points=len(xyz),
                             precision=precision, recall=recall, fscore=f1))
    return dict(reference_sha256=sha(reference_path), laser_sha256=ref["gt_sha256"],
                crop_sha256=ref["crop_sha256"], transform=transform.tolist(), laser_points=len(laser_xyz),
                threshold_m=ref["threshold_m"], voxel_m=ref["voxel_m"], uniform_seed=ref["sampling_seed"],
                open3d=o3d.__version__, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = compare(args.work)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
