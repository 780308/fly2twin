"""Compare the support-2 and support-3 initializers against the fixed M3 reference."""

import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from recon.geometry.transforms import resize_K
from recon.io.common import digest, dump, load_json


m3 = import_module("study.phase2.2026-12-01.M3_depth_scale.score_windows")


def evaluate(root):
    fixed = load_json(root / "frozen.json")
    prepared = Path(fixed["prepared"])
    grid = tuple(fixed["depth_resolution"])
    m3.legacy.GRID = grid
    with np.load(prepared / "cameras.npz", allow_pickle=False) as cameras:
        ids, poses = cameras["frame_ids"], cameras["c2w"]
        K = resize_K(cameras["K"], *grid, *cameras["resolution"])
    training, dev = np.isin(ids, fixed["train_ids"]), np.isin(ids, fixed["dev_ids"])
    crop, transform, target, tree, reference = m3.load_reference()
    scores = {}
    for arm, directory in (("G0_G1", fixed["baseline"]), ("G2", fixed["support3"])):
        path = Path(directory) / "initial.npz"
        points, _ = m3.legacy.open_cloud(path)
        metric = m3.score_cloud(points, transform, crop, target, tree)
        projected = np.array([m3.legacy.image_coverage(points, pose, intra)[:2] for pose, intra in zip(poses, K)])
        points_m = m3.legacy.apply(transform, points)
        nearest = cKDTree(points_m).query(points_m, k=2, workers=4)[0][:, 1]
        report = load_json(path.parent / "report.json")
        metric.update(initial_sha256=digest(path), total_points=len(points),
                      voxel_in_work_units=report["voxel_in_work_units"],
                      before_adaptive_voxel=report["points_at_base_voxel"],
                      cloud_nn_10_50_90_m=np.percentile(nearest, [10, 50, 90]).tolist(),
                      mean_train_pixel_coverage=float(projected[training, 1].mean() / np.prod(grid)),
                      mean_dev_pixel_coverage=float(projected[dev, 1].mean() / np.prod(grid)),
                      mean_train_cell_coverage=float(projected[training, 0].mean() / m3.legacy.OCCUPANCY_GRID**2),
                      mean_dev_cell_coverage=float(projected[dev, 0].mean() / m3.legacy.OCCUPANCY_GRID**2))
        scores[arm] = metric
    dump(root / "initializer_geometry.json", dict(reference=reference, grid=list(grid),
         density_protocol="nearest neighbor distances across the full initialization cloud in fixed laser units",
         arms=scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    evaluate(parser.parse_args().run.resolve(strict=True))
