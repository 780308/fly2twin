"""Score a complete M3 schedule with the frozen Truck D laser reference."""

import argparse
import csv
import hashlib
from importlib import import_module
from pathlib import Path
import platform
import subprocess
import sys

import cv2
import numpy as np
import open3d as o3d
import scipy
from scipy.spatial import cKDTree

from recon.geometry.transforms import resize_K


legacy = import_module("study.sprints.2026-12-01.experiments.day5_fusion.evaluate_clouds")
GRID = (392, 224)
LASER_VOXEL_M = 0.0025
ARMS = {"trajectory": ("trajectory", False), "shared": ("shared", False), "revisit": ("shared", True)}


def score_cloud(points, transform, volume, target, target_tree, visible=None):
    in_scan = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(legacy.apply(transform, points)))
    cropped = np.asarray(volume.crop_point_cloud(in_scan).voxel_down_sample(LASER_VOXEL_M).points).copy()
    if not len(cropped):
        raise ValueError("Empty cloud in the fixed laser crop")
    pred_to_ref = target_tree.query(cropped, workers=4)[0]
    ref_to_pred = cKDTree(cropped).query(target, workers=4)[0]
    metrics = legacy.distance_summary(pred_to_ref, ref_to_pred, visible)
    metrics.update(cloud_points_in_crop=len(cropped), reference_points=len(target))
    return metrics


def load_reference():
    scan_dir = legacy.WORK / "data/sources/truck_tnt_gt"
    original = legacy.read(legacy.WORK / "sprint_20261201/d5_fusion_geometry_final/geometry.json")
    volume = o3d.visualization.read_selection_polygon_volume(str(scan_dir / "Truck.json"))
    laser = volume.crop_point_cloud(o3d.io.read_point_cloud(str(scan_dir / "Truck.ply"))).voxel_down_sample(LASER_VOXEL_M)
    stride = int(np.ceil(len(laser.points) / legacy.GT_LIMIT))
    target = np.asarray(laser.points)[::stride].copy()
    transform, anchor_sha, camera_anchor = legacy.fixed_reference(laser, scan_dir, "D")
    if anchor_sha != original["anchor_summary_sha256"] or stride != original["sample_stride"]:
        raise ValueError("The frozen laser registration or sampling stride changed")
    if len(target) != original["sampled_laser_points"] or len(laser.points) != original["all_official_voxel_laser_points"]:
        raise ValueError("The frozen laser sampling count changed")
    np.testing.assert_array_equal(transform, original["work_to_scan"])

    target_tree = cKDTree(target)
    # Reproduce the archived native-D score to verify the reference point selection.
    native = legacy.WORK / "truck/D/fuse/vggt-1b/initial.npz"
    points, _ = legacy.open_cloud(native)
    check = score_cloud(points, transform, volume, target, target_tree)
    check["cloud_sha256"] = legacy.sha(native)
    if check != original["backend_common_and_native"]["D"]["cases"]["native-vggt-1b"]:
        raise ValueError("Native-D control differs from the archived first-round scoring")

    details = dict(all_official_voxel_laser_points=len(laser.points), sampled_laser_points=len(target),
                   sample_stride=stride, voxel_m=LASER_VOXEL_M,
                   ordered_target_sha256=hashlib.sha256(target.astype("<f8", copy=False).tobytes()).hexdigest(),
                   ref_crop_sha256=legacy.sha(scan_dir / "Truck.json"),
                   ref_laser_sha256=legacy.sha(scan_dir / "Truck.ply"), anchor_summary_sha256=anchor_sha,
                   D_camera_anchor=camera_anchor, work_to_scan=transform.tolist(),
                   archived_native_d_score_reproduced=True, native_d_control=check)
    return volume, transform, target, target_tree, details


def validate_inputs(run, window, prepared, ids, train, dev):
    folder = run / window
    windows = legacy.read(folder / "windows.json")
    identity = {name: legacy.sha(prepared / name) for name in ("manifest.json", "selection.json", "cameras.npz")}
    if windows["input_identity"] != identity or windows["resolution"] != list(GRID) or windows["pilot_four"]:
        raise ValueError(f"{window} does not use the frozen D inputs at {GRID}")
    owners = [fid for item in windows["windows"] for fid in item["new"]]
    frames = {fid for item in windows["windows"] for fid in item["idx"]}
    if len(owners) != 220 or owners != ids[train].tolist() or frames != set(owners):
        raise ValueError(f"{window} lacks a complete, train-only depth plan")
    prediction_hashes = {}
    for item in windows["windows"]:
        source = folder / item["id"]
        fingerprint = legacy.sha(source / "prediction.npz")
        if legacy.read(source / "report.json")["prediction_sha256"] != fingerprint:
            raise ValueError(f"Prediction changed: {source}")
        prediction_hashes[item["id"]] = fingerprint

    frozen_parameters = None
    for arm, (mode, revisit) in ARMS.items():
        path = run / f"{window}-{arm}"
        report = legacy.read(path / "report.json")
        if (report["input_identity"] != identity or report["train_frame_ids"] != owners
                or report["evaluation_frame_ids"] != ids[dev].tolist() or report["evaluation_rgb_in_depth"]
                or report["resolution"] != list(GRID) or Path(report["depth_source"]).resolve() != folder
                or report["window_prediction_sha256"] != prediction_hashes):
            raise ValueError(f"Fusion input or split mismatch: {path}")
        params = report["fusion_parameters"].copy()
        if params.pop("scale_mode") != mode or params.pop("revisit") != revisit:
            raise ValueError(f"Fusion controls do not match {arm}: {path}")
        if frozen_parameters is not None and params != frozen_parameters:
            raise ValueError(f"Non-scale fusion parameters changed: {path}")
        frozen_parameters = params
    return len(prediction_hashes), legacy.sha(folder / "windows.json")


def evaluate(run, window, output):
    cv2.setNumThreads(1)
    # Reuse the historical projection and coverage routines at the M3 grid.
    legacy.GRID = GRID
    prepared = legacy.WORK / "data/prepared/D"
    manifest = legacy.read(prepared / "manifest.json")
    split = legacy.read(prepared / "selection.json")
    train, dev = np.array(split["train_indices"]), np.array(split["test_indices"])
    with np.load(prepared / "cameras.npz", allow_pickle=False) as cameras:
        ids, poses = cameras["frame_ids"], cameras["c2w"]
        K = resize_K(cameras["K"], *GRID, *manifest["resolution"])
    window_count, plan_hash = validate_inputs(run, window, prepared, ids, train, dev)
    output.mkdir()
    volume, transform, target, tree, reference = load_reference()
    visible = legacy.visible_laser(target, poses[train], K[train], transform)
    reference.update(visible_laser_points=int(visible.sum()),
                     visible_protocol="D220 train-frustum union, 0.3 < optical work-z < 4, 3 cm nearest laser z band")
    result = dict(window=window, window_count=window_count, input_run=str(run), window_manifest_sha256=plan_hash,
                  capture_ids=ids.tolist(), train_ids=ids[train].tolist(), dev_ids=ids[dev].tolist(), grid=list(GRID),
                  git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  evaluator_sha256=legacy.sha(Path(__file__)), historical_evaluator_sha256=legacy.sha(Path(legacy.__file__)),
                  environment=dict(host=platform.node(), python=sys.executable, open3d=o3d.__version__,
                                   numpy=np.__version__, scipy=scipy.__version__, opencv=cv2.__version__),
                  reference=reference, arms={})

    frames = [int(np.flatnonzero(ids == fid)[0]) for fid in (24, 248)]
    panels = {}
    for j in frames:
        rgb = cv2.imread(manifest["frames"][j]["path"])
        if rgb is None:
            raise ValueError(f"Failed to read fixed view {ids[j]}")
        panel = cv2.copyMakeBorder(cv2.resize(rgb, GRID, interpolation=cv2.INTER_AREA), 0, 24, 0, 0,
                                   cv2.BORDER_CONSTANT, value=(21, 21, 21))
        cv2.putText(panel, f"Fixed RGB {ids[j]}", (6, GRID[1] + 17), cv2.FONT_HERSHEY_SIMPLEX,
                    .45, (225, 230, 233), 1, cv2.LINE_AA)
        panels[j] = [panel]

    coverage_rows = []
    for arm in ARMS:
        path = run / f"{window}-{arm}"
        cloud = path / "initial.npz"
        report = legacy.read(path / "report.json")
        cloud_sha256 = legacy.sha(cloud)
        points, colors = legacy.open_cloud(cloud)
        if cloud_sha256 != report["initial_sha256"] or len(points) != report["points"]:
            raise ValueError(f"Cloud identity mismatch: {cloud}")
        stats = score_cloud(points, transform, volume, target, tree, visible)
        coverage = np.array([legacy.image_coverage(points, pose, intr)[:2] for pose, intr in zip(poses, K)])
        for j, (cells, pixels) in enumerate(coverage):
            coverage_rows.append(dict(arm=arm, frame_id=int(ids[j]), split="dev" if j in dev else "train",
                                      occupied_cells=cells, occupied_pixels=pixels))
        for j in frames:
            panels[j].append(legacy.cloud_panel(points, colors, poses[j], K[j], f"{arm} | {len(points):,} points"))
        stats.update(cloud_points=len(points), cloud_sha256=cloud_sha256, report_sha256=legacy.sha(path / "report.json"),
                     scale_sha256=legacy.sha(path / "scale.json"), voxel_in_work_units=report["voxel_in_work_units"],
                     points_at_base_voxel=report["points_at_base_voxel"], params=report["fusion_parameters"],
                     filter_counts=report["filter_counts"],
                     train_mean_pixel_coverage=float(coverage[train, 1].mean() / np.prod(GRID)),
                     dev_mean_pixel_coverage=float(coverage[dev, 1].mean() / np.prod(GRID)),
                     train_mean_cell_coverage=float(coverage[train, 0].mean() / legacy.OCCUPANCY_GRID**2),
                     dev_mean_cell_coverage=float(coverage[dev, 0].mean() / legacy.OCCUPANCY_GRID**2))
        result["arms"][arm] = stats
        print(f"{window}-{arm}: {len(points):,} points; 5 mm F-score {stats['metric_at_mm']['5']['fscore']:.6f}", flush=True)

    with (output / "coverage-per-frame.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=coverage_rows[0])
        writer.writeheader()
        writer.writerows(coverage_rows)
    if not cv2.imwrite(str(output / "fixed-views.jpg"), np.vstack([np.hstack(panels[j]) for j in frames])):
        raise OSError("Could not write the fixed-view comparison")
    legacy.write(output / "geometry.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_run", type=Path)
    parser.add_argument("window", choices=("W1", "W2", "W3"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.input_run.resolve(strict=True), args.window, args.output.resolve())
