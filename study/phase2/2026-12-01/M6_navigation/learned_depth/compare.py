#!/usr/bin/env python3
"""Compare mocap-scaled VGGT, with and without revisit, to independent Kinect depth."""
import argparse
import csv
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from recon.geometry.transforms import resize_K
from recon.io.common import digest, dump, load_json
from recon_core import fusion, revisit, scale
from recon_core.ply import write_ply


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
VOXEL_M = .02
COMPARE_BAND_M = (.5, 4.)


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def z_buffer(local_points, K, shape):
    h, w = shape
    z = local_points[:, 2]
    select = (z >= COMPARE_BAND_M[0]) & (z < COMPARE_BAND_M[1])
    xyz, z = local_points[select], z[select]
    u = np.rint(xyz[:, 0] * K[0, 0] / z + K[0, 2]).astype(np.int32)
    v = np.rint(xyz[:, 1] * K[1, 1] / z + K[1, 2]).astype(np.int32)
    valid = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    output = np.full(h * w, np.inf, dtype=np.float32)
    np.minimum.at(output, v[valid] * w + u[valid], z[valid])
    output[~np.isfinite(output)] = 0
    return output.reshape(h, w)


def sensor_depth(survey, rows, poses, low_K, shape):
    dataset = Path(load_json(survey / "survey.json")["dataset_root"])
    with np.load(survey / "survey.npz", allow_pickle=False) as data:
        K, source_poses = data["K"], data["depth_c2w"]
    h, w = 480, 640
    v, u = np.mgrid[:h, :w]
    rays = np.stack(((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((h, w))), axis=-1)
    output = np.empty((len(rows), *shape), dtype=np.float32)
    for index, row in enumerate(rows):
        path = dataset / row["depth"]
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.dtype != np.uint16 or raw.shape != (h, w):
            raise ValueError(f"Invalid Kinect depth {path}")
        optical_z = raw.astype(np.float32) / 5000
        valid = (optical_z >= .5) & (optical_z <= 6)
        projected = rays[valid] * optical_z[valid, None]
        source_to_rgb = np.linalg.inv(poses[index]) @ source_poses[index]
        output[index] = z_buffer(projected @ source_to_rgb[:3, :3].T + source_to_rgb[:3, 3], low_K[index], shape)
    return output


def depth_owner(windows, scales, active, size):
    owned = np.empty((len(active), size[1], size[0]), dtype=np.float32)
    masks = np.empty(owned.shape, np.bool_)
    labels = np.empty(len(active), dtype="U5")
    for window in windows:
        for frame in window["new"]:
            pos = int(np.searchsorted(active, frame))
            j = int(np.searchsorted(window["idx"], frame))
            depth, conf = window["depth"][j], window["conf"][j]
            owned[pos] = depth * scales[window["id"]]
            masks[pos] = fusion.confidence_mask(depth, conf)
            labels[pos] = window["id"]
    return owned, masks, labels


def generate_cloud(out, name, depth, good, colors, poses, K, neighbors, grid):
    tick = time.perf_counter()
    clouds, rgb, counts = [], [], []
    rows, cols = grid
    for i in range(len(depth)):
        p, keep = fusion.supported_points(i, poses, K, depth, good, neighbors, rows, cols)
        clouds.append(p)
        rgb.append(fusion.frame_colors(colors[i], keep.reshape(colors[i].shape[:2])))
        in_band = (depth[i, rows, cols] > fusion.DEPTH_RANGE_M[0]) & (depth[i, rows, cols] < fusion.DEPTH_RANGE_M[1])
        counts.append((int((good[i, rows, cols] & in_band).sum()), int(keep.sum())))
    points, color, settings = fusion.cloud_from_frames(clouds, rgb, max_points=0, base_voxel=VOXEL_M)
    if len(points) < 4:
        raise ValueError(f"Empty fused cloud {name}")
    write_ply(out / f"{name}.ply", points, color, comment="TUM fr1_room floor-aligned mocap frame; metric XYZ")
    matrix = np.asarray(counts, dtype=np.int64)
    raw, kept = matrix.sum(axis=0).tolist()
    return points, {**settings, "candidates": raw, "supported": kept, "fraction": kept / raw,
                    "seconds": time.perf_counter() - tick, "per_frame_counts": counts}


def metrics(fid, arm, estimate, reference, mask=None):
    ref = reference > 0
    fits = np.isfinite(estimate) & (estimate > 0) & ref
    if mask is not None:
        fits &= mask
    truth_count, n = int(ref.sum()), int(fits.sum())
    errors = estimate[fits] - reference[fits]
    return {"frame_id": int(fid), "arm": arm, "sensor_samples": truth_count, "paired": n,
            "coverage": n / truth_count if truth_count else None,
            "signed_median_m": float(np.median(errors)) if n else None,
            "abs_p50_m": float(np.median(abs(errors))) if n else None,
            "abs_p90_m": float(np.quantile(abs(errors), .90)) if n else None,
            "abs_rel_mean": float(np.mean(abs(errors) / reference[fits])) if n else None,
            "within_5cm": int((abs(errors) < .05).sum()), "within_10cm": int((abs(errors) < .10).sum())}


def summarize(rows):
    results = {}
    for arm in dict.fromkeys(r["arm"] for r in rows):
        selected = [r for r in rows if r["arm"] == arm]
        usable = [r for r in selected if r["paired"]]
        n = sum(r["paired"] for r in usable)
        truth = sum(r["sensor_samples"] for r in selected)
        median_fields = ("signed_median_m", "abs_p50_m", "abs_p90_m", "abs_rel_mean")
        results[arm] = {"frames": len(selected), "paired_frames": len(usable), "paired_pixels": n, "sensor_samples": truth,
                        "coverage": n / truth if truth else None,
                        **{f"median_frame_{k}": float(np.median([r[k] for r in usable])) for k in median_fields},
                        "fraction_within_5cm": sum(r["within_5cm"] for r in usable) / n if n else None,
                        "fraction_within_10cm": sum(r["within_10cm"] for r in usable) / n if n else None}
    return results


def image_panel(rgb, depths, names, title):
    tiles = [rgb.copy()]
    for values in depths:
        color = cv2.applyColorMap(np.uint8(np.clip((values - .5) / 3.5, 0, 1) * 255), cv2.COLORMAP_TURBO)
        color[values <= 0] = 0
        tiles.append(color)
    for tile, name in zip(tiles, (title, *names)):
        cv2.rectangle(tile, (0, 0), (tile.shape[1], 25), (28, 28, 28), -1)
        cv2.putText(tile, name, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .49, (255, 255, 255), 1, cv2.LINE_AA)
    return np.hstack(tiles)


def compare(run, depth_folder, out):
    sys.path.insert(0, str(REPO / "scripts/truck"))
    from depth_fuse import Inputs, load_windows, window_scales

    start = time.perf_counter()
    out.mkdir()
    cv2.setNumThreads(2)
    identity = load_json(run / "input_identity.json")
    survey = Path(identity["survey_path"])
    if any(digest(survey / k) != v for k, v in identity["survey_artifacts"].items()):
        raise ValueError("Original TUM inputs changed")
    inputs = Inputs.load(run / "prepared")
    if inputs.identity != identity["prepared_identity"]:
        raise ValueError("Adapted poses or split changed")
    with (survey / "frames.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    meta, windows, active, size = load_windows(inputs, depth_folder, False)
    w, h = size
    low_K = resize_K(inputs.K, w, h, *inputs.size)
    scales, constrained, diagnostics, overlaps = window_scales(windows, inputs, scale.MIN_EXTENT_M, {}, extended=True)
    _, trajectory_only, trajectory_diagnostics, _ = window_scales(windows, inputs, scale.MIN_EXTENT_M, {}, use_shared_edges=False)
    dump(out / "scales.json", {"units": "metric meters per VGGT local unit", "trajectory_gate_m": scale.MIN_EXTENT_M,
        "trajectory_only_constrained_windows": sorted(trajectory_only), "trajectory_only": trajectory_diagnostics,
        "shared_constrained_windows": sorted(constrained), "shared_windows": diagnostics, "shared_edges": overlaps,
        "sensor_anchors": 0, "independent_sensor_loads_before_scale_fit": 0})
    if len(constrained) != len(windows):
        raise ValueError("Default mocap/shared solve did not anchor the entire sequence; see scales.json")
    depth, good, labels = depth_owner(windows, scales, active, size)
    train_poses, train_K = inputs.poses[active], low_K[active]
    corrections, receipt = revisit.frame_log_scale_corrections(train_poses, train_K, depth, good, labels, diagnostics=True)
    refined = depth * np.exp(corrections).astype(np.float32)[:, None, None]
    dump(out / "revisit.json", {**receipt, "sensor_inputs": 0, "frame_id_to_log_scale_delta": dict(zip(active.tolist(), corrections.tolist()))})
    sensor = sensor_depth(survey, rows, inputs.poses, low_K, (h, w))
    train_sensor = sensor[active]
    neighbors = fusion.partners(train_poses)
    colors = [fusion.frame_image(inputs.paths[int(i)], h, w) for i in active]
    grid = tuple(x.ravel() for x in np.mgrid[:h:2, :w:2])
    routes = {"shared_off": (depth, good), "shared_on": (refined, good), "kinect_training": (train_sensor, train_sensor > 0)}
    clouds, fusion_reports = {}, {}
    for arm, (d, valid) in routes.items():
        clouds[arm], fusion_reports[arm] = generate_cloud(out, arm, d, valid, colors, train_poses, train_K, neighbors, grid)
    direct, heldout, panels = [], [], []
    for j, f in enumerate(active):
        for k, d in (("shared_off", depth), ("shared_on", refined)):
            direct.append(metrics(f, k + "_all", d[j], train_sensor[j]))
            direct.append(metrics(f, k + "_confidence", d[j], train_sensor[j], good[j]))
    base = sorted([r for r in direct if r["arm"] == "shared_off_all"], key=lambda r: r["abs_p50_m"])
    worsened = max((r for r in direct if r["arm"] == "shared_on_all"), key=lambda r:
                   r["abs_p50_m"] - next(q["abs_p50_m"] for q in base if q["frame_id"] == r["frame_id"]))
    for example in (base[len(base)//2], base[-1], worsened):
        f = example["frame_id"]
        local = int(np.searchsorted(active, f))
        rgb = cv2.resize(cv2.imread(str(inputs.paths[f])), (w, h), interpolation=cv2.INTER_AREA)
        panels.append(image_panel(rgb, (train_sensor[local], depth[local], refined[local]),
                                  ("Kinect in RGB frame", "VGGT shared", "VGGT shared + revisit"), f"Train RGB {f}"))
    cv2.imwrite(str(out / "depth_examples.jpg"), np.vstack(panels))
    for f in inputs.test:
        pose, ref = inputs.poses[f], sensor[f]
        projections = {k: z_buffer((points - pose[:3, 3]) @ pose[:3, :3], low_K[f], (h, w)) for k, points in clouds.items()}
        common = np.logical_and.reduce([d > 0 for d in projections.values()])
        for arm, d in projections.items():
            heldout.append(metrics(f, arm, d, ref))
            heldout.append(metrics(f, arm + "_common", d, ref, common))
    write_csv(out / "training_depth_vs_sensor.csv", direct)
    write_csv(out / "heldout_cloud_vs_sensor.csv", heldout)
    dump(out / "summary.json", {"trained": len(active), "holdout": len(inputs.test), "windows": len(windows),
         "frozen_kinect_band_m": COMPARE_BAND_M, "depth_resolution": [w, h], "units": "metric m",
         "sensor_to_rgb": "T_rgb_c2w^-1 @ T_depth_c2w then minimum camera-z per model pixel",
         "heldout": "train-only 2cm clouds projected into fixed held-out RGB poses by nearest pixel and minimum camera-z; no train points from holdout",
         "fusion": fusion_reports, "direct": summarize(direct), "heldout_cloud": summarize(heldout),
         "examples": {"median_shared_off": base[len(base)//2], "worst_shared_off": base[-1], "largest_revisit_regression": worsened},
         "depth_plan_sha256": digest(depth_folder / "windows.json"), "seconds": time.perf_counter() - start})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("depth", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    compare(a.run.resolve(strict=True), a.depth.resolve(strict=True), a.out.resolve())
