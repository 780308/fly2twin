"""Rebuild the Freiburg1 Room survey map from independently timed Kinect depth rays."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "study/phase2/2026-12-01/M6_navigation"))
from build_occupancy import endpoint_evidence, ray_evidence  # Legacy finite-ray traversal


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def qualified_frames(root, survey, transform, config):
    with (survey / "frames.csv").open() as handle:
        heldout = {row["depth"] for row in csv.DictReader(handle) if row["training"] == "False"}
    records = [line.split()[:2] for line in (root / "depth.txt").read_text().splitlines()
               if line.strip() and not line.startswith("#")]
    mocap = np.loadtxt(root / "groundtruth.txt")
    time = mocap[:, 0] - mocap[0, 0]
    query = np.array([float(t) for t, _ in records]) - mocap[0, 0]
    right = np.clip(np.searchsorted(time, query), 1, len(time) - 1)
    gap = time[right] - time[right - 1]
    inside = (query > time[0]) & (query < time[-1])
    posed = inside & (gap <= config["max_pose_gap_s"])
    open_frames = np.array([name not in heldout for _, name in records])
    keep = posed & open_frames
    poses = np.tile(np.eye(4), (keep.sum(), 1, 1))
    poses[:, :3, :3] = Slerp(time, Rotation.from_quat(mocap[:, 4:8]))(query[keep]).as_matrix()
    poses[:, :3, 3] = np.column_stack([np.interp(query[keep], time, xyz) for xyz in mocap[:, 1:4].T])
    return [(i, records[i], gap[i], pose) for i, pose in zip(np.flatnonzero(keep), transform @ poses)], {
        "indexed_depth_frames": len(records), "qualified_mocap_depth_frames": int(posed.sum()),
        "outside_mocap_bounds": int((~inside).sum()), "mocap_gap_too_large": int((inside & ~posed).sum()),
        "frozen_depth_holdout_count": len(heldout), "frozen_depth_holdout_qualified": int((posed & ~open_frames).sum()),
        "depth_frames_used": int(keep.sum()),
    }


def samples(raw, pose, intrinsics, stride, index, config):
    height, width = raw.shape
    x, y = np.meshgrid(np.arange(4 + index % stride, width - 4, stride),
                       np.arange(4 + index // stride % stride, height - 4, stride))

    def point(u, v):
        depth = raw[v, u].astype(np.float32) / 5000
        xyz = np.stack(((u - intrinsics[0, 2]) * depth / intrinsics[0, 0],
                        (v - intrinsics[1, 2]) * depth / intrinsics[1, 1], depth), axis=-1)
        return xyz @ pose[:3, :3].T + pose[:3, 3], depth

    xyz, z = point(x, y)
    lo, hi = config["optical_depth_range_m"]
    usable = (z >= lo) & (z <= hi)
    near_floor = usable & (abs(xyz[..., 2]) <= config["floor_endpoint_band_m"])
    xyz_f = xyz[near_floor]
    x, y = x[near_floor], y[near_floor]
    left, a = point(x - 4, y)
    right, b = point(x + 4, y)
    down, c = point(x, y - 4)
    up, d = point(x, y + 4)
    around = np.stack((z[near_floor], a, b, c, d), axis=-1)
    normals = np.cross(right - left, up - down)
    lengths = np.linalg.norm(normals, axis=-1)
    horizontal = ((around.min(axis=1) >= lo) & (around.max(axis=1) <= hi) &
                  (np.ptp(around, axis=1) <= .20) & (lengths > 1e-7))
    slopes = np.degrees(np.arccos(np.clip(abs(normals[:, 2]) / np.maximum(lengths, 1e-7), 0, 1)))
    supported = horizontal & (slopes <= config["max_floor_slope_deg"])
    return xyz[usable].astype("f4"), xyz_f[supported], slopes[supported], int(usable.sum()), z.size


def old_map(path):
    with np.load(path) as data:
        state, origin, cell = data["state_2d"], data["grid_origin_m"][:2], float(data["resolution_m"])
        radius, margin = (float(data[name]) for name in ("envelope_radius_m", "min_margin_m"))
    return {"origin_xy_m": origin.tolist(), "span_xy_m": (np.array(state.shape) * cell).tolist(),
            "shape": state.shape, "resolution_m": cell, "state_counts": counts(state),
            "envelope_radius_m": radius, "min_margin_m": margin, "sha256": digest(path)}


def counts(grid):
    return {name: int(np.count_nonzero(grid == value)) for name, value in
            (("unknown", -1), ("free", 0), ("occupied", 1))}


def read_native_depth(root, name):
    path = root / name
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.dtype != np.uint16 or raw.shape != (480, 640):
        raise ValueError(f"Invalid native Kinect depth {path}")
    return raw


def build(survey_dir, config, output, *, raw=None, safety=None, historical_costmap=None, observations=None):
    cfg = json.loads(config.read_text())
    survey = json.loads((survey_dir / "survey.json").read_text())
    if survey["metric_registration_gate"] != "PASS":
        raise ValueError("Frozen survey metric registration must pass")
    root = Path(survey["dataset_root"]) if raw is None else raw.resolve(strict=True)
    with np.load(survey_dir / "survey.npz") as arrays:
        transform = arrays["T_world_from_mocap"]
    if observations is None:
        records, summary = qualified_frames(root, survey_dir, transform, cfg)
    else:
        records, summary = observations[0], dict(observations[1])
    output.mkdir()
    cell = cfg["resolution_m"]
    ray_sets, floor_sets, slopes, origins, readback = [], [], [], [], []
    for i, (time, name), gap, pose in records:
        path = root / name
        depth = read_native_depth(root, name)
        endpoint, floor, slope, valid, total = samples(
            depth, pose, np.array(survey["TUM_recommended_ros_default_K"]), cfg["pixel_stride"], i, cfg)
        ray_sets.append(endpoint)
        floor_sets.append(floor)
        slopes.append(slope)
        origins.append(pose[:3, 3])
        readback.append([i, time, name, len(endpoint), valid / total, len(floor), float(gap), digest(path)])
    camera = np.asarray(origins)
    endpoints = np.concatenate(ray_sets)
    packet = np.repeat(np.arange(len(ray_sets), dtype="u2"), [len(rays) for rays in ray_sets])
    origin = np.floor(np.minimum(endpoints.min(axis=0), camera.min(axis=0)) / cell) * cell - cell
    upper = np.ceil(np.maximum(endpoints.max(axis=0), camera.max(axis=0)) / cell) * cell + cell
    shape = tuple(np.rint((upper - origin) / cell).astype(int).tolist())
    hit = endpoint_evidence(endpoints, packet, shape, origin, cell)
    measured = hit >= cfg["occupied_min_frames"]
    ray_origins = camera.astype("f4")[packet]
    free, stopped = ray_evidence(ray_origins, endpoints, packet, hit, measured, origin, cell)
    state = np.full(shape, -1, dtype="i1")
    state[free >= cfg["free_min_frames"]] = 0
    state[measured] = 1

    floor_points = np.concatenate(floor_sets)
    floor_packet = np.repeat(np.arange(len(floor_sets), dtype="u2"), [len(points) for points in floor_sets])
    xy = np.floor((floor_points[:, :2] - origin[:2]) / cell).astype(int)
    flat = np.ravel_multi_index(xy.T, shape[:2])
    frame_cell = np.unique(np.column_stack((flat, floor_packet)), axis=0)
    floor_count = np.bincount(frame_cell[:, 0], minlength=np.prod(shape[:2])).reshape(shape[:2])
    point_count = np.bincount(flat, minlength=np.prod(shape[:2])).reshape(shape[:2])
    floor_z = np.full(shape[:2], np.nan)
    floor_slope = floor_z.copy()
    point_mask = point_count > 0
    floor_z[point_mask] = np.bincount(flat, weights=floor_points[:, 2], minlength=point_count.size
                                     ).reshape(shape[:2])[point_mask] / point_count[point_mask]
    floor_slope[point_mask] = np.bincount(flat, weights=np.concatenate(slopes), minlength=point_count.size
                                         ).reshape(shape[:2])[point_mask] / point_count[point_mask]
    supported = floor_count >= cfg["floor_min_frames"]
    # Z=0 is the independently surveyed floor plane, whose local measured
    # support and height statistics are retained per XY cell.
    z_bottom = origin[2] + np.arange(shape[2]) * cell
    body_lo, body_hi = cfg["clearance_band_above_floor_m"]
    bands = (z_bottom + cell > body_lo + 1e-8) & (z_bottom < body_hi - 1e-8)
    occupied = (state[..., bands] == 1).any(axis=2)
    seen_free = (state[..., bands] == 0).all(axis=2)
    nav = np.full(shape[:2], -1, dtype="i1")
    nav[seen_free & supported] = 0
    nav[occupied] = 1
    assert not np.any((state == 0) & (hit > 0))
    assert np.all(supported[nav == 0]) and np.all(seen_free[nav == 0])
    old = old_map(historical_costmap) if historical_costmap is not None else None
    if safety is None:
        safety = old
    radius, margin = (float(safety[key]) for key in ("envelope_radius_m", "min_margin_m"))
    clearance = np.maximum(0., ndimage.distance_transform_edt(np.pad(nav == 0, 1))[1:-1, 1:-1]
                           * cell - cell / np.sqrt(2)) - radius
    center = (nav == 0) & (clearance >= margin + cfg["planning_reserve_m"])
    labels, _ = ndimage.label(center)
    headroom = np.full(shape[:2], np.nan)
    active = supported.copy()
    for layer in np.flatnonzero(z_bottom >= -1e-8):
        active &= state[..., layer] == 0
        headroom[active] = z_bottom[layer] + cell
    obstacle_bottom = np.min(np.where((state == 1) & (z_bottom >= body_lo - cell / 2),
                                      z_bottom, np.inf), axis=-1)
    obstacle_bottom[~np.isfinite(obstacle_bottom)] = np.nan
    np.savez_compressed(output / "observed_free_map.npz", state=state, state_2d=nav, hit_frames=hit,
                        free_frames=free, floor_evidence_frames=floor_count, floor_z_m=floor_z,
                        floor_slope_deg=floor_slope, headroom_observed_m=headroom,
                        lowest_obstacle_z_m=obstacle_bottom, body_band=bands, grid_origin_m=origin,
                        resolution_m=cell, camera_xyz_m=camera, T_world_from_mocap=transform)
    np.savez_compressed(output / "conservative_navigation_map.npz", state_2d=nav, grid_origin_m=origin,
                        resolution_m=cell, envelope_radius_m=radius, min_margin_m=margin,
                        center_clearance_m=clearance, center_allowed=center, components=labels)
    with (output / "input_depth_manifest.csv").open("x") as handle:
        writer = csv.writer(handle)
        writer.writerow(("raw_depth_id", "time_s", "depth_file", "valid_rays", "valid_fraction",
                         "horizontal_floor_rays", "pose_gap_s", "sha256"))
        writer.writerows(readback)
    inputs = {"survey_frames": survey_dir / "frames.csv", "survey": survey_dir / "survey.npz",
              "survey_parameters": survey_dir / "survey.json", "config": config}
    if observations is None:
        inputs.update(depth_index=root / "depth.txt", groundtruth=root / "groundtruth.txt",
                      accelerometer=root / "accelerometer.txt")
    else:
        inputs["mapping"] = survey_dir / "mapping.npz"
    for name, path in inputs.items():
        summary.setdefault("input_sha256", {})[name] = digest(path)
    summary.update({"frame": "metric right-handed Z-up" if observations is not None else "frozen TUM survey world, metric right-handed Z-up",
                    "config": cfg, "camera_bounds_m": [camera.min(0).tolist(), camera.max(0).tolist()],
                    "depth_endpoint_bounds_m": [endpoints.min(0).tolist(), endpoints.max(0).tolist()],
                    "grid_origin_m": origin.tolist(), "grid_shape": shape, "state_3d": counts(state),
                    "state_2d": counts(nav), "qualified_rays": len(endpoints), "rays_blocked_by_repeated_hit_voxel": stopped,
                    "valid_ray_fraction_by_frame_p05_p50_p95": np.quantile([row[4] for row in readback], [.05, .5, .95]).tolist(),
                    "horizontal_floor_endpoints": len(floor_points), "repeated_floor_cells": int(supported.sum()),
                    "center_components_at_reserve": sorted(np.bincount(labels.ravel())[1:].tolist(), reverse=True),
                    "body_band_voxel_bottoms_m": z_bottom[bands].tolist(),
                    "depth_manifest_sha256": digest(output / "input_depth_manifest.csv")})
    if old is not None:
        summary["historical_costmap"] = old
    if raw is not None:
        summary["raw_root_resolved"] = str(root)
        summary["safety"] = safety
    (output / "map_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def run(args):
    build(args.survey, args.config, args.output, historical_costmap=args.historical_costmap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("survey", "historical_costmap", "config", "output"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
