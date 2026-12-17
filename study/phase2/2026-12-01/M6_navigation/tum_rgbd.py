"""Prepare TUM RGB-D fr1_room using mocap interpolation and measured metric Kinect depth."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation, Slerp


K = np.array([[525., 0., 319.5], [0., 525., 239.5], [0., 0., 1.]])


def list_frames(root, index_name):
    rows = [line.split()[:2] for line in (root / index_name).read_text().splitlines()
            if line and not line.startswith("#")]
    return np.array([float(time) for time, _ in rows]), [f for _, f in rows]


def associate(root):
    rgb_t, rgb = list_frames(root, "rgb.txt")
    depth_t, depth = list_frames(root, "depth.txt")
    mocap = np.loadtxt(root / "groundtruth.txt")
    assert np.all(np.diff(mocap[:, 0]) > 0)
    start = mocap[0, 0]
    trajectory_time = mocap[:, 0] - start
    rotations = Slerp(trajectory_time, Rotation.from_quat(mocap[:, 4:8]))
    records, rgb_poses, depth_poses = [], [], []
    depth_used = set()
    for source_idx in range(0, len(rgb), 3):
        timestamp = rgb_t[source_idx]
        bracket = np.searchsorted(depth_t, timestamp)
        neighboring = np.clip(np.array([bracket - 1, bracket]), 0, len(depth_t) - 1)
        depth_idx = neighboring[np.argmin(abs(depth_t[neighboring] - timestamp))]
        if np.abs(depth_t[depth_idx] - timestamp) > .025 or depth_idx in depth_used:
            continue
        query = np.array([timestamp, depth_t[depth_idx]]) - start
        if query.min() <= trajectory_time[0] or query.max() >= trajectory_time[-1]:
            continue
        right = np.searchsorted(trajectory_time, query)
        gaps = trajectory_time[right] - trajectory_time[right - 1]
        if gaps.max() > .040:
            continue
        T = np.repeat(np.eye(4)[None], 2, axis=0)
        T[:, :3, :3] = rotations(query).as_matrix()
        T[:, :3, 3] = np.column_stack([np.interp(query, trajectory_time, axis) for axis in mocap[:, 1:4].T])
        rgb_poses.append(T[0])
        depth_poses.append(T[1])
        records.append(dict(frame_id=len(records), rgb=rgb[source_idx], depth=depth[depth_idx], raw_index=source_idx,
                            rgb_s=timestamp, depth_s=depth_t[depth_idx], pose_gap_s=float(gaps.max()),
                            training=(len(records) % 5 != 2)))
        depth_used.add(depth_idx)
    return records, np.array(rgb_poses), np.array(depth_poses)


def read_depth(root, row):
    depth = cv2.imread(str(root / row["depth"]), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.dtype != np.uint16 or depth.shape != (480, 640):
        raise ValueError(f"Invalid native depth {row['depth']}")
    return depth


def projective_samples(z, pose, pixel_stride, index):
    x, y = np.meshgrid(np.arange(index % pixel_stride, 640, pixel_stride),
                       np.arange(index // pixel_stride % pixel_stride, 480, pixel_stride))
    z = z[y, x].astype(np.float32) / 5000
    good = (z >= .50) & (z <= 6.0)
    optical = np.stack(((x - K[0, 2]) * z / K[0, 0], (y - K[1, 2]) * z / K[1, 1], z), axis=-1)
    return optical[good] @ pose[:3, :3].T + pose[:3, 3]


def horizontal_samples(raw, pose, pixel_stride, index):
    x, y = np.meshgrid(np.arange(5 + index % pixel_stride, 635, pixel_stride),
                       np.arange(5 + index // pixel_stride % pixel_stride, 475, pixel_stride))

    def point(px, py):
        d = raw[py, px].astype(np.float64) / 5000
        position = np.stack(((px - K[0, 2]) * d / K[0, 0], (py - K[1, 2]) * d / K[1, 1], d), axis=-1)
        return position @ pose[:3, :3].T + pose[:3, 3], d

    center, middle = point(x, y)
    left, a = point(x - 4, y)
    right, b = point(x + 4, y)
    bottom, c = point(x, y - 4)
    top, d = point(x, y + 4)
    samples = np.stack((middle, a, b, c, d), axis=-1)
    normals = np.cross(right - left, top - bottom)
    length = np.linalg.norm(normals, axis=-1)
    keep = ((samples.min(axis=-1) >= .50) & (samples.max(axis=-1) <= 6.) &
            (np.ptp(samples, axis=-1) <= .20) & (length > 1e-7) &
            (abs(normals[..., 2]) >= np.cos(np.radians(15.)) * length))
    return center[keep]


def fit_floor(root, rows, poses, train, heldout, segmenter=None):
    samples = np.vstack([projective_samples(read_depth(root, rows[i]), poses[i], 14, i) for i in train])
    center = np.median(poses[train, :3, 3], axis=0)
    # Kinect records nearly horizontal rotations in the office. The calibrated
    # motion-capture frame has Z as its near-vertical coordinate, cross-checked
    # below using the floor and the lateral spread of the hand-held path.
    amplitude = np.ptp(poses[:, :3, 3], axis=0)
    lower = samples[(samples[:, 2] <= center[2] - .55) & (samples[:, 2] > center[2] - 2.3)]
    o3d.utility.random.seed(42)
    candidates = []
    remaining = lower
    for _ in range(5):
        if segmenter is None:
            cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(remaining))
            plane, inliers = cloud.segment_plane(.025, 3, 3000)
        else:
            plane, inliers = segmenter(remaining)
        plane *= 1 if plane[2] >= 0 else -1
        camera_height = float(plane[:3] @ center + plane[3])
        angle = float(np.degrees(np.arccos(np.clip(plane[2] / np.linalg.norm(plane[:3]), -1, 1))))
        if angle <= 10 and .8 <= camera_height <= 2.1 and len(inliers) >= 1000:
            candidates.append((camera_height, len(inliers), plane))
        remaining = np.delete(remaining, inliers, axis=0)
        if len(remaining) < 1000:
            break
    if not candidates:
        raise RuntimeError("No sufficiently supported floor candidate below the mocap trajectory")
    best_support = max(number for _, number, _ in candidates)
    _, floor_support, plane = max((row for row in candidates if row[1] >= .12 * best_support),
                                   key=lambda row: row[0])
    normal = plane[:3] / np.linalg.norm(plane[:3])
    angle = float(np.degrees(np.arccos(np.clip(normal[2], -1, 1))))
    R, _ = Rotation.align_vectors([[0., 0., 1.]], [normal])
    level = np.eye(4)
    level[:3, :3] = R.as_matrix()
    translated = R.apply(center)
    level[:3, 3] = [-translated[0], -translated[1], plane[3] / np.linalg.norm(plane[:3])]
    raw_samples = np.vstack([projective_samples(read_depth(root, rows[i]), poses[i], 12, i) for i in heldout])
    heldout_samples = np.vstack([horizontal_samples(read_depth(root, rows[i]), poses[i], 12, i) for i in heldout])

    def candidate_errors(points):
        test_z = (points @ level[:3, :3].T + level[:3, 3])[:, 2]
        return np.abs(test_z[np.abs(test_z) <= .12])

    floor_held = candidate_errors(heldout_samples)
    floor_band_only = candidate_errors(raw_samples)
    info = {
        "mocap_to_z_up_floor": level.tolist(), "mocap_camera_extent_m": amplitude.tolist(),
        "train_points": len(samples), "lower_point_candidates": len(lower), "floor_fit_support": floor_support,
        "horizontal_plane_candidates": [{"height_from_camera_m": h, "support": k, "plane": p.tolist()}
                                        for h, k, p in candidates],
        "floor_relative_to_mocap_vertical_deg": angle, "mocap_floor_plane": plane.tolist(),
        "fit_median_camera_height_m": float((level @ np.r_[center, 1])[2]),
        "heldout_floor_band_m": .12, "heldout_floor_samples": len(floor_held),
        "heldout_floor_filter": "4px local depth normals, 15 deg to up and 20cm discontinuity limit",
        "heldout_floor_band_only_samples": len(floor_band_only),
        "heldout_floor_band_only_abs_error_m_p50_p90_p95": np.percentile(floor_band_only, [50, 90, 95]).tolist(),
        "heldout_floor_abs_error_m_p50_p90_p95": np.percentile(floor_held, [50, 90, 95]).tolist(),
    }
    if (angle > 10 or floor_support < 1000 or len(floor_held) < 300 or
            info["heldout_floor_abs_error_m_p50_p90_p95"][2] > .08):
        raise RuntimeError(f"RGB-D floor-supported gate failed: {info}")
    return level, info


def nearest_mesh_depth(mesh, root, rows, poses, holdout):
    positions_x, positions_y = np.meshgrid(np.arange(3, 640, 8), np.arange(3, 480, 8))
    xy = np.stack(((positions_x - K[0, 2]) / K[0, 0], (positions_y - K[1, 2]) / K[1, 1],
                   np.ones_like(positions_x)), axis=-1).reshape(-1, 3)
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    checks = []
    for i in holdout:
        gt = read_depth(root, rows[i])[positions_y, positions_x].ravel().astype(np.float32) / 5000
        rays = np.column_stack((np.broadcast_to(poses[i, :3, 3], xy.shape), xy @ poses[i, :3, :3].T))
        z = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)), nthreads=4)["t_hit"].numpy()
        valid = (gt >= .5) & (gt <= 6.)
        both = valid & np.isfinite(z)
        err = abs(z[both] - gt[both])
        p50, p90 = np.percentile(err, [50, 90]).tolist() if len(err) else (None, None)
        checks.append(dict(frame_id=int(i), measured_pixels=int(valid.sum()), paired_pixels=int(both.sum()),
                           absolute_z_error_m_p50=p50, absolute_z_error_m_p90=p90))
    return checks


def gravity_observation(root, world_from_mocap):
    mocap = np.loadtxt(root / "groundtruth.txt")
    accel = np.loadtxt(root / "accelerometer.txt")
    lengths = np.linalg.norm(accel[:, 1:], axis=1)
    valid = ((accel[:, 0] >= mocap[0, 0]) & (accel[:, 0] <= mocap[-1, 0]) & (abs(lengths - 9.81) < .60))
    samples = accel[valid][::6]
    times = mocap[:, 0] - mocap[0, 0]
    mocap_at = Slerp(times, Rotation.from_quat(mocap[:, 4:]))(samples[:, 0] - mocap[0, 0])
    block = len(samples) // 2
    options = []
    for order in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            candidate = np.diag(signs) @ np.eye(3)[list(order)]
            if np.linalg.det(candidate) < 0:
                continue
            world = mocap_at.apply(samples[:, 1:] @ candidate.T)
            angles = np.degrees(np.arccos(np.clip(world[:, 2] / np.linalg.norm(world, axis=1), -1, 1)))
            options.append((float(np.median(angles[:block])), candidate, world, angles))
    options.sort(key=lambda entry: entry[0])
    train_error, matrix, forces, errors = options[0]
    median_holdout = np.median(forces[block:], axis=0)
    gravity = -(world_from_mocap[:3, :3] @ median_holdout)
    gravity_angle = float(np.degrees(np.arccos(np.clip(-gravity[2] / np.linalg.norm(gravity), -1, 1))))
    p50, p90 = np.percentile(errors[block:], [50, 90]).tolist()
    assert p90 < 12 and gravity_angle < 8 and options[1][0] >= 2.5 * train_error
    return {"accel_axis_search": "24 proper signed permutations, first time half selects, second half verifies",
            "accelerometer_to_optical_axis_matrix": matrix.tolist(), "selected_train_p50_deg": train_error,
            "runner_up_train_p50_deg": options[1][0], "fit_samples": block, "heldout_samples": len(samples) - block,
            "heldout_angles_to_mocap_up_deg_p50_p90": [p50, p90], "world_gravity_from_accel_m_s2": gravity.tolist(),
            "gravity_floor_normal_angle_deg": gravity_angle, "acceptance": "PASS"}


def run(root, out, segmenter=None):
    out.mkdir(exist_ok=False, parents=True)
    cv2.setNumThreads(2)
    rows, rgb_c2w, depth_c2w = associate(root)
    train = np.flatnonzero([r["training"] for r in rows])
    holdout = np.setdiff1d(np.arange(len(rows)), train)
    if len(train) < 300 or len(holdout) < 50:
        raise RuntimeError(f"Only {len(train)} training and {len(holdout)} held-out frames")
    level, floor = fit_floor(root, rows, depth_c2w, train, holdout, segmenter)
    floor["gravity_observation"] = gravity_observation(root, level)
    rgb_c2w = level @ rgb_c2w
    depth_c2w = level @ depth_c2w
    camera = o3d.camera.PinholeCameraIntrinsic(640, 480, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    voxel = .025
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel, sdf_trunc=.080, color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    from recon.depth.backends import plan_windows
    windows = plan_windows(train.tolist(), first=40, new=30, overlap=10)
    ordered = [i for window in windows for i in window["new"]]
    assert np.array_equal(ordered, train)
    (out / "windows.json").write_text(json.dumps(dict(windows=windows, scale_per_window=1.0,
                                      scale_source="calibrated RGB-D, no per-window fitting",
                                      overlap="matched in common mocap frame; fuse each measurement once"), indent=2) + "\n")
    ranges = []
    for i in ordered:
        row = rows[i]
        depth = read_depth(root, row)
        depth[depth < 2500] = 0
        bgr = cv2.imread(str(root / row["rgb"]), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb), o3d.geometry.Image(depth), depth_scale=5000., depth_trunc=6.,
            convert_rgb_to_intensity=False)
        volume.integrate(rgbd, camera, np.linalg.inv(depth_c2w[i]))
        ranges.append(float((depth > 0).mean()))
    surface = volume.extract_triangle_mesh()
    surface.compute_vertex_normals()
    assert len(surface.triangles) > 1000 and o3d.io.write_triangle_mesh(str(out / "registered_rgbd_tsdf.ply"), surface)
    cloud = volume.extract_point_cloud().voxel_down_sample(.033)
    assert len(cloud.points) > 1000
    o3d.io.write_point_cloud(str(out / "init_cloud.ply"), cloud)
    stats = nearest_mesh_depth(surface, root, rows, depth_c2w, holdout)
    with (out / "heldout_depth.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=stats[0].keys())
        writer.writeheader()
        writer.writerows(stats)
    with (out / "frames.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    np.savez(out / "survey.npz", K=K, rgb_c2w=rgb_c2w, depth_c2w=depth_c2w, train=train, holdout=holdout,
             points=np.asarray(cloud.points).astype(np.float32), colors=np.asarray(cloud.colors).astype(np.float32),
             T_world_from_mocap=level)
    p50 = float(np.median([r["absolute_z_error_m_p50"] for r in stats if r["paired_pixels"] >= 100]))
    p90 = float(np.median([r["absolute_z_error_m_p90"] for r in stats if r["paired_pixels"] >= 100]))
    coverage = sum(r["paired_pixels"] for r in stats) / sum(r["measured_pixels"] for r in stats)
    report = {
        "dataset_root": str(root.resolve()), "scene": "TUM RGB-D freiburg1_room",
        "frame_role": "training for TSDF and Gaussian; every fifth sample reserved before fusion",
        "train_frames": len(train), "holdout_frames": len(holdout), "max_rgb_depth_skew_s": .025, "max_pose_gap_s": .040,
        "actual_rgb_depth_skew_p50_p95_max_s": np.percentile([abs(r["rgb_s"] - r["depth_s"]) for r in rows],
                                                            [50, 95, 100]).tolist(),
        "actual_pose_gap_p50_p95_max_s": np.percentile([r["pose_gap_s"] for r in rows], [50, 95, 100]).tolist(),
        "units": "m", "depth": "registered Kinect optical-z PNG divided by 5000, native metric scale 1.0",
        "TUM_recommended_ros_default_K": K.tolist(),
        "training_surface": {"triangles": len(surface.triangles), "colored_points": len(cloud.points),
                             "tsdf_voxel_m": voxel, "tsdf_truncation_m": .080, "train_finite_pixel_median": float(np.median(ranges))},
        "floor": floor, "heldout_projective_median_of_frame_p50_m": p50, "heldout_projective_median_of_frame_p90_m": p90,
        "heldout_projective_coverage": coverage,
        "metric_registration_gate": "PASS" if coverage >= .60 and p50 <= .060 and p90 <= .20 else "FAILED"
    }
    (out / "survey.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.dataset, args.out)
