"""Re-triangulate historical visual tracks and score against original LiDAR returns."""
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

from common import PREP, pct
from outdoor_sources import make_pose, sample_pose

POLYCAM_SOURCE = PREP / "source_snapshot/src"
sys.path.insert(0, str(POLYCAM_SOURCE))
from real2sim.geometry.polynomial_camera import PolynomialCamera

DISTANCE_BANDS = (("0.5–3", .5, 3.), ("3–8", 3., 8.), ("8–20", 8., 20.))
MAX_TIME_NS = 350_000_000
RAW_CELL_M = .025
FRAME_SIZE = 1024


def observation_rays(images, parameters):
    calibration = PolynomialCamera(parameters, 3504, 4672)
    for frame in images.values():
        obs = frame["obs"]
        # COLMAP keypoints are in pixel-centre +0.5 convention; factory pixels use array indices.
        rays, valid = calibration.unproject(np.column_stack((obs["x"], obs["y"])) - .5)
        frame["rays"] = rays
        frame["ray_ok"] = valid


def pixel_xy(rays, k):
    with np.errstate(divide="ignore", invalid="ignore"):
        return rays[:, :2] / rays[:, 2:] * k[:2] + k[2:]


def _solve_tracks(pid, centres, rays):
    ids, inverse, counts = np.unique(pid, return_inverse=True, return_counts=True)
    keep = counts[inverse] >= 2
    ids, inverse, counts = np.unique(pid[keep], return_inverse=True, return_counts=True)
    centres, rays = centres[keep], rays[keep]
    if not ids.size:
        return ids, np.empty((0, 3))
    block = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    lhs = np.zeros((len(ids), 3, 3))
    rhs = np.zeros((len(ids), 3))
    np.add.at(lhs, inverse, block)
    np.add.at(rhs, inverse, (block @ centres[:, :, None])[:, :, 0])
    aligned = np.linalg.eigvalsh(lhs)[:, 0] / counts >= .0001
    points = np.full_like(rhs, np.nan)
    points[aligned] = np.linalg.solve(lhs[aligned], rhs[aligned])
    displacements = points[inverse] - centres
    dot = np.sum(displacements * rays, axis=1)
    angle = np.arctan2(np.linalg.norm(np.cross(displacements, rays), axis=1), dot)
    max_error = np.zeros(len(ids))
    np.maximum.at(max_error, inverse, np.nan_to_num(angle, nan=np.inf))
    good = aligned & (max_error <= np.deg2rad(.6))
    return ids[good], points[good]


def triangulate(train_poses, images):
    obs, centers, rays = [], [], []
    for number, pose in train_poses.items():
        frame = images["left", number]
        valid = frame["ray_ok"]
        obs.append(frame["obs"]["pid"][valid])
        r = frame["rays"][valid] @ pose[:3, :3].T
        rays.append(r)
        centers.append(np.broadcast_to(pose[:3, 3], r.shape))
    return _solve_tracks(np.concatenate(obs), np.concatenate(centers), np.concatenate(rays))


def localize(pose_prior, retriangulation, observed, k):
    """Trajectory-guided PnP with the precomputed metric visual map, no LiDAR scoring data."""
    ids, points = retriangulation
    _, obs_idx, point_idx = np.intersect1d(observed["obs"]["pid"], ids, return_indices=True)
    rays = observed["rays"][obs_idx]
    uv = pixel_xy(rays, k)
    ok = (observed["ray_ok"][obs_idx] & (rays[:, 2] > 0)
          & np.isfinite(uv).all(axis=1) & (uv >= 0).all(axis=1) & (uv < FRAME_SIZE).all(axis=1))
    pts, uv = points[point_idx[ok]], uv[ok]
    if len(pts) < 12:
        return None, len(pts), 0, "insufficient_train_track_matches"
    cam = np.linalg.inv(pose_prior)
    intr = np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1.]])
    cv2.setRNGSeed(322)
    ok, r, t, inlier = cv2.solvePnPRansac(
        pts, uv, intr, None,
        cv2.Rodrigues(cam[:3, :3])[0], cam[:3, 3].copy(),
        useExtrinsicGuess=True, iterationsCount=200, reprojectionError=3., confidence=.999,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    count = len(inlier) if inlier is not None else 0
    if not ok or count < 12:
        return None, len(pts), count, "pnp_consensus_below_12"
    pose = np.linalg.inv(make_pose(cv2.Rodrigues(r)[0], t.ravel()))
    return pose, len(pts), count, "pose_available"


def world_echoes(scans, time, lio, body_lidar):
    echoes, scan_stats = [], []
    for header, (seq, base, p) in sorted(scans.items()):
        # Packet Header is the common device clock. Per-return offsets deskew the strip.
        point_time = header + p["offset"].astype(np.int64)
        if point_time[-1] < time - MAX_TIME_NS or point_time[0] > time + MAX_TIME_NS:
            continue
        coords = np.column_stack((p["x"], p["y"], p["z"]))
        d = np.linalg.norm(coords, axis=1)
        good = (np.isfinite(coords).all(axis=1) & (d >= .5) & (d <= 60)
                & ((p["tag"] & 0x30) == 0) & (np.abs(point_time-time) <= MAX_TIME_NS))
        poses, valid, _ = sample_pose(lio, point_time[good], 220_000_000)
        body = coords[good] @ body_lidar[:3, :3].T + body_lidar[:3, 3]
        points = (poses[:, :3, :3] @ body[:, :, None])[:, :, 0] + poses[:, :3, 3]
        echoes.append(points[valid])
        scan_stats.append((seq, header, base, len(p), int(good.sum()), int(valid.sum())))
    if not echoes or not any(len(p) for p in echoes):
        return np.empty((0, 3)), scan_stats
    combined = np.concatenate(echoes)
    _, selected = np.unique(np.floor(combined / RAW_CELL_M).astype("i4"), axis=0, return_index=True)
    return combined[selected], scan_stats


def visible_echoes(cloud, pose, k):
    cam = (cloud - pose[:3, 3]) @ pose[:3, :3]
    dust = (cam[:, 2] > .15) & (np.linalg.norm(cam, axis=1) <= 23.)
    cloud, cam = cloud[dust], cam[dust]
    uv = pixel_xy(cam, k)
    inside = (uv >= 0).all(axis=1) & (uv < FRAME_SIZE).all(axis=1)
    cloud, uv, cam = cloud[inside], uv[inside], cam[inside]
    # 4 px cells keep only the front layer. Multiple nearby returns allow a local plane.
    ix, iy = (uv.astype("i4") // 4).T
    cell_id = ix + iy * (FRAME_SIZE // 4)
    nearest = np.full((FRAME_SIZE // 4)**2, np.inf)
    np.minimum.at(nearest, cell_id, cam[:, 2])
    keep = cam[:, 2] <= nearest[cell_id] + .12
    return cloud[keep], uv[keep], int(np.isfinite(nearest).sum()), len(cloud)


def measured_planes(observed, cloud, echo_uv, pose, k):
    rays = observed["rays"]
    uv = pixel_xy(rays, k)
    valid = (observed["ray_ok"] & (rays[:, 2] > 0)
             & np.isfinite(uv).all(axis=1) & (uv >= 0).all(axis=1) & (uv < FRAME_SIZE).all(axis=1))
    plane_centres = np.full_like(rays, np.nan)
    plane_normal = np.full_like(rays, np.nan)
    distances = np.full(len(rays), np.nan)
    state = np.full(len(rays), "outside_virtual_FOV", dtype="U28")
    state[valid] = "no_echo_within_6px"
    if not len(cloud):
        return uv, state, plane_centres, plane_normal, distances
    tree = cKDTree(echo_uv)
    # Prefer nearest image return. Fit a plane only within the metric neighbourhood of that return.
    near, which = tree.query(uv[valid], distance_upper_bound=6)
    metric = cKDTree(cloud)
    for i, radius, echo_idx in zip(np.flatnonzero(valid), near, which):
        if not np.isfinite(radius):
            continue
        hit = cloud[echo_idx]
        candidate = metric.query_ball_point(hit, .35)
        state[i] = "no_local_lidar_plane"
        if len(candidate) < 8:
            continue
        support = cloud[candidate]
        p0 = support.mean(axis=0)
        _, s, vt = np.linalg.svd(support - p0, full_matrices=False)
        n = vt[-1]
        uncertainty = np.percentile(np.abs((support - p0) @ n), 95)
        if s[1]/np.sqrt(len(support)) < .025 or uncertainty > .06:
            continue
        ray = pose[:3, :3] @ rays[i]
        denom = n @ ray
        if abs(denom) < .20:
            state[i] = "grazing_local_plane"
            continue
        distance = ((p0 - pose[:3, 3]) @ n) / denom
        target = pose[:3, 3] + distance * ray
        if distance <= 0 or np.linalg.norm(target - hit) > .25:
            state[i] = "outside_measured_patch"
            continue
        plane_centres[i], plane_normal[i], distances[i] = p0, n, distance
        state[i] = "supported_plane"
    return uv, state, plane_centres, plane_normal, distances


def score_surface(number, group, arm, pose, candidates, observed, measurement, ref_pose):
    uv, state, centres, normals, distances = measurement
    ids, points = candidates
    _, obs_idx, points_idx = np.intersect1d(observed["obs"]["pid"], ids, return_indices=True)
    found = np.full((len(state), 3), np.nan)
    found[obs_idx] = points[points_idx]
    visual_supported = np.isfinite(found).all(axis=1)
    in_view = state != "outside_virtual_FOV"
    patch = state == "supported_plane"
    candidate_calc = visual_supported & in_view
    paired = visual_supported & patch
    residual = np.full(len(state), np.nan)
    residual[paired] = np.abs(np.sum((found[paired] - centres[paired]) * normals[paired], axis=1))
    signed_depth_delta = np.full(len(state), np.nan)
    directions = observed["rays"][paired] @ ref_pose[:3, :3].T
    signed_depth_delta[paired] = (
        np.sum((found[paired] - ref_pose[:3, 3]) * directions, axis=1) - distances[paired]
    )
    suspect = paired & (np.abs(signed_depth_delta) > .30)
    # Keep suspected occlusions in the residual distribution and expose the flag independently.
    pose_projected = np.full(len(state), np.nan)
    if pose is not None:
        cam = (found[candidate_calc] - pose[:3, 3]) @ pose[:3, :3]
        good = cam[:, 2] > 0
        rows = np.flatnonzero(candidate_calc)[good]
        pose_projected[rows] = np.linalg.norm(pixel_xy(cam[good], observed["virtual_K"]) - uv[rows], axis=1)
    detailed = {"track_id": observed["obs"]["pid"], "uv": uv, "state": state, "reference_distance_m": distances,
                "visual_point_available": visual_supported, "surface_residual_m": residual, "range_delta_m": signed_depth_delta,
                "suspect_occlusion": suspect, "reprojection_px": pose_projected}
    result = []
    for title, low, high in DISTANCE_BANDS:
        band = (distances >= low) & (distances < high)
        e = residual[band & paired]
        stats = pct(e)
        result.append({
            "frame": number, "group": group, "arm": arm, "band_m": title,
            "frame_status": "measured_ray_and_candidate_accounted",
            "historical_tracks": len(state), "tracks_in_virtual_FOV": int(in_view.sum()),
            "without_measured_plane": int((in_view & ~patch).sum()),
            "fit_map_tracks_in_FOV": int(candidate_calc.sum()),
            "observed_plane_tracks_in_band": int(band.sum()), "real_match_count": len(e),
            "p50_m": stats[0] if stats else None, "p95_m": stats[1] if stats else None,
            "suspected_occlusion_count": int((band & suspect).sum()),
            "suspected_occlusion_fraction": float(suspect[band & paired].mean()) if len(e) else None,
            "out_of_3d_candidate_no_error_reported": int((band & ~paired).sum()),
        })
    return result, detailed
