"""Build repeatable 3D SIFT landmarks from the authorized high-view RGB-D."""

from collections import defaultdict
from itertools import combinations
from time import perf_counter

import cv2
import numpy as np


FEATURE_SETTINGS = {
    "sift_features": 2048,
    "ratio": .75,
    "pair_min_center_m": .15,
    "pair_max_center_m": 1.5,
    "pair_max_axis_deg": 90.,
    "pair_neighbors": 4,
    "pair_error_m": .08,
    "pair_reprojection_px": 3.,
    "support_min_angle_deg": 3.,
    "feature_voxel_m": .10,
    "surface_stride_px": 4,
    "surface_voxel_m": .05,
    "visibility_bin_px": 4,
    "visibility_tolerance_m": .15,
    "depth_m": [.5, 6.],
    "grid": [4, 4],
    "cell_cap": 3.,
}


def world_points(uv, z, pose, k):
    xy = (uv - k[:2, 2]) / np.diag(k)[:2]
    rays = np.column_stack((xy, np.ones(len(xy))))
    return (rays * z[:, None]) @ pose[:3, :3].T + pose[:3, 3]


def image_points(points, pose, k):
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    uv = local[:, :2] / np.maximum(local[:, 2, None], .01) * np.diag(k)[:2] + k[:2, 2]
    return uv, local[:, 2]


def frustum(uv, z, width, height, far):
    return np.flatnonzero(
        (z >= .5) & (z <= far) & (uv[:, 0] >= -.5) & (uv[:, 0] < width - .5)
        & (uv[:, 1] >= -.5) & (uv[:, 1] < height - .5)
    )


def scout_features(scouts, k):
    detector = cv2.SIFT_create(nfeatures=FEATURE_SETTINGS["sift_features"])
    frames, rows = [], []
    near, far = FEATURE_SETTINGS["depth_m"]
    for name, pose, gray, depth in scouts:
        valid = (depth >= near * 5000) & (depth <= far * 5000)
        keys, descriptors = detector.detectAndCompute(gray, valid.astype("uint8"))
        uv = np.asarray([key.pt for key in keys], dtype="float64").reshape(-1, 2)
        pixel = np.rint(uv).astype(int)
        z = depth[pixel[:, 1], pixel[:, 0]] / 5000.
        keep = (z >= near) & (z <= far)
        xyz = world_points(uv[keep], z[keep], pose, k)
        vectors = descriptors[keep] if descriptors is not None else np.empty((0, 128), dtype="float32")
        frames.append((uv[keep], vectors, xyz, pose))
        rows.append({"id": name, "sift_keys": len(keys), "valid_keys": len(xyz),
                     "valid_depth_pixels": int(valid.sum())})
    return frames, rows


def adjacent(poses):
    neighbors = defaultdict(list)
    minimum = FEATURE_SETTINGS["pair_min_center_m"]
    maximum = FEATURE_SETTINGS["pair_max_center_m"]
    axis_limit = np.cos(np.radians(FEATURE_SETTINGS["pair_max_axis_deg"]))
    for a, b in combinations(range(len(poses)), 2):
        pa, pb = poses[a], poses[b]
        dist = np.linalg.norm(pa[:3, 3] - pb[:3, 3])
        alignment = pa[:3, 2] @ pb[:3, 2]
        if minimum <= dist <= maximum and alignment >= axis_limit - 1e-12:
            neighbors[a].append((dist, b))
            neighbors[b].append((dist, a))
    pairs = set()
    for a, options in neighbors.items():
        for _, b in sorted(options)[:FEATURE_SETTINGS["pair_neighbors"]]:
            pairs.add((min(a, b), max(a, b)))
    return sorted(pairs)


def mutual(a, b, matcher):
    if min(len(a), len(b)) < 2:
        return np.empty((0, 2), dtype=int)
    ratio = FEATURE_SETTINGS["ratio"]
    forward = matcher.knnMatch(a, b, k=2)
    backward = matcher.knnMatch(b, a, k=2)
    good = {first.queryIdx: first.trainIdx for first, second in backward
            if first.distance < ratio * second.distance}
    pairs = [(first.queryIdx, first.trainIdx) for first, second in forward
             if first.distance < ratio * second.distance and good.get(first.trainIdx) == first.queryIdx]
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def match_geometry(first, second, k, matcher):
    ua, da, xa, pa = first
    ub, db, xb, pb = second
    idx = mutual(da, db, matcher)
    ia, ib = idx.T
    error = np.linalg.norm(xa[ia] - xb[ib], axis=1)
    ra, za = image_points(xb[ib], pa, k)
    rb, zb = image_points(xa[ia], pb, k)
    reprojection = np.maximum(np.linalg.norm(ra - ua[ia], axis=1), np.linalg.norm(rb - ub[ib], axis=1))
    midpoint = (xa[ia] + xb[ib]) * .5
    va, vb = midpoint - pa[:3, 3], midpoint - pb[:3, 3]
    cosine = np.einsum("ij,ij->i", va, vb) / (np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1))
    angle = np.degrees(np.arccos(np.clip(cosine, -1., 1.)))
    consistent = ((error <= FEATURE_SETTINGS["pair_error_m"]) & (za > 0) & (zb > 0)
                  & (reprojection <= FEATURE_SETTINGS["pair_reprojection_px"]))
    keep = consistent & (angle >= FEATURE_SETTINGS["support_min_angle_deg"])
    return idx[keep], midpoint[keep], error[keep], angle[keep], len(idx), int(consistent.sum())


def sparse_features(scouts, k):
    start = perf_counter()
    frames, frame_rows = scout_features(scouts, k)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = adjacent([frame[3] for frame in frames])
    cells, pair_rows = {}, []
    for a, b in pairs:
        start_pair = perf_counter()
        idx, point, error, angle, matches, consistent = match_geometry(frames[a], frames[b], k, matcher)
        pair_rows.append({"first": scouts[a][0], "second": scouts[b][0], "mutual": matches,
                          "geometric": consistent, "supported": len(idx),
                          "elapsed_s": perf_counter() - start_pair})
        keys = np.floor(point / FEATURE_SETTINGS["feature_voxel_m"]).astype(int)
        for (ia, ib), xyz, err, deg, key in zip(idx, point, error, angle, keys, strict=True):
            cell = cells.setdefault(tuple(key), {"points": [], "support": set(), "errors": [], "angles": []})
            cell["points"].append(xyz)
            cell["support"].update((a, b))
            cell["errors"].append(err)
            cell["angles"].append(deg)
    xyz = np.zeros((len(cells), 3))
    support = np.zeros((len(cells), len(scouts)), dtype=bool)
    errors, angles = np.zeros((2, len(cells)))
    for p, key in enumerate(sorted(cells)):
        cell = cells[key]
        xyz[p] = np.mean(cell["points"], axis=0)
        support[p, sorted(cell["support"])] = True
        errors[p] = max(cell["errors"])
        angles[p] = max(cell["angles"])
    scout_centers = np.asarray([row[1][:3, 3] for row in scouts])
    report = {"frames": frame_rows, "pairs": pair_rows, "landmarks": len(xyz), "elapsed_s": perf_counter() - start}
    return xyz, support, errors, angles, scout_centers, report


def surface_points(scouts, k):
    near, far = FEATURE_SETTINGS["depth_m"]
    stride = FEATURE_SETTINGS["surface_stride_px"]
    points = []
    for _, pose, _, depth in scouts:
        sample = depth[stride // 2::stride, stride // 2::stride]
        v, u = np.where((sample >= near * 5000) & (sample <= far * 5000))
        uv = np.column_stack((u, v)) * stride + stride // 2
        points.append(world_points(uv, sample[v, u] / 5000., pose, k))
    points = np.concatenate(points)
    voxels = np.floor(points / FEATURE_SETTINGS["surface_voxel_m"]).astype(int)
    _, indices = np.unique(voxels, axis=0, return_index=True)
    return points[indices]


def predicted_visibility(points, surface, poses, k, width, height):
    # Visibility codes are independent of the 4x4 task cells.
    # 0 outside frustum/range, 1 unknown, 2 occluded, 3 predicted visible.
    status = np.zeros((len(poses), len(points)), dtype="uint8")
    bins = np.full((len(poses), len(points)), -1, dtype="int8")
    stride = FEATURE_SETTINGS["visibility_bin_px"]
    bin_width = (width + stride - 1) // stride
    bin_height = (height + stride - 1) // stride
    tolerance = FEATURE_SETTINGS["visibility_tolerance_m"]

    def surface_bins(uv):
        xy = np.floor((uv + .5) / stride).astype(int)
        return xy[:, 1] * bin_width + xy[:, 0]

    for i, pose in enumerate(poses):
        surface_uv, surface_z = image_points(surface, pose, k)
        surface_hit = frustum(surface_uv, surface_z, width, height, 6.)
        z_buffer = np.full(bin_width * bin_height, np.inf)
        np.minimum.at(z_buffer, surface_bins(surface_uv[surface_hit]), surface_z[surface_hit])

        uv, z = image_points(points, pose, k)
        hit = frustum(uv, z, width, height, 6.)
        delta = z_buffer[surface_bins(uv[hit])] - z[hit]
        unknown = delta > tolerance
        occluded = delta < -tolerance
        visible = ~(unknown | occluded)
        status[i, hit[unknown]] = 1
        status[i, hit[occluded]] = 2
        status[i, hit[visible]] = 3
        xy = np.floor((uv[hit[visible]] + .5) * 4 / (width, height)).astype(int)
        bins[i, hit[visible]] = xy[:, 1] * 4 + xy[:, 0]
    return status, bins
