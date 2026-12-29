"""Choose separate mapping, reference and query stations with W geometry only."""
from collections import Counter
from itertools import combinations
from math import cos, radians, sin

import numpy as np
from scipy import ndimage
from scipy.spatial.distance import cdist

from scripts.phase13.physical.freeze import MARGIN, RADIUS
from scripts.phase14.poses import K, PAIR, camera, spec
from scripts.phase14.roster import distance as segment_distance
from scripts.phase15.room_geometry import acquisition_groups, points_on_segment
from scripts.phase16.holdout_geometry import compare_poses

from .world import cast, clearance

SEED = 17017
NEAR_DUP_M, NEAR_DUP_DEG = .05, 5.
GRID_M = .05
CAMERA_GAP = .05 * np.sqrt(1 + (320 / K[0, 0]) ** 2 + (240 / K[1, 1]) ** 2)
BUILD_BUFFER_M = .16
SIZE = 10


def camera_plan(scene, rows):
    return dict(spec(rows), scene=scene)


class Footprint:
    def __init__(self, source):
        vertices = source.corners.reshape(-1, 3)
        self.origin = np.floor(vertices[:, :2].min(axis=0) / GRID_M) * GRID_M
        limit = np.ceil(vertices[:, :2].max(axis=0) / GRID_M) * GRID_M
        width, height = np.rint((limit - self.origin) / GRID_M).astype(int)
        y, x = np.mgrid[:height, :width]
        self.indices = np.stack((x, y), axis=-1)
        self.xy = self.origin + (self.indices + .5) * GRID_M

        def vertical(height, sign):
            xyz = np.concatenate((self.xy, np.full((y.shape + (1,)), height)), axis=-1)
            return cast(source, xyz, np.broadcast_to((0, 0, sign), xyz.shape))["t_hit"]

        self.floor = 1.48 - vertical(1.48, -1)
        roof = .08 + vertical(.08, 1)
        center = np.column_stack((self.xy.reshape(-1, 2), np.full(x.size, .34)))
        gap = clearance(source, center).reshape(x.shape)
        self.support = (abs(self.floor) <= .04) & (roof >= 1.48) & (gap >= .18)
        self.gap = ndimage.distance_transform_edt(self.support) * GRID_M
        self.mask = self.gap >= RADIUS + MARGIN + GRID_M * np.sqrt(.5)
        self.labels, _ = ndimage.label(self.mask)
        self.points = self.xy[self.mask]
        if not len(self.points):
            raise ValueError("W has no metric guarded positions")

    def contains(self, points):
        indices = np.floor((points - self.origin) / GRID_M).astype(int)
        inside = ((indices >= 0) & (indices < np.asarray(self.mask.shape)[::-1])).all(axis=-1)
        bounded = np.clip(indices, 0, np.asarray(self.mask.shape)[::-1] - 1)
        return inside & self.mask[bounded[..., 1], bounded[..., 0]]

    def recap(self):
        components = np.bincount(self.labels.ravel())[1:]
        return {"grid_m": GRID_M, "guarded_cells": len(self.points),
                "components_m2": sorted((components * GRID_M ** 2).tolist(), reverse=True),
                "footprint_radius_and_margin_m": RADIUS + MARGIN,
                "camera_gap_m": CAMERA_GAP}


def eyes(points, yaws, height):
    angles = np.deg2rad(np.broadcast_to(yaws, points.shape[:-1]))
    offset = .055 * np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    return np.concatenate((points + offset, np.full((*angles.shape, 1), height)), axis=-1)


def farthest(points, count, seed_priority=None):
    if len(points) < count:
        raise ValueError(f"Not enough legal positions: {len(points)} for {count}")
    closest = (np.linalg.norm(points - points.mean(axis=0), axis=1)
               if seed_priority is None else np.asarray(seed_priority, dtype=float).copy())
    picked = []
    for _ in range(count):
        index = int(closest.argmax())
        picked.append(index)
        closest = np.minimum(closest, np.linalg.norm(points - points[index], axis=1))
        closest[picked] = -1
    return np.asarray(picked)


def gallery_rows(source, footprint):
    points = footprint.points
    headings = np.arange(8) * 45 + 11.25
    xyz = eyes(np.broadcast_to(points[:, None, :], (len(points), 8, 2)), headings, .18)
    eligible = clearance(source, xyz).min(axis=1) >= CAMERA_GAP
    anchors = points[eligible][farthest(points[eligible], 12)]
    return [camera(f"g{8*i+j:03d}", f"anchor{i:02d}", point, yaw, 18, (8*i+j)/30)
            for i, point in enumerate(anchors) for j, yaw in enumerate(headings)]


def pose_metrics(rows, reference):
    d, a = compare_poses(rows, reference)
    return np.amin(np.where(a <= 30., d, np.inf), axis=1), d, a


def geometry_overlap(source, frame, reference):
    """Fraction of W first hits in the chosen reference frustum that it can also see."""
    pose, other = (np.asarray(row["c2w"]) for row in (frame, reference))
    xs, ys = np.meshgrid(np.arange(10, 640, 20), np.arange(10, 480, 20))
    ray = np.stack(((xs - 319.5) / 420, (ys - 239.5) / 420, np.ones_like(xs)), axis=-1).reshape(-1, 3)
    ray = ray @ pose[:3, :3].T
    z = cast(source, pose[:3, 3], ray)["t_hit"]
    valid = np.isfinite(z) & (z > 0)
    world = pose[:3, 3] + z[valid, None] * ray[valid]
    local = (world - other[:3, 3]) @ other[:3, :3]
    vector = local / np.maximum(local[:, 2, None], 1e-5)
    px = vector[:, :2] * 420 + (319.5, 239.5)
    inside = (local[:, 2] > .05) & ((px >= -.5) & (px < (639.5, 479.5))).all(axis=1)
    if inside.any():
        other_z = cast(source, other[:3, 3], vector[inside] @ other[:3, :3].T)["t_hit"]
        visible = np.isfinite(other_z) & (np.abs(other_z - local[inside, 2]) <= .02)
    else:
        visible = np.zeros(0, dtype=bool)
    return {"query_w_hits": int(valid.sum()), "ray_count": len(z), "in_reference_frustum": int(inside.sum()),
            "shared_visible": int(visible.sum()),
            "visible_overlap": float(visible.sum() / valid.sum()) if valid.any() else None,
            "query_z_median_m": float(np.median(z[valid])) if valid.any() else None,
            "query_z_gt_10m": int((valid & (z > 10)).sum())}


def query_rows(source, footprint, gallery, exclusion, *, old):
    rng = np.random.default_rng(SEED)
    # Each candidate is defined by geometry only: a fixed heading and a line with ten planned stations.
    # A coarse lattice of 10 cm centres is used for trajectory search, with 5 cm for support.
    grid = footprint.indices[footprint.mask]
    centers = footprint.points[((grid[:, 0] + 1) % 2 == 0) & ((grid[:, 1] + 1) % 2 == 0)]
    choices = [(center, direction, yaw, length) for center in centers
               for direction in (0, 45, 90, 135)
               for yaw in (11, 56, 101, 146, 191, 236, 281, 326)
               for length in ((.99, .81, .63, .54) if old else (1.08, .81, .63))]
    candidates = []
    retained = []
    prior_pose = np.asarray([r["c2w"] for r in exclusion + gallery])
    prior_xyz = prior_pose[:, :3, 3]
    prior_yaw = np.array([r["yaw_deg"] for r in exclusion + gallery])
    n_gallery = len(gallery)
    gallery_xyz = prior_xyz[-n_gallery:]
    gallery_yaw = prior_yaw[-n_gallery:]
    for ordinal, idx in enumerate(rng.permutation(len(choices))):
        center, heading, yaw, length = choices[idx]
        delta = np.array([cos(radians(heading)), sin(radians(heading))]) * length
        ends = center + np.array([-.5, .5])[:, None] * delta
        path = np.linspace(*ends, 37)
        xy = np.linspace(*ends, SIZE)
        optical = eyes(xy, yaw, .18)
        row = {"ordinal": ordinal, "ends": ends.tolist(), "heading_deg": yaw,
               "track_deg": heading, "length_m": length}
        candidates.append(row)
        if not footprint.contains(path).all():
            row["excluded"] = "footprint"
            continue
        clear = clearance(source, optical)
        if clear.min() < CAMERA_GAP:
            row["excluded"] = "near_camera_geometry"
            continue
        same = np.abs((prior_yaw - yaw + 180) % 360 - 180) <= NEAR_DUP_DEG
        if same.any() and cdist(optical, prior_xyz[same]).min() <= NEAR_DUP_M:
            row["excluded"] = "near_duplicate_with_other_partition"
            continue
        gdist = cdist(optical, gallery_xyz)
        gangle = np.abs((gallery_yaw - yaw + 180) % 360 - 180)
        aligned = np.where(gangle <= 30., gdist, np.inf).min(axis=1)
        nearest_dist = gdist.min(axis=1)
        row["same_heading_median_m"] = float(np.median(aligned)) if np.isfinite(aligned).all() else None
        row["minimum_camera_gap_m"] = float(clear.min())
        row["nearest_median_m"] = float(np.median(nearest_dist))
        row["eligible"] = True
        retained.append((row, xy, optical, aligned))
    if not retained:
        raise ValueError("No eligible geometry-only query trajectories")

    # Profiles in this order preserve near and farther stations before asking for obliqueness.
    profiles = ((.20, None), (.37, None), (.62, None), (.42, 22.5))
    selected, completed = [], []
    for segment, (target_m, target_yaw_gap) in enumerate(profiles):
        ranking = []
        for index, (row, xy, optical, aligned) in enumerate(retained):
            if any(row["ordinal"] == item["ordinal"] for item in selected):
                continue
            dmin = min((segment_distance(row["ends"], item["ends"]) for item in selected), default=1.)
            amin = min((abs((row["heading_deg"] - item["heading_deg"] + 180) % 360 - 180)
                        for item in selected), default=180.)
            if any(((d <= NEAR_DUP_M) &
                    (abs((row["heading_deg"] - item["heading_deg"] + 180) % 360 - 180)
                     <= NEAR_DUP_DEG)).any()
                   for item, other in zip(selected, completed, strict=True)
                   for d in [cdist(optical, other)]):
                continue
            if old:
                # Prefer disjoint swept footprints where W admits multiple route components.
                separation_class = int(dmin < 2 * (RADIUS + MARGIN))
                separation_class += int(dmin < .30) + int(dmin < .10 or amin < 45.)
            else:
                separation_class = int(dmin < .10) + int(dmin < .30 and amin < 60.)
            deviation = np.mean(np.abs(np.minimum(aligned, 2.) - target_m))
            nearest_index = cdist(optical, gallery_xyz).argmin(axis=1)
            angle_deviation = (0 if target_yaw_gap is None else
                               abs(np.median(np.abs((gallery_yaw[nearest_index] - row["heading_deg"] + 180)
                                                    % 360 - 180)) - target_yaw_gap) / 180.)
            ranking.append(((separation_class, deviation + angle_deviation, -row["length_m"],
                             row["ordinal"]), index))
        if not ranking:
            raise ValueError(f"No separate geometry-only trajectory for segment {segment}")
        key, index = min(ranking)
        row, xy, optical, _ = retained[index]
        pose_rows = [camera(f"new{segment}_{i:02d}", f"new{segment}", point,
                            row["heading_deg"], 18, (SIZE * segment + i) / 30.)
                     for i, point in enumerate(xy)]
        aligned, dist, angle = pose_metrics(pose_rows, gallery)
        frame_metrics = []
        for i, frame in enumerate(pose_rows):
            near = int(dist[i].argmin())
            matching = np.flatnonzero(angle[i] <= 30.)
            j = int(matching[dist[i, matching].argmin()]) if len(matching) else near
            distance = float(aligned[i]) if len(matching) else None
            band = ("no_same_heading" if distance is None else "le_0.25m" if distance <= .25 else
                    "0.25_to_0.50m" if distance <= .50 else "gt_0.50m")
            frame_metrics.append({"id": frame["id"], "band": band, "nearest_same_heading_m": distance,
                                  "nearest_gallery_m": float(dist[i, near]),
                                  "nearest_gallery_rotation_deg": float(angle[i, near]),
                                  "overlap_gallery": gallery[j]["id"],
                                  **geometry_overlap(source, frame, gallery[j])})
        row["selected_segment"] = str(segment)
        selected.append(dict(row, frames=pose_rows, metrics=frame_metrics,
                             target_m=target_m, target_nearest_yaw_gap_deg=target_yaw_gap,
                             selection_key=key))
        completed.append(optical)
    return selected, candidates


def mapping_rows(source, footprint, selected, gallery):
    points = footprint.points
    indices = footprint.indices[footprint.mask]
    separate = np.logical_and.reduce([points_on_segment(points, *np.asarray(row["ends"])) >= BUILD_BUFFER_M
                                       for row in selected])
    points, indices = points[separate], indices[separate]
    yaw = indices.sum(axis=1) % 4 * 45
    gap = np.minimum.reduce([clearance(source, eyes(points, yaw + turn, height))
                             for turn in (0, 180) for height in (.18, 1.40)])
    accepted = gap >= CAMERA_GAP
    points, indices, yaw = points[accepted], indices[accepted], yaw[accepted]
    eligible_count = len(points)
    if eligible_count < 181:
        # Four headings at a station are compatible with the fixed budget, while
        # protected continuous position coverage takes precedence over exact repeat spacing.
        desired = 91
        heading_count = 4
        extra_gap = np.minimum.reduce([clearance(source, eyes(points, yaw + turn, height))
                                       for turn in (90, 270) for height in (.18, 1.40)])
        points, indices, yaw = points[extra_gap >= CAMERA_GAP], indices[extra_gap >= CAMERA_GAP], yaw[extra_gap >= CAMERA_GAP]
    else:
        desired = 181
        heading_count = 2
    selected_indices = farthest(points, desired)
    selected_indices = sorted(selected_indices, key=lambda i: (indices[i, 1], (-1)**int(indices[i, 1]) * indices[i, 0]))
    rows, center = [], np.median(points, axis=0)
    for i in selected_indices:
        region = int(points[i, 0] >= center[0]) + 2 * int(points[i, 1] >= center[1])
        headings = np.arange(heading_count) * (360 / heading_count) + yaw[i]
        for angle in headings:
            if len(rows) == 724:
                break
            site = len(rows) // 2
            rows.extend(dict(camera(f"b{site:03d}", f"main{region}", points[i], angle, height, site/30),
                             stratum=f"main{region}_a{int(angle % 360) // 45}") for height in PAIR)
    m90, _ = acquisition_groups(rows)
    by_id = {row["id"]: row for row in rows}
    result = [by_id[key] for key in m90["M90"]]
    assert len(result) == 362 and sum(row["height_m"] == .18 for row in result) == 90
    return result, {"eligible_two_heading_centres": eligible_count, "sampled_centres": len(selected_indices),
                    "max_headings_per_centre": heading_count}


def validate(query, partitions):
    d, a = compare_poses(query, query)
    d[np.diag_indices_from(d)] = np.inf
    if ((d <= NEAR_DUP_M) & (a <= NEAR_DUP_DEG)).any():
        raise ValueError("IDs selected as query have a near-duplicate")
    report = {}
    for name, rows in partitions.items():
        if not rows:
            continue
        d, a = compare_poses(query, rows)
        if ((d <= NEAR_DUP_M) & (a <= NEAR_DUP_DEG)).any():
            raise ValueError(f"Near duplicate between query and {name}")
        report[name] = {"size": len(rows), "nearest_optical_m": float(d.min()),
                        "median_nearest_optical_m": float(np.median(d.min(axis=1))),
                        "near_duplicates_at_5cm_and_5deg": 0}
    return report


def build_design(source, scene, old_lists=None):
    footprint = Footprint(source)
    old = old_lists is not None
    gallery = old_lists["gallery_low"]["frames"] if old else gallery_rows(source, footprint)
    exclusion = [r for key in ("dev", "confirm", "explore") for r in old_lists[key]["frames"]] if old else []
    old_map = old_lists["build"]["frames"] if old else []
    selected, candidates = query_rows(source, footprint, gallery, exclusion + old_map, old=old)
    mapping, mapping_info = (old_map, {}) if old else mapping_rows(source, footprint, selected, gallery)
    frames = [r for route in selected for r in route["frames"]]
    partitions = validate(frames, {"mapping": mapping, "historical_query": exclusion, "gallery": gallery})
    if old:
        camera_checks = source.inspect(K, 640, 480, [np.asarray(row["c2w"]) for row in frames])
        if any(row["status"] != "PASS" for row in camera_checks):
            raise ValueError("ICL near-frustum or closed occupancy check failed")
    else:
        camera_checks = []
    return {"geometry_only": True, "scene": scene, "seed": SEED, "world": source.identity,
            "footprint": footprint.recap(), "mapping": mapping_info, "partition_check": partitions,
            "query_band_counts": dict(Counter(r["band"] for route in selected for r in route["metrics"])),
            "candidates": len(candidates), "candidate_dispositions": dict(Counter(
                row.get("excluded", "eligible") for row in candidates)),
            "segments": [{k: v for k, v in route.items() if k != "frames"} for route in selected],
            "segment_pair_gaps_m": [segment_distance(a["ends"], b["ends"]) for a, b in combinations(selected, 2)],
            "camera_checks": camera_checks}, candidates, frames, gallery, mapping
