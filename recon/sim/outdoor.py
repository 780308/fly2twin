# SPDX-License-Identifier: Apache-2.0
"""Outdoor flight domain derived from reconstructed ground support and surface points."""

import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..io.common import digest
from .scene import FLOOR_BAND, _bfs, load_cloud

GRID_RESOLUTION = .2
SUPPORT_RADIUS = .6
BOUNDARY_MARGIN = .8  # covers the policy's randomized radius up to 0.8
COLLISION_MARGIN = .8
ENDPOINT_CLEARANCE = .9


def _ground_frame(points, cameras, up, seed):
    """Fit a terrain patch close to the given up direction and below the capture cameras."""
    rng = np.random.default_rng(seed)
    center = np.median(cameras, axis=0)
    relative = points - center
    height = relative @ up
    low = relative[(height >= -4.) & (height < -.35)]
    # Spatially balance the fit so one densely reconstructed object does not dominate.
    _, unique = np.unique(np.floor(low / .12), axis=0, return_index=True)
    if len(unique) < 100:
        raise ValueError('Too few low surface samples to identify outdoor ground')
    sample = low[rng.choice(unique, min(len(unique), 12000), replace=False)]
    tolerance = .12
    min_cosine = np.cos(np.deg2rad(8.))
    best = np.zeros(len(sample), bool)
    normal, offset = up, 0.
    for _ in range(1400):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n)
        if length < 1e-8:
            continue
        n /= length
        if n @ up < 0:
            n = -n
        d = -(n @ a)
        if n @ up < min_cosine or not .65 <= d <= 3.0:
            continue
        inliers = np.abs(sample @ n + d) <= tolerance
        if inliers.sum() > best.sum():
            best, normal, offset = inliers, n, d
    if best.sum() < 100:
        raise ValueError('No supported outdoor ground plane below the capture cameras')
    for _ in range(4):
        mean = sample[best].mean(0)
        _, _, axes = np.linalg.svd(sample[best] - mean, full_matrices=False)
        n = axes[-1]
        if n @ up < 0:
            n = -n
        d = -(n @ mean)
        if n @ up < min_cosine or not .65 <= d <= 3.0:
            break
        normal, offset = n, d
        best = np.abs(sample @ normal + offset) <= tolerance
    # Keep the terrain normal distinct from the assumed/measured up direction. The latter
    # defines the dynamics frame. The fitted plane supplies each column's ground height.
    vertical = np.array([0., 0., 1.])
    cross = np.cross(up, vertical)
    angle = np.arctan2(np.linalg.norm(cross), up @ vertical)
    if np.linalg.norm(cross) < 1e-8:
        cross = np.array([1., 0., 0.])
    rotation = Rotation.from_rotvec(cross / np.linalg.norm(cross) * angle).as_matrix()
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = -rotation @ center
    transform[2, 3] += offset / (rotation @ normal)[2]
    return transform, normal, offset, center, int(best.sum()), len(sample)


def prepare(export, seed=20261020, *, assumed_scale=None, up_export=None,
            assumed_source=None, height=1.2, max_altitude=3., ground_camera_ids=None):
    """Keep only captured points and bound the evaluation over ground-supported columns."""
    export = Path(export)
    meta = json.loads((export / 'scene.json').read_text())
    units = meta.get('units', 'meters')
    if assumed_scale is not None:
        if not np.isfinite(assumed_scale) or assumed_scale <= 0 or not assumed_source or up_export is None:
            raise ValueError('An assumed scale requires positive scale, explicit up and an assumption description')
        scale, grade = float(assumed_scale), 'assumed_sandbox'
    else:
        if units != 'meters' or meta.get('coordinates', {}).get('gravity_alignment') != 'measured':
            raise ValueError('Outdoor simulation requires measured metric/gravity metadata or explicit sandbox assumptions')
        scale, grade = 1., 'measured'
        if up_export is None:
            up_export = meta.get('world_up', [0., 0., 1.])
    up = np.asarray(up_export, float)
    if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) < 1e-8:
        raise ValueError('Outdoor up direction must be a finite nonzero 3-vector')
    if not np.isfinite([height, max_altitude]).all() or not COLLISION_MARGIN < height < max_altitude:
        raise ValueError('Require collision margin < planning height < maximum altitude')
    up /= np.linalg.norm(up)
    points, colors = load_cloud(export, require_meters=False)
    cloud_path = export / meta.get('cloud', 'cloud.ply')
    cameras_path = export / meta.get('cameras', 'cameras.npz')
    with np.load(cameras_path, allow_pickle=False) as archive:
        cameras = archive['c2w'][:, :3, 3].astype(float)
        identifiers = archive['frame_ids']
    if ground_camera_ids is not None:
        selected = np.isin(identifiers, ground_camera_ids)
        if len(set(ground_camera_ids)) != len(ground_camera_ids) or int(selected.sum()) != len(ground_camera_ids):
            raise ValueError('Ground camera IDs must be unique and present in the export')
        cameras, identifiers = cameras[selected], identifiers[selected]
    if len(cameras) < 3 or not np.isfinite(cameras).all():
        raise ValueError('Outdoor ground fit requires at least three finite camera centres')
    scaled = points.astype(float) * scale
    transform, normal, offset, center, inliers, sample_count = _ground_frame(scaled, cameras * scale, up, seed)
    observed = (scaled @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)
    is_ground = np.abs((scaled - center) @ normal + offset) <= FLOOR_BAND
    ground = observed[is_ground]
    if len(ground) < 100:
        raise ValueError('Too few reconstructed ground points')
    resolution = GRID_RESOLUTION
    padding = SUPPORT_RADIUS + BOUNDARY_MARGIN + resolution
    origin = np.floor((observed[:, :2].min(0) - padding) / resolution) * resolution
    stop = np.ceil((observed[:, :2].max(0) + padding) / resolution) * resolution
    width, rows = np.rint((stop - origin) / resolution).astype(int) + 1
    if width * rows > 4_000_000:
        raise ValueError(f'Outdoor grid too large for CPU ({width} by {rows}); check the scale')
    xx, yy = np.meshgrid(origin[0] + np.arange(width) * resolution, origin[1] + np.arange(rows) * resolution)
    xy = np.column_stack([xx.ravel(), yy.ravel()])
    world_normal = transform[:3, :3] @ normal
    ground_height = -(xy @ world_normal[:2]) / world_normal[2]
    support_distance = cKDTree(ground[:, :2]).query(xy)[0].reshape(xx.shape)
    support = support_distance <= SUPPORT_RADIUS
    depth_inside = ndimage.distance_transform_edt(support, sampling=resolution)
    active = depth_inside >= BOUNDARY_MARGIN + resolution / np.sqrt(2)
    path = np.column_stack([xy, ground_height + height])
    clearance = cKDTree(observed).query(path)[0].reshape(xx.shape)
    transform[:3, :3] *= scale
    info = dict(mode='outdoor', scale_status=grade, export_units=units,
                sandbox_m_per_export_unit=scale, scale_up_source=assumed_source,
                export_up=up.tolist(), ground_normal_export=normal.tolist(),
                ground_normal_angle_from_up_deg=float(np.rad2deg(np.arccos(np.clip(normal @ up, -1., 1.)))),
                ground_fit_inliers=inliers, ground_fit_spatial_samples=sample_count, ground_inlier_band_m=FLOOR_BAND,
                ground_points=int(is_ground.sum()), other_observed_points=int((~is_ground).sum()),
                observed_points=len(observed), synthetic_ceiling_points=0,
                ground_support_radius_m=SUPPORT_RADIUS, boundary_margin_m=BOUNDARY_MARGIN,
                planning_height_above_ground_m=height, active_altitude_above_ground_m=[COLLISION_MARGIN, max_altitude],
                grid_resolution_m=resolution, ground_supported_cells=int(support.sum()),
                active_cells=int(active.sum()), unsupported_cells=int((~support).sum()),
                ground_camera_ids=identifiers.tolist(),
                source_cloud_sha256=digest(cloud_path), source_cameras_sha256=digest(cameras_path),
                source_scene_sha256=digest(export / 'scene.json'), source_export=str(export.resolve()))
    return dict(mode=np.array('outdoor'), points=observed, colors=colors, point_class=(~is_ground).astype(np.uint8),
                observed_count=np.int64(len(points)), world_from_export=transform,
                export_from_world=np.linalg.inv(transform), grid_origin=origin, resolution=np.float64(resolution),
                ground_supported=support, active_mask=active, ground_height=ground_height.reshape(xx.shape),
                ground_gradient=-world_normal[:2] / world_normal[2],
                flight_clearance=clearance, planning_height=np.float64(height),
                active_z=np.array([COLLISION_MARGIN, max_altitude]), info=np.array(json.dumps(info)))


def horizontal_cells(scene, positions):
    """Nearest-cell mapping for XY grid samples, with an explicit outside-grid mask."""
    cells = np.floor((np.asarray(positions)[..., :2] - scene['grid_origin']) / scene['resolution'] + .5).astype(int)
    shape = np.asarray(scene['active_mask'].shape[::-1])
    in_grid = ((cells >= 0) & (cells < shape)).all(axis=-1)
    x, y = np.moveaxis(np.clip(cells, 0, shape - 1), -1, 0)
    return y, x, in_grid


def domain_state(scene, positions):
    """Return ground support, active horizontal membership, relative height and active volume."""
    p = np.asarray(positions)
    y, x, in_grid = horizontal_cells(scene, p)
    supported = in_grid & scene['ground_supported'][y, x]
    horizontal = in_grid & scene['active_mask'][y, x]
    above_ground = p[..., 2] - p[..., :2] @ scene['ground_gradient']
    lower, upper = scene['active_z']
    active = horizontal & (above_ground >= lower) & (above_ground <= upper)
    return supported, horizontal, above_ground, active


def sample_pairs(scene, count, seed, distance_range, blocked_min=None, controls=False):
    """Freeze connected routes; track candidate shortfall and controls separately."""
    resolution = float(scene['resolution'])
    height = float(scene['planning_height'])
    width = scene['active_mask'].shape[1]
    minimum, maximum = distance_range
    if count < 1 or not 0 < minimum <= maximum or not np.isfinite(distance_range).all():
        raise ValueError('Require a positive pair count and a finite positive distance range')
    if blocked_min is not None and not 0 <= blocked_min <= count:
        raise ValueError('Blocked minimum must be between zero and the requested pair count')
    blocked_min = count // 2 if blocked_min is None else blocked_min
    path_clearance = COLLISION_MARGIN + resolution / np.sqrt(2)
    free = scene['active_mask'] & (scene['flight_clearance'] >= path_clearance)
    candidates = np.flatnonzero(free & (scene['flight_clearance'] >= ENDPOINT_CLEARANCE))
    labels = ndimage.label(free)[0].ravel()
    yy, xx = np.indices(free.shape)
    query = np.stack([scene['grid_origin'][0] + xx * resolution,
                      scene['grid_origin'][1] + yy * resolution, scene['ground_height'] + height], -1).reshape(-1, 3)
    tree = cKDTree(scene['points'])
    rng = np.random.default_rng(seed)
    clear_pairs, blocked_pairs = [], []
    unsupported, proposals, connected = 0, 0, 0
    if len(candidates) >= 2:
        candidate_tree = cKDTree(query[candidates])
        component_sizes = np.bincount(labels[candidates])
        connected = int((component_sizes * (component_sizes - 1) // 2).sum())
        for a in candidates:
            nearby = candidate_tree.query_ball_point(query[a], maximum, return_sorted=True)
            neighbors = candidates[np.asarray(nearby, dtype=int)]
            neighbors = neighbors[(neighbors > a) & (labels[neighbors] == labels[a])]
            for b in neighbors:
                start, goal = query[[a, b]]
                length = np.linalg.norm(goal - start)
                if not minimum <= length <= maximum:
                    continue
                proposals += 1
                line = np.linspace(start, goal, int(np.ceil(length / .025)) + 1)
                if not domain_state(scene, line)[3].all():
                    unsupported += 1
                    continue
                line_clearance = float(tree.query(line)[0].min())
                bucket = blocked_pairs if line_clearance < COLLISION_MARGIN else clear_pairs
                bucket.append((a, b, line_clearance))

    def freeze(entries, size):
        frozen = []
        for i in rng.permutation(len(entries))[:size]:
            a, b, clearance = entries[i]
            if rng.random() < .5:
                a, b = b, a
            frozen.append((query[a], query[b], 'qualified', clearance, query[_bfs(free, a, b)]))
        return frozen

    chosen_blocked = min(len(blocked_pairs), max(blocked_min, count - len(clear_pairs)))
    records = freeze(blocked_pairs, chosen_blocked) + freeze(clear_pairs, count - chosen_blocked)
    if controls and len(candidates):
        # Controls are separate from qualified episodes. Real occupied points and unsupported
        # columns supply invalid goals, while a short held-in-domain direct route supplies the positive.
        clear = None
        endpoint_order = rng.permutation(candidates)
        if clear is None:
            for a in endpoint_order:
                start = query[a]
                neighbors = candidates[np.linalg.norm(query[candidates] - start, axis=1) <= 2.]
                for b in neighbors:
                    goal = query[b]
                    if np.linalg.norm(goal - start) < 1.:
                        continue
                    line = np.linspace(start, goal, 100)
                    clearance = float(tree.query(line)[0].min())
                    route = _bfs(free, int(a), int(b))
                    if clearance >= COLLISION_MARGIN + .02 and domain_state(scene, line)[3].all() and route:
                        clear = (start, goal, 'qualified', clearance, query[route])
                        break
                if clear is not None:
                    break
        if clear is None:
            used = {(tuple(r[0]), tuple(r[1])) for r in records}
            options = [(a, b, clearance) for a, b, clearance in clear_pairs
                       if (tuple(query[a]), tuple(query[b])) not in used and (tuple(query[b]), tuple(query[a])) not in used]
            clear = next(iter(freeze(options, 1)), None)
        if clear is not None:
            records.append((clear[0], clear[1], 'positive_control', clear[3], clear[4]))
        obstacle_cells = np.flatnonzero(scene['active_mask'] & (scene['flight_clearance'] < .2))
        unknown_cells = np.flatnonzero(~scene['ground_supported'] & (scene['flight_clearance'] >= ENDPOINT_CLEARANCE))
        for kind, targets in (('collision_control', obstacle_cells), ('out_of_bounds_control', unknown_cells)):
            if not len(targets):
                continue
            target_tree = cKDTree(query[targets])
            for a in endpoint_order:
                nearby = target_tree.query_ball_point(query[a], 4.)
                nearby = sorted(nearby, key=lambda i: np.linalg.norm(query[targets[i]] - query[a]))
                for i in nearby:
                    start, goal = query[a], query[targets[i]]
                    length = np.linalg.norm(goal - start)
                    if length < 1.5:
                        continue
                    line = np.linspace(start, goal, int(np.ceil(length / .025)) + 1)
                    clearance = float(tree.query(line)[0].min())
                    if kind == 'collision_control' and not domain_state(scene, line)[3].all():
                        continue
                    if kind == 'out_of_bounds_control' and clearance < COLLISION_MARGIN + .02:
                        continue
                    records.append((start, goal, kind, clearance, np.empty((0, 3))))
                    break
                else:
                    continue
                break
    starts = np.asarray([r[0] for r in records], np.float32).reshape(-1, 3)
    goals = np.asarray([r[1] for r in records], np.float32).reshape(-1, 3)
    kinds = np.asarray([r[2] for r in records], dtype='U24')
    segment_clearance = np.asarray([r[3] for r in records], np.float32)
    routes = [r[4] for r in records]
    shortest = [np.linalg.norm(np.diff(r, axis=0), axis=1).sum() if len(r) else np.nan for r in routes]
    back = scene['export_from_world']
    return dict(starts=starts, goals=goals, starts_export=starts @ back[:3, :3].T + back[:3, 3],
                goals_export=goals @ back[:3, :3].T + back[:3, 3],
                distances=np.linalg.norm(goals - starts, axis=1), straight_blocked=segment_clearance < COLLISION_MARGIN,
                straight_clearance=segment_clearance, shortest_lengths=np.asarray(shortest, np.float32),
                path_points=(np.concatenate(routes) if routes else np.empty((0, 3))).astype(np.float32),
                path_offsets=np.r_[0, np.cumsum([len(r) for r in routes], dtype=np.int64)],
                pair_kind=kinds, requested_count=np.int64(count), requested_blocked=np.int64(blocked_min),
                seed=np.int64(seed), height=np.float64(height), proposals=np.int64(proposals),
                rejected_unsupported_straight=np.int64(unsupported), candidate_endpoints=np.int64(len(candidates)),
                all_unordered_combinations=np.int64(len(candidates) * (len(candidates) - 1) // 2),
                same_component_combinations=np.int64(connected), eligible_clear=np.int64(len(clear_pairs)),
                eligible_blocked=np.int64(len(blocked_pairs)),
                path_clearance_m=np.float64(path_clearance), endpoint_clearance_m=np.float64(ENDPOINT_CLEARANCE),
                distance_range=np.array(distance_range))
