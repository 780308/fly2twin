"""Freeze King's Hall geometry, acquisition stations and independent evaluation routes."""

from itertools import combinations

import numpy as np
from scipy import ndimage
from scipy.spatial.distance import cdist

from scripts.phase12.runtime import files, write
from scripts.phase13.physical.freeze import MARGIN, RADIUS
from scripts.phase14.poses import camera, K, PAIR, spec
from scripts.phase14.roster import distance, split

from .room_sensor import SCENE, SHA256


GRID_M = .10
FLOOR_BAND_M = .04
FLOOR_FRAME_Z = 0.
PATH_LENGTH_M = 1.20
HELDOUT_BAND_M = .32
FOOTPRINT_M = MARGIN + RADIUS
CAMERA_NEAR_SPHERE_M = .05 * np.sqrt(1 + (320 / K[0, 0]) ** 2 + (240 / K[1, 1]) ** 2)
SEEDS = {"scouts": 15072, "M36": 15036, "M90": 15090}


def room_spec(rows):
    return dict(spec(rows), scene=SCENE)


def points_on_segment(points, start, end):
    delta = end - start
    t = np.clip((points - start) @ delta / (delta @ delta), 0, 1)
    return np.linalg.norm(points - start - t[:, None] * delta, axis=1)


def camera_clearance(room, points, yaw):
    angles = np.deg2rad(np.broadcast_to(yaw, len(points)))
    optical_xy = points + .055 * np.column_stack((np.cos(angles), np.sin(angles)))
    eyes = np.repeat(optical_xy, 2, axis=0)
    xyz = np.column_stack((eyes, np.tile([1.4, .18], len(points))))
    return room.clearance(xyz).reshape(-1, 2)


class Footprint:
    def __init__(self, room):
        xy_min = np.floor(room.vertices[:, :2].min(axis=0) / GRID_M) * GRID_M
        xy_max = np.ceil(room.vertices[:, :2].max(axis=0) / GRID_M) * GRID_M
        jj, ii = np.meshgrid(np.arange(round((xy_max[1] - xy_min[1]) / GRID_M)),
                             np.arange(round((xy_max[0] - xy_min[0]) / GRID_M)), indexing="ij")
        self.grid = np.stack((ii, jj), axis=-1)
        self.xy_min = xy_min
        self.xy = xy_min + (self.grid + .5) * GRID_M

        def vertical(height, sign):
            shape = self.xy.shape[:-1] + (3,)
            origins = np.concatenate((self.xy, np.full(self.xy.shape[:-1] + (1,), height)), axis=-1)
            return room.rays(origins, np.broadcast_to((0, 0, sign), shape))["t_hit"]

        self.floor = 1.48 - vertical(1.48, -1)
        roof = .08 + vertical(.08, 1)
        centers = np.column_stack((self.xy.reshape(-1, 2), np.full(ii.size, .34)))
        body = room.clearance(centers).reshape(ii.shape)
        support = ((abs(self.floor - FLOOR_FRAME_Z) <= FLOOR_BAND_M)
                   & (roof >= 1.48) & (roof < 7.2) & (body >= .18))
        self.gap = ndimage.distance_transform_edt(support) * GRID_M
        guarded = self.gap >= FOOTPRINT_M + GRID_M * np.sqrt(.5)
        components, n = ndimage.label(guarded)
        if not n:
            raise ValueError("No room-scale component with supported footprint")
        size = np.bincount(components.ravel())[1:]
        self.area = int(size.max()) * GRID_M ** 2
        self.component = components == 1 + int(size.argmax())

    def cell_values(self, points, grid):
        cells = np.floor((points - self.xy_min) / GRID_M).astype(int)
        inside = ((cells >= 0) & (cells < np.asarray(self.component.shape)[::-1])).all(axis=1)
        result = np.zeros(len(points), dtype=grid.dtype)
        i, j = cells[inside].T
        result[inside] = grid[j, i]
        return result

    def allows(self, points):
        return self.cell_values(points, self.component).all()


def confirm_routes(room, footprint):
    cells = footprint.xy[footprint.component]
    lo, hi = np.quantile(cells, [.15, .85], axis=0)
    targets = [(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])]
    chosen = []
    for segment, target in enumerate(targets):
        yaw = 90 * segment
        angle = np.deg2rad(yaw)
        direction = np.array([np.cos(angle), np.sin(angle)])
        normal = np.array([-direction[1], direction[0]])
        order = np.argsort(np.linalg.norm(cells - target, axis=1), kind="stable")
        for center in cells[order]:
            ends = center + np.array([-.5, .5])[:, None] * PATH_LENGTH_M * direction
            if any(distance(ends, row["ends"]) < 1.0 for row in chosen):
                continue
            sweep = np.linspace(*ends, 121)
            if not footprint.allows(sweep):
                continue
            query_xy = np.linspace(*ends, 10)
            if camera_clearance(room, query_xy, yaw).min() < CAMERA_NEAR_SPHERE_M:
                continue
            for side in (1, -1):
                gallery = np.linspace(*ends, 3) + .25 * side * normal
                gallery_yaw = np.tile(np.arange(8) * 45 + 11.25, len(gallery))
                if (footprint.allows(gallery)
                        and camera_clearance(room, np.repeat(gallery, 8, axis=0), gallery_yaw).min()
                        >= CAMERA_NEAR_SPHERE_M):
                    chosen.append(dict(ends=ends, yaw_deg=yaw, query_xy=query_xy, gallery_xy=gallery,
                                       min_grid_gap_m=float(footprint.cell_values(sweep, footprint.gap).min())))
                    break
            else:
                continue
            break
        if len(chosen) != segment + 1:
            raise RuntimeError(f"No feasible separated route {segment}")
    return chosen


def build_rows(room, footprint, routes):
    points = footprint.xy[footprint.component]
    indices = footprint.grid[footprint.component]
    buffer_ok = np.logical_and.reduce([points_on_segment(points, *route["ends"]) >= HELDOUT_BAND_M
                                       for route in routes])
    points, indices = points[buffer_ok], indices[buffer_ok]
    angles = indices.sum(axis=1) % 4 * 45
    good = np.minimum(camera_clearance(room, points, angles).min(axis=1),
                      camera_clearance(room, points, angles + 180).min(axis=1)) >= CAMERA_NEAR_SPHERE_M
    points, indices, angles = points[good], indices[good], angles[good]
    if len(points) < 181:
        raise RuntimeError(f"Need 181 two-heading stations, found {len(points)}")
    # Farthest-point coverage followed by the physical serpentine acquisition order.
    nearest = np.linalg.norm(points - points.mean(axis=0), axis=1)
    chosen = []
    for _ in range(181):
        i = int(nearest.argmax())
        chosen.append(i)
        nearest = np.minimum(nearest, np.linalg.norm(points - points[i], axis=1))
    chosen.sort(key=lambda i: (indices[i, 1], (-1) ** int(indices[i, 1]) * indices[i, 0]))
    center = np.median(points, axis=0)
    result = []
    for i in chosen:
        group = int(points[i, 0] >= center[0]) + 2 * int(points[i, 1] >= center[1])
        region = f"main{group}"
        for yaw in (angles[i], angles[i] + 180):
            site = len(result) // 2
            result.extend(dict(camera(f"b{site:03d}", region, points[i], yaw, h, site / 30),
                               stratum=f"{region}_a{int(yaw) // 45}", cell=int(i), route=region) for h in PAIR)
    return result, len(points)


def evaluation_rows(routes):
    query, gallery = [], []
    for segment, route in enumerate(routes):
        for i, pos in enumerate(route["query_xy"]):
            query.extend(camera(f"confirm{segment}_{i:02d}", f"confirm{segment}", pos, route["yaw_deg"],
                                h, (10 * segment + i) / 30) for h in PAIR)
        for anchor, pos in enumerate(route["gallery_xy"]):
            for direction in range(8):
                i = segment * 24 + anchor * 8 + direction
                gallery.append(camera(f"g{i:03d}", f"anchor{segment * 3 + anchor:02d}", pos,
                                      direction * 45 + 11.25, 18, i / 30))
    return query, gallery


def calibration_rows(room, footprint, rows):
    cells = footprint.xy[footprint.component] + np.array([.015, -.023])
    base_used = np.unique([row["base_xy_m"] for row in rows], axis=0)
    distance_to_used = cdist(cells, base_used).min(axis=1)
    rows = []
    for index, yaw in enumerate((31, 127, 219, 311)):
        clearance = camera_clearance(room, cells, yaw).min(axis=1)
        eligible = (clearance >= CAMERA_NEAR_SPHERE_M) & (distance_to_used >= .25)
        if not eligible.any():
            raise RuntimeError("No independent calibration camera")
        point = cells[np.argmax(np.where(eligible, distance_to_used, -1))]
        rows.extend(camera(f"cal{index:03d}", "calibration", point, yaw, h, index / 30) for h in PAIR)
        distance_to_used = np.minimum(distance_to_used, np.linalg.norm(cells - point, axis=1))
    return rows


def acquisition_groups(rows):
    sites = list(range(362))
    strata = [row["stratum"] for row in rows[::2]]
    scouts = split(sites, strata, 72, np.random.default_rng(SEEDS["scouts"]))
    remainder = sorted(set(sites) - set(scouts))
    low = {group: split(remainder, strata, count, np.random.default_rng(SEEDS[group]))
           for group, count in (("M36", 36), ("M90", 90))}
    low["H"] = []
    groups = {group: [rows[2 * i + int(i in low_sites)]["id"] for i in sites] for group, low_sites in low.items()}
    return groups, [rows[2 * i]["id"] for i in scouts]


def spatial_checks(room, build, query, gallery, routes, eligible, footprint):
    def optical(rows):
        return np.asarray([row["c2w"] for row in rows])[:, :3, 3]

    low = query[1::2]
    nearest = cdist(optical(low)[:, :2], optical(build)[:, :2]).min(axis=1)
    yaw_gap = np.asarray([r["yaw_deg"] for r in low])[:, None] - np.asarray([r["yaw_deg"] for r in gallery])
    qualified = (cdist(optical(low), optical(gallery)) <= .50) & (np.abs((yaw_gap + 180) % 360 - 180) <= 30)
    per_query = [{"id": row["id"], "nearest_build_xy_m": float(dd), "joint_gallery_candidates": int(ii)}
                 for row, dd, ii in zip(low, nearest, qualified.sum(axis=1), strict=True)]
    if (len(low), len(gallery), len(build)) != (40, 96, 724) or nearest.min() < .20 or qualified.any(axis=1).mean() < .80:
        raise RuntimeError("Budget, geometric gallery coverage or independent holdout failed")
    all_frames = build + query + gallery
    xyz = optical(all_frames)
    pose_keys = [tuple(np.round([*center, row["yaw_deg"]], 9)) for center, row in zip(xyz, all_frames)]
    clearance = float(room.clearance(xyz).min())
    if len(set(pose_keys)) != len(all_frames) or clearance < CAMERA_NEAR_SPHERE_M:
        raise RuntimeError("Released poses overlap or intersect the protected camera near volume")
    route_pairs = []
    for i, j in combinations(range(4), 2):
        gap = distance(routes[i]["ends"], routes[j]["ends"])
        route_pairs.append(dict(route_1=f"confirm{i}", route_2=f"confirm{j}",
                                centerline_gap_m=gap, footprint_overlap=bool(gap < 2 * FOOTPRINT_M)))
    if any(row["footprint_overlap"] for row in route_pairs):
        raise RuntimeError("Confirmation route swept footprints overlap")
    floors = footprint.cell_values(np.asarray([r["base_xy_m"] for r in all_frames]), footprint.floor)
    return dict(scene=SCENE, source_sha256=SHA256, budget={"build_sites": 362, "gallery_low": 96,
                "confirm_low": 40, "confirm_high": 40, "pilot_high": 72},
                geometry_only=True, floor_world_z_m=FLOOR_FRAME_Z,
                local_floor_below_reference_camera_base_m=floors.min().item(),
                local_floor_above_reference_camera_base_m=floors.max().item(),
                mesh_vertices=len(room.vertices), mesh_triangles=len(room.faces),
                raw_mesh_bounds_m=[room.vertices.min(axis=0).tolist(), room.vertices.max(axis=0).tolist()],
                common_free_grid_resolution_m=GRID_M, common_guarded_area_m2=footprint.area,
                eligible_two_heading_build_cells=eligible, footprint_radius_with_margin_m=FOOTPRINT_M,
                min_camera_surface_m=clearance, required_camera_surface_m=CAMERA_NEAR_SPHERE_M,
                build_query_base_band_m=HELDOUT_BAND_M,
                nearest_build_xy_m={f"p{q}": float(np.percentile(nearest, q)) for q in (0, 10, 25, 50, 75, 90, 100)},
                routes=[dict(segment=f"confirm{i}", ends=r["ends"].tolist(), length_m=PATH_LENGTH_M,
                             yaw_deg=r["yaw_deg"], min_grid_gap_m=r["min_grid_gap_m"])
                        for i, r in enumerate(routes)], route_pairs=route_pairs,
                joint_gallery_coverage_n=int(qualified.any(axis=1).sum()), joint_gallery_coverage_d=len(low),
                per_query=per_query, seeds=SEEDS,
                linear_base_acquisition_lower_bound_m=float(np.linalg.norm(np.diff(
                    np.asarray([row["base_xy_m"] for row in build[::2]]), axis=0), axis=1).sum()))


def prepare(asset, out):
    from .room_sensor import Room

    lists = out / "lists"
    if lists.exists():
        raise FileExistsError(lists)
    room = Room(asset)
    footprint = Footprint(room)
    routes = confirm_routes(room, footprint)
    build, eligible = build_rows(room, footprint, routes)
    query, gallery = evaluation_rows(routes)
    calibration = calibration_rows(room, footprint, build + query + gallery)
    report = spatial_checks(room, build, query, gallery, routes, eligible, footprint)
    groups, scouts = acquisition_groups(build)
    named = dict(build=build, gallery_low=gallery, confirm=query, confirm_low=query[1::2],
                 confirm_high=query[::2], calibration=calibration)
    pending = out / "lists.pending"
    pending.mkdir()
    for role, rows in named.items():
        write(pending / (role + ".json"), room_spec(rows))
    write(pending / "groups.json", groups)
    write(pending / "scouts.json", dict(scouts=scouts, seed=SEEDS["scouts"]))
    write(pending / "geometry.json", report)
    write(pending / "lock.json", dict(scene=SCENE, glb_sha256=SHA256, geometry_only=True, files=files(pending)))
    pending.replace(lists)
    return report
