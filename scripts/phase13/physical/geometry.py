"""Common cylindrical static sweep for composed USD and independent surface geometry."""

from itertools import pairwise
from pathlib import Path

import numpy as np
import shapely as shp

from .freeze import CELL, HEIGHT, MAX_SLOPE, MAX_STEP, RADIUS, digest
from .grid import EPS, line_xy


FLOOR_PRIM = "/World/Collision/Floor"
ROBOT_PRIM = "/World/DynamicRobot"
CLEARANCE_SEARCH = 1.0
SUPPORT_SAMPLE_SPACING = CELL / 4
GEOMETRY_EPS = 1e-7


def mesh_triangles(stage_path):
    """Load enabled static collision meshes, with their authored world transforms."""
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(stage_path))
    if not stage or UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError(f"Expected composed Z-up metric stage: {stage_path}")
    info = {"stage": str(stage_path), "layers": [], "scene_colliders": [], "robot_colliders_excluded": []}
    for layer in sorted(stage.GetUsedLayers(), key=lambda item: item.realPath):
        if layer.realPath:
            info["layers"].append({"path": layer.realPath, "sha256": digest(Path(layer.realPath))})
    floor = None
    obstacles = []
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        path = str(prim.GetPath())
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        if prim.GetPath().HasPrefix(Sdf.Path(ROBOT_PRIM)):
            info["robot_colliders_excluded"].append(path)
            continue
        if not prim.IsA(UsdGeom.Mesh) or UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() != "none":
            raise ValueError(f"Cannot statically sweep non-triangular collision representation: {path}")
        mesh = UsdGeom.Mesh(prim)
        points_attr = mesh.GetPointsAttr()
        local = np.asarray(points_attr.Get(), dtype=float)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        holes = mesh.GetHoleIndicesAttr().Get()
        if not (counts == 3).all() or (holes is not None and len(holes)):
            raise ValueError(f"Expected a triangle mesh without hole-face overrides: {path}")
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        matrix = np.asarray(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float).T
        world = local @ matrix[:3, :3].T + matrix[:3, 3]
        triangles = world[faces]
        info["scene_colliders"].append({"prim": path, "role": "support" if path == FLOOR_PRIM else "obstacle",
                                       "layer": points_attr.GetPropertyStack()[0].layer.realPath,
                                       "vertices": len(local), "triangles": len(triangles),
                                       "world_from_mesh": matrix.tolist(),
                                       "bounds_m": [world.min(axis=0).tolist(), world.max(axis=0).tolist()]})
        if path == FLOOR_PRIM:
            floor = triangles
        else:
            obstacles.append(triangles)
    if floor is None or not obstacles:
        raise ValueError(f"Expected separate support and obstacle colliders in {stage_path}")
    return floor, np.concatenate(obstacles), info


def normal_slopes(triangles):
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    vz = np.divide(abs(normals[:, 2]), lengths, out=np.zeros_like(lengths), where=lengths > EPS)
    return normals, lengths, np.rad2deg(np.arccos(vz.clip(0, 1)))


def clip_z(polygon, z, positive):
    result = []
    for a, b in pairwise([polygon[-1], *polygon]):
        a_in = a[2] >= z if positive else a[2] <= z
        b_in = b[2] >= z if positive else b[2] <= z
        if a_in != b_in:
            result.append(a + (z - a[2]) / (b[2] - a[2]) * (b - a))
        if b_in:
            result.append(b)
    return result


def clipped_projection(triangle, bottom, top):
    low = clip_z(triangle, bottom, True)
    high = clip_z(low, top, False) if len(low) else []
    if not high:
        return shp.GeometryCollection()
    return shp.MultiPoint(np.array(high)[:, :2]).convex_hull


class SurfaceChecker:
    def __init__(self, floor, obstacles):
        normals, areas2, slopes = normal_slopes(floor)
        surface = (areas2 > EPS) & (abs(normals[:, 2]) > EPS)
        self.floor_slope = slopes[surface]
        self.normals = normals[surface]
        self.floor = floor[surface]
        floor_xy = shp.polygons(self.floor[..., :2])
        self.floor_tree = shp.STRtree(floor_xy)
        self.support = shp.union_all(floor_xy[self.floor_slope <= MAX_SLOPE + EPS])
        self.support_boundary = self.support.boundary
        self.obstacles = obstacles
        self.obstacle_min = obstacles.min(axis=1)
        self.obstacle_max = obstacles.max(axis=1)
        self.obstacle_tree = shp.STRtree(shp.box(self.obstacle_min[:, 0], self.obstacle_min[:, 1],
                                                self.obstacle_max[:, 0], self.obstacle_max[:, 1]))

    def ground_heights(self, stations):
        locations = shp.points(stations[:, :2])
        samples, faces = self.floor_tree.query(locations, predicate="dwithin", distance=GEOMETRY_EPS)
        dz = (self.normals[faces, :2] * (stations[samples, :2] - self.floor[faces, 0, :2])).sum(axis=1)
        heights = self.floor[faces, 0, 2] - dz / self.normals[faces, 2]
        order = np.argsort(abs(heights - stations[samples, 2]), kind="stable")
        ordered_samples, positions = np.unique(samples[order], return_index=True)
        actual = np.full(len(stations), np.nan)
        actual[ordered_samples] = heights[order[positions]]
        return actual

    def stations(self, points):
        stations = [points[0]]
        for a, b in pairwise(points):
            intervals = max(1, int(np.ceil(np.linalg.norm(b[:2] - a[:2]) / SUPPORT_SAMPLE_SPACING)))
            stations.extend(np.linspace(a, b, intervals + 1)[1:])
        return np.array(stations)

    def obstacle_distance(self, line, bottom, top):
        if top < bottom:
            return np.inf, None
        low, high = np.asarray(line.bounds).reshape(2, 2)
        box = shp.box(*(low - CLEARANCE_SEARCH), *(high + CLEARANCE_SEARCH))
        candidates = self.obstacle_tree.query(box)
        candidates = candidates[(self.obstacle_min[candidates, 2] <= top) & (self.obstacle_max[candidates, 2] >= bottom)]
        if not len(candidates):
            return np.inf, None
        projected = [clipped_projection(triangle, bottom, top) for triangle in self.obstacles[candidates]]
        distances = shp.distance(line, projected)
        if not np.isfinite(distances).any():
            return np.inf, None
        index = int(np.nanargmin(distances))
        minimum = float(distances[index])
        if minimum > CLEARANCE_SEARCH:
            return np.inf, None
        proximity = shp.get_coordinates(shp.shortest_line(line, projected[index]))
        return minimum, {"centerline_xy_m": proximity[0].tolist(), "surface_xy_m": proximity[-1].tolist(),
                         "obstacle_triangle": int(candidates[index]), "body_height_z_interval_m": [bottom, top]}

    def sweep(self, points, radius):
        points = np.array(points, dtype=float)
        line = line_xy(points)
        stations = self.stations(points)
        measured_heights = self.ground_heights(stations)
        supported = np.isfinite(measured_heights)
        nominal = measured_heights.copy()
        nominal[~supported] = 0.0
        support_clearance = (float(shp.distance(line, self.support_boundary))
                             if not self.support.is_empty and self.support.covers(line) else 0.0)
        footprint_fully_supported = bool(supported.all() and support_clearance + GEOMETRY_EPS >= RADIUS)
        active_floor = self.floor_tree.query(line, predicate="dwithin", distance=RADIUS + GEOMETRY_EPS)
        max_slope = float(self.floor_slope[active_floor].max()) if len(active_floor) else None
        measured_steps = abs(np.diff(measured_heights))
        known_steps = measured_steps[np.isfinite(measured_steps)]
        max_step = float(known_steps.max()) if len(known_steps) else None
        segments = []
        if np.ptp(nominal) <= GEOMETRY_EPS:
            segments.append((line, float(nominal.min()), float(nominal.max())))
        else:
            for i, (a, b) in enumerate(pairwise(stations)):
                lo, hi = sorted(nominal[i:i + 2])
                segments.append((line_xy([a, b]), float(lo), float(hi)))
        certain_distance, possible_distance = np.inf, np.inf
        nearest = None
        for segment, lo, hi in segments:
            lower, contact = self.obstacle_distance(segment, hi + GEOMETRY_EPS, lo + HEIGHT)
            if lower < certain_distance:
                certain_distance, nearest = lower, contact
            if hi - lo <= GEOMETRY_EPS:
                possible_distance = min(possible_distance, lower)
            else:
                upper, _ = self.obstacle_distance(segment, lo + GEOMETRY_EPS, hi + HEIGHT)
                possible_distance = min(possible_distance, upper)
        blocked_reason = [reason for condition, reason in ((certain_distance <= radius + GEOMETRY_EPS, "collision"),
                                                            (max_slope is not None and max_slope > MAX_SLOPE + EPS, "slope"),
                                                            (max_step is not None and max_step > MAX_STEP + EPS, "step")) if condition]
        unknown_reason = [reason for condition, reason in ((not footprint_fully_supported, "support_footprint_gap"),
                                                            (certain_distance > radius + GEOMETRY_EPS and possible_distance <= radius + GEOMETRY_EPS,
                                                             "body_height_interval_overlap")) if condition]
        return {"status": "BLOCKED" if blocked_reason else "UNKNOWN" if unknown_reason else "PASS",
                "blocked_reason": blocked_reason, "unknown_reason": unknown_reason,
                "support_stations": len(stations), "supported_stations": int(supported.sum()),
                "support_centerline_to_boundary_m": support_clearance,
                "maximum_ground_slope_deg": max_slope, "maximum_station_height_change_m": max_step,
                "nearest_triangle_centerline_upper_m": float(certain_distance) if np.isfinite(certain_distance) else None,
                "nearest_triangle_centerline_lower_m": float(possible_distance) if np.isfinite(possible_distance) else None,
                "clearance_after_effective_radius_lower_m": float(min(CLEARANCE_SEARCH, possible_distance) - radius),
                "distance_search_radius_m": CLEARANCE_SEARCH, "nearest_triangle": nearest}
