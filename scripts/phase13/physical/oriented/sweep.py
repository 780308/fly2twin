"""Bound exact convex primitive sweeps against the loaded triangles and floor."""

from dataclasses import dataclass
import ctypes as ct

import numpy as np
from scipy.spatial.transform import Rotation
import shapely as shp

from .scene import KINDS


SEARCH_M = 1.0
EROSION_M = .0002
NUMERICAL_M = 1e-7
MICRO_BRIDGE_M = .01
TURN_STEP_DEG = 2.
ANGLES = np.linspace(0., 2*np.pi, 72, endpoint=False)
DIRECTIONS = np.c_[np.cos(ANGLES), np.sin(ANGLES), np.zeros(len(ANGLES))]


@dataclass(frozen=True)
class Motion:
    label: str
    start: np.ndarray
    stop: np.ndarray
    yaw: float
    unseen_half_angle: float = 0.


def rotations(label, point, first, last, step_deg):
    delta = (last-first+np.pi) % (2*np.pi)-np.pi
    if abs(delta) <= NUMERICAL_M:
        return []
    intervals = int(np.ceil(abs(delta) / np.deg2rad(step_deg)))
    return [Motion(label, point, point, first + delta*i/intervals, abs(delta)/(2*intervals))
            for i in range(intervals+1)]


def route_motions(initial, goal, waypoints, height, parked_yaw, step_deg):
    points = np.array([initial, *waypoints, goal], dtype=float)
    if points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Route must use finite Z-up 3D positions")
    points[:, 2] = height
    delta = np.diff(points[:, :2], axis=0)
    each_length = np.linalg.norm(delta, axis=-1)
    nonzero = each_length > 1e-12
    if not nonzero.any():
        raise ValueError("Route requires a direction of travel")
    headings = np.arctan2(delta[:,1], delta[:,0])
    nominal = np.flatnonzero(each_length > MICRO_BRIDGE_M)
    if not len(nominal):
        nominal = np.flatnonzero(nonzero)
    has_bridges = bool(waypoints)
    motions = []
    for i in np.flatnonzero(nonzero):
        is_bridge = has_bridges and i in (0,len(delta)-1)
        label = ("start_bridge" if i == 0 else "end_bridge") if is_bridge else "translation"
        yaw = headings[i]
        if is_bridge and each_length[i] <= MICRO_BRIDGE_M:
            yaw = headings[nominal[0] if i == 0 else nominal[-1]]
            label += "_inherited_yaw"
        if motions:
            motions.extend(rotations("interior_turn", points[i], motions[-1].yaw, yaw, step_deg))
        motions.append(Motion(label, points[i], points[i+1], float(yaw)))
    terminal = {
        "start_turn": rotations("start_turn", points[0], parked_yaw, motions[0].yaw, step_deg),
        "goal_turn": rotations("goal_turn", points[-1], motions[-1].yaw, parked_yaw, step_deg),
    }
    return motions, terminal, each_length.tolist()


class Triangles:
    def __init__(self, triangles):
        self.triangles = triangles
        self.low, self.high = triangles.min(axis=1), triangles.max(axis=1)

    def ordered(self, lo, hi):
        proxy = np.linalg.norm(np.maximum(np.maximum(lo-self.high, self.low-hi), 0), axis=1)
        ids = np.flatnonzero(proxy <= SEARCH_M + NUMERICAL_M)
        ids = ids[np.argsort(proxy[ids], kind="stable")]
        return ids, self.triangles[ids], np.maximum(0, proxy[ids]-NUMERICAL_M)


class Kernel:
    def __init__(self, library):
        self.binary = ct.CDLL(str(library.resolve(strict=True)))
        array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        self.check = self.binary.check_triangles
        self.check.argtypes = [ct.c_int, ct.c_int, array, array, array, array, ct.c_int, array, array,
                               ct.c_double, ct.c_double, array]
        self.check.restype = ct.c_int

    def distances(self, shape, motion, attitude, obstacles, pose_error, unseen_error):
        axes = np.eye(3)
        lo = np.minimum(np.diag(shape.support(-axes,motion.start,attitude)), np.diag(shape.support(-axes,motion.stop,attitude)))
        hi = np.maximum(np.diag(shape.support(axes,motion.start,attitude)), np.diag(shape.support(axes,motion.stop,attitude)))
        identifiers, triangles, proxy = obstacles.ordered(lo,hi)
        result = np.zeros(13)
        orientation = attitude @ shape.rotation
        index = self.check(KINDS[shape.kind], shape.axis, shape.dimensions,
                           motion.start + attitude @ shape.center, motion.stop + attitude @ shape.center,
                           np.ascontiguousarray(orientation.T), len(identifiers), triangles, proxy, SEARCH_M, EROSION_M, result)
        insertion = max(0.,result[12]-pose_error)
        certificate = result[2] != 0 and insertion > 0.
        return {"lower_m": max(0.,float(result[0])-pose_error-unseen_error),
                "upper_m": float(result[1])+pose_error if np.isfinite(result[1]) else None,
                "certified_overlap": bool(certificate), "triangle": int(identifiers[index]) if index >= 0 else None,
                "shape_witness_world_m": result[3:6].tolist() if index >= 0 else None,
                "triangle_witness_world_m": result[6:9].tolist() if index >= 0 else None,
                "related_triangle_world_m": triangles[index].tolist() if index >= 0 else None,
                "interior_triangle_witness_world_m": result[9:12].tolist() if certificate else None,
                "interior_depth_lower_m": float(insertion) if certificate else None,
                "pose_position_error_bound_m": pose_error, "between_rotation_samples_error_bound_m": unseen_error}


def projected_envelopes(shape, motion, attitude):
    first = shape.support(DIRECTIONS, motion.start, attitude)
    last = shape.support(DIRECTIONS, motion.stop, attitude)
    offsets_first = np.sum(first * DIRECTIONS, axis=1)
    offsets_last = np.sum(last * DIRECTIONS, axis=1)
    extremes = np.where((offsets_first >= offsets_last)[:, None], first, last)
    offset = np.maximum(offsets_first, offsets_last)
    normals = DIRECTIONS[:, :2]
    lines = np.stack((normals,np.roll(normals,-1,axis=0)),axis=1)
    values = np.stack((offset,np.roll(offset,-1)),axis=1)
    vertices = np.linalg.solve(lines, values[..., None])[..., 0]
    return shp.MultiPoint(extremes[:, :2]).convex_hull, shp.Polygon(vertices)


def supported_path(floor, boundary, footprint, uncertainty):
    inside = floor.covers(footprint)
    clearance = float(boundary.distance(footprint)) if inside else 0.
    return bool(inside and clearance >= uncertainty), clearance


def bounding_radius(shape):
    size = shape.dimensions
    radius = np.linalg.norm(size) if shape.kind == "Cube" else np.hypot(size[0], size[1])
    return float(np.linalg.norm(shape.center) + radius)


def sections(motions, shapes, offsets, kernel, floor, obstacle_mesh, roll, pitch, pose_error):
    floor_mesh = Triangles(floor)
    floor_union = shp.union_all(shp.polygons(floor[..., :2]))
    boundary = floor_union.boundary
    shp.prepare(floor_union)
    rows = []
    for step, motion in enumerate(motions):
        attitude = Rotation.from_euler("xyz", [roll,pitch,motion.yaw]).as_matrix()
        for shape in shapes:
            radius = bounding_radius(shape)
            pose_bound = float(pose_error[0] + radius*sum(pose_error[1:]))
            rotation_bound = radius*motion.unseen_half_angle
            uncertainty = pose_bound + rotation_bound
            distance = kernel.distances(shape,motion,attitude,obstacle_mesh,pose_bound,rotation_bound)
            inner, outer = projected_envelopes(shape,motion,attitude)
            known_footprint, footprint_clearance = supported_path(floor_union,boundary,outer,uncertainty)
            footprint_gap = not floor_union.covers(inner)
            ground = None
            if shape.supports_ground:
                contacts = [shape.support([[0,0,-1]],p,attitude)[0] for p in (motion.start,motion.stop)]
                contact_xy = np.asarray(contacts)[:, :2]
                trace = shp.Point(contact_xy[0]) if (contact_xy == contact_xy[0]).all() else shp.LineString(contact_xy)
                known, support_boundary = supported_path(floor_union,boundary,trace,uncertainty)
                floor_contact, _ = offsets["floor"]
                contact_band = (floor_contact or 0.) + (shape.contact_offset or 0.)
                gap = float(contacts[0][2])
                ground = {"known_support": bool(known and abs(gap)+uncertainty <= contact_band),
                          "nominal_gap_to_floor_m": gap, "contact_band_m": contact_band,
                          "support_boundary_distance_m": support_boundary, "contacts_world_m": np.asarray(contacts).tolist()}
            obstacle_offset, _ = offsets["obstacles"]
            band_limit = None if obstacle_offset is None or shape.contact_offset is None else obstacle_offset+shape.contact_offset
            distance["authored_offset_band_m"] = band_limit
            distance["other_offset_budget_lower_m"] = distance["lower_m"]-shape.contact_offset if shape.contact_offset is not None else None
            distance["band_status"] = ("UNAUTHORED_OTHER_OFFSET" if band_limit is None else
                                       "OUTSIDE" if distance["lower_m"] > band_limit else
                                       "INSIDE" if distance["upper_m"] is not None and distance["upper_m"] < band_limit else "UNRESOLVED")
            unintentional_floor = None if shape.supports_ground else kernel.distances(shape,motion,attitude,floor_mesh,pose_bound,rotation_bound)
            rows.append({"section": step, "motion": motion.label, "yaw_rad": motion.yaw,
                         "base_start_world_m":motion.start.tolist(),"base_stop_world_m":motion.stop.tolist(),
                         "shape": shape.path, "obstacle": distance,
                         "ground_contact": ground, "non_support_floor": unintentional_floor,
                         "footprint": {"fully_observed": known_footprint, "nominal_inner_footprint_gap": footprint_gap,
                                       "distance_to_floor_boundary_m": footprint_clearance}})
    return rows


def aggregate(rows):
    if not rows:
        return {"status":"NO_ROTATION_DEFINED"}
    obstacles = [row["obstacle"] for row in rows]
    floor = [row["non_support_floor"] for row in rows if row["non_support_floor"] is not None]
    lower = min(x["lower_m"] for x in obstacles+floor)
    collision = any(x["certified_overlap"] for x in obstacles+floor)
    support = all(row["ground_contact"]["known_support"] for row in rows if row["ground_contact"] is not None)
    uppers = [x["upper_m"] for x in obstacles+floor if x["upper_m"] is not None]
    obstacle_uppers = [x["upper_m"] for x in obstacles if x["upper_m"] is not None]
    closest = min((row for row in rows if row["obstacle"]["upper_m"] is not None),
                  key=lambda row: (not row["obstacle"]["certified_overlap"],row["obstacle"]["upper_m"]), default=None)
    return {"status":"BLOCKED" if collision else "UNKNOWN_GAP" if lower <= 0 else "PASS" if support else "UNKNOWN_SUPPORT",
            "all_shapes_non_support_gap_lower_m":lower, "all_shapes_non_support_gap_upper_m": min(uppers,default=None),
            "obstacle_gap_lower_m":min(x["lower_m"] for x in obstacles),
            "obstacle_gap_upper_m":min(obstacle_uppers,default=None), "obstacle_witness":closest,
            "non_support_floor_gap_lower_m":min(x["lower_m"] for x in floor),
            "all_three_contacts_supported":support,"full_projected_footprint_observed":all(row["footprint"]["fully_observed"] for row in rows),
            "nominal_projected_footprint_has_gap":any(row["footprint"]["nominal_inner_footprint_gap"] for row in rows),
            "certified_non_support_floor_overlap":any(x["certified_overlap"] for x in floor),
            "certified_obstacle_overlap":any(x["certified_overlap"] for x in obstacles),
            "sections":1+max(row["section"] for row in rows)}
