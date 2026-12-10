"""Verify the historical S20 inputs and prepare the measured Phase VII presentation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "phase6/scenes"))
from prepare import Field, audit_mesh

FLOOR_STEP_M = 0.005
VIEW_LIDAR_CUT_M = 1.45
ROUTE_IDS = ("closed_loop", "straight", "turn", "narrow")


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition, description):
    if not condition:
        raise ValueError(description)


def read_collision_ply(path, vertices_n, faces_n):
    with path.open("rb") as stream:
        header = []
        for line in stream:
            header.append(line)
            if line == b"end_header\n":
                break
        check(header[:2] == [b"ply\n", b"format binary_little_endian 1.0\n"], str(path))
        check(f"element vertex {vertices_n}\n".encode() in header, str(path))
        check(f"element face {faces_n}\n".encode() in header, str(path))
        points = np.fromfile(stream, dtype="<f4", count=vertices_n*3).reshape((-1, 3))
        face_dtype = np.dtype([("n", "u1"), ("xyz", "<i4", (3,))])
        packed = np.fromfile(stream, dtype=face_dtype, count=faces_n)
        check(len(packed) == faces_n and np.all(packed["n"] == 3) and not stream.read(1), str(path))
    return points, packed["xyz"]


class FloorSurface:
    """Interpolate the actual upward-wound triangles with no height fallback."""

    def __init__(self, vertices, faces, origin, resolution, plane, supported):
        self.origin = origin[:2]
        self.cell = resolution
        self.shape = supported.shape
        triangles = vertices[faces].astype(float)
        offset = triangles[:, :, 2] - (triangles[:, :, :2] @ plane[:2] + plane[2])
        self.top = triangles[np.all(abs(offset) < 1e-5, axis=1)]
        normals = np.cross(self.top[:, 1] - self.top[:, 0], self.top[:, 2] - self.top[:, 0])
        check(np.all(normals[:, 2] > 0), "Floor top must face up")
        ij = np.floor((self.top.mean(axis=1)[:, :2] - self.origin) / self.cell).astype(int)
        unique, counts = np.unique(ij, axis=0, return_counts=True)
        check(np.array_equal(unique, np.argwhere(supported)) and np.all(counts == 2),
              "Floor top must contain exactly two triangles per repeat-supported tile")
        flat = np.ravel_multi_index(ij.T, self.shape)
        self.index = np.full((supported.size, 2), -1, dtype=int)
        self.index[np.unique(flat)] = np.argsort(flat, kind="stable").reshape((-1, 2))
        normalized_area = normals[:, 2] / (self.cell**2)
        check(np.max(abs(normalized_area - 1)) < 4e-5, "Floor top triangles must each cover half a tile")
        # The two right-handed half-tiles have disjoint interiors exactly when
        # their sole shared edge is the cell diagonal and the other two edges are on the tile boundary.
        sorted_faces = self.top[np.argsort(flat, kind="stable")].reshape(-1, 2, 3, 3)
        shared = np.all(sorted_faces[:, 0, :, None] == sorted_faces[:, 1, None, :], axis=-1)
        check(np.all(shared.sum(axis=(1, 2)) == 2), "Duplicate or disconnected floor coplanar faces")
        endpoints = sorted_faces[:, 0][shared.any(axis=2)].reshape(-1, 2, 3)
        check(np.allclose(abs(endpoints[:, 1, :2] - endpoints[:, 0, :2]), self.cell, atol=2e-6),
              "The floor halves must meet on a tile diagonal")
        self.normal = np.mean(normals / np.linalg.norm(normals, axis=1, keepdims=True), axis=0).tolist()

    def heights(self, xy):
        ij = np.floor((xy - self.origin) / self.cell).astype(int)
        result = np.full(len(xy), np.nan)
        # Check adjoining cells as well for exact cell-edge or float32 vertex hits.
        for delta in ((0, 0), (0, -1), (-1, 0), (-1, -1), (0, 1), (1, 0), (1, 1), (-1, 1), (1, -1)):
            test = ij + delta
            valid = np.isnan(result) & np.all((test >= 0) & (test < self.shape), axis=1)
            rows = np.flatnonzero(valid)
            first, second = self.index[np.ravel_multi_index(test[valid].T, self.shape)].T
            for ids in (first, second):
                candidates = (ids >= 0) & np.isnan(result[rows])
                selected = rows[candidates]
                a, b, c = self.top[ids[candidates]].transpose(1, 0, 2)
                u, v, d = b - a, c - a, xy[selected] - a[:, :2]
                den = u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]
                s = (d[:, 0]*v[:, 1] - d[:, 1]*v[:, 0])/den
                t = (u[:, 0]*d[:, 1] - u[:, 1]*d[:, 0])/den
                hit = (s >= -1e-5) & (t >= -1e-5) & (s + t <= 1 + 1e-5)
                result[selected[hit]] = (a[:, 2] + s*u[:, 2] + t*v[:, 2])[hit]
        return result

    def xyz(self, xy):
        xy = np.asarray(xy)
        z = self.heights(xy)
        check(np.isfinite(z).all(), "Route point lacks mesh support")
        return np.column_stack((xy, z))


def sample_route(waypoints):
    chunks = []
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b-a)/FLOOR_STEP_M)))
        chunks.append(np.linspace(a, b, n, endpoint=False))
    return np.vstack([*chunks, waypoints[-1:]])


def topology(collision, plane, floor, route_xy, grid, occupancy):
    report = audit_mesh(collision, plane)
    for kind, item in report.items():
        vertices = collision[f"{kind}_v"]
        faces = collision[f"{kind}_f"]
        edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        snapped = vertices[unique[counts > 2]]
        check(not (item["degenerate"] or item["duplicate_faces"] or item["open_edges"]),
              f"Unexpected defective {kind} collision geometry")
        item["nonmanifold_incident_face_counts"] = np.unique(counts[counts > 2]).tolist()
        item["min_max_xyz_m"] = [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()]
        item["cause"] = "Globally shared grid vertices join diagonally adjacent voxel volumes along edges"
        if kind == "floor":
            from scipy.spatial import cKDTree
            check((np.sum(abs(snapped[:, 0, :2] - snapped[:, 1, :2]), axis=1) < 1e-6).all(),
                  "Historical non-manifold floor edges must be vertical")
            clearance = cKDTree(snapped[:, 0, :2]).query(route_xy)[0].min()
            item["non_manifold_edge_min_route_center_distance_lower_m"] = float(clearance-FLOOR_STEP_M/2)
            item["full_route_envelope_clear_of_nonmanifold_edges"] = bool(clearance-FLOOR_STEP_M/2 > grid["envelope_radius_m"])
            check(item["full_route_envelope_clear_of_nonmanifold_edges"], "A floor topology seam touches the route envelope")
    collision_overlap = np.argwhere(occupancy["state"] == 1)
    obstacle_faces = collision["obstacle_v"][collision["obstacle_f"]].astype(float)
    # Historical obstacle coordinates lie on the regular voxel lattice. Calculate
    # the co-volume of the supported floor slab with the source obstacle mask
    # using the exact Phase II classifier, separately from mesh duplicate faces.
    offset = occupancy["grid_origin_m"]
    resolution = float(occupancy["resolution_m"])
    centers = offset + (collision_overlap + .5)*resolution
    # Phase II's body_bottom_m is read by the caller from the archived map receipt.
    bottom = float(grid["phase2_body_bottom_m"])
    rel = centers[:, 2] - centers[:, :2] @ plane[:2] - plane[2]
    in_obstacles = rel >= bottom-resolution/2+1e-8
    selected = collision_overlap[in_obstacles]
    xyz = centers[in_obstacles]
    support = occupancy["floor_evidence_frames"][tuple(selected[:, :2].T)] >= 2
    floor_xy = xyz[:, :2] @ plane[:2] + plane[2]
    variance = abs(plane[:2]).sum()*resolution/2
    overlap_possible = support & (xyz[:, 2]-resolution/2 < floor_xy+variance) & (xyz[:, 2]+resolution/2 > floor_xy-resolution-variance)
    overlap_cells = selected[overlap_possible]
    report["support_top_normal"] = floor.normal
    report["top_nonoverlap_and_no_hole_inside_supported_tiles"] = True
    report["potential_floor_slab_obstacle_overlap_cells_n"] = len(overlap_cells)
    report["phase2_predicate_predicted_obstacle_voxels_n"] = len(selected)
    if len(overlap_cells):
        centers_xy = offset[:2] + (overlap_cells[:, :2]+.5)*resolution
        from scipy.spatial import cKDTree
        distance = cKDTree(centers_xy).query(route_xy)[0].min()
        lower = float(distance - resolution/np.sqrt(2) - FLOOR_STEP_M/2)
        report["potential_overlap_min_route_center_distance_lower_m"] = lower
        check(lower > grid["envelope_radius_m"], "An obstacle/floor overlap cell reaches the route envelope")
    normals = np.cross(obstacle_faces[:, 1]-obstacle_faces[:, 0], obstacle_faces[:, 2]-obstacle_faces[:, 0])
    normal_axis = np.argmax(abs(normals), axis=1)
    check(np.all(np.count_nonzero(abs(normals) > 1e-8, axis=1) == 1), "Voxel obstacles must be axis-aligned")
    normalized = np.zeros(len(normals), dtype=float)
    normalized[:] = normals[np.arange(len(normals)), normal_axis]
    unit = np.eye(3)[normal_axis] * np.sign(normalized)[:, None]
    centers_face = obstacle_faces.mean(axis=1)
    inner = np.floor((centers_face - unit*(resolution/4) - offset)/resolution).astype(int)
    outer = np.floor((centers_face + unit*(resolution/4) - offset)/resolution).astype(int)
    mask = np.zeros(occupancy["state"].shape, dtype=bool)
    mask[tuple(selected.T)] = True
    inside = np.all((outer >= 0) & (outer < mask.shape), axis=1)
    check(np.all(mask[tuple(inner.T)]) and not mask[tuple(outer[inside].T)].any(),
          "A measured obstacle face does not wind from the historical solid voxel to its exterior")
    report["obstacle"]["outward_winding_triangles_n"] = len(normals)
    return report


def nearby_unknown_guards(state, origin, cell):
    # Exact Free/Unknown edges from the Phase VI close-to-floor costmap.
    pieces = []
    for axis in (0, 1):
        lower = np.take(state, np.arange(state.shape[axis]-1), axis=axis)
        upper = np.take(state, np.arange(1, state.shape[axis]), axis=axis)
        both = ((lower == 0) & (upper == -1)) | ((lower == -1) & (upper == 0))
        ij = np.argwhere(both)
        ij[:, axis] += 1
        start = origin[:2] + ij*cell
        end = start.copy()
        end[:, 1-axis] += cell
        pieces.append(np.stack((start, end), axis=1))
    return np.concatenate(pieces)


def run(work, out):
    phase2 = work / "phase2_20261201/m6_floor9_02"
    phase5 = work / "phase5_20261208/p0_patrol_01"
    phase6 = work / "phase6_20261208"
    package = phase5 / "package"
    execution = phase6 / "p1_exec_01"
    planning = phase6 / "p1_plan_01"
    coord = read_json(package / "coordinates.json")
    recording = read_json(phase2 / "recording/recording.json")
    historical = read_json(execution / "physx_execution.json")
    plan = read_json(planning / "experiment.json")
    actual_plan = read_json(phase6 / "p1_plan_02/experiment.json")
    check({**plan, "name": "s20"} == actual_plan, "Route plan and executed route differ")
    sources = {}
    files = [*sorted(p for p in package.iterdir() if p.is_file()),
             phase5 / "source_commit.txt", phase5 / "code.sha256",
             phase2 / "recording/rays.npz", phase2 / "recording/recording.json",
             phase2 / "inputs.sha256", phase2 / "source_commit.txt", Path(recording["raw_bag"]),
             planning / "experiment.json", planning / "costmap.npz", phase6 / "p1_plan_02/experiment.json",
             phase6 / "p1_plan_02/source.usdc", phase6 / "p1_plan_02/planning_receipt.json",
             execution / "source_commit.txt", execution / "code.sha256", execution / "isaac_image_id.txt",
             execution / "source_layers_readback.json", execution / "physx_execution.json",
             execution / "trajectory_closed_loop.csv", execution / "contacts_closed_loop.csv",
             *(execution / name for name in historical["model_files_sha256"])]
    for path in files:
        sources[str(path)] = {"sha256": digest(path), "bytes": path.stat().st_size}
    for entry in read_json(package / "sources.json").values():
        original = Path(entry["path"])
        if str(original) not in sources:
            sources[str(original)] = {"sha256": digest(original), "bytes": original.stat().st_size}
        check(sources[str(original)]["sha256"] == entry["sha256"], f"Historical manifest mismatch {original}")
        packaged = package / original.name
        if packaged.name in {"occupancy.npz", "collision.npz", "floor_collision.ply", "obstacle_collision.ply"}:
            check(sources[str(packaged)]["sha256"] == entry["sha256"], f"Phase V copy mismatch {packaged}")
    for name, reference in historical["model_files_sha256"].items():
        check(sources[str(execution / name)]["sha256"] == reference, f"Phase VI asset mismatch {name}")
    record = next(row for row in historical["executions"] if row["id"] == "closed_loop")
    for name in ("trajectory", "contact"):
        check(sources[str(execution / record[f"{name}_file"])]["sha256"] == record[f"{name}_sha256"], name)
    check(sources[str(planning / "costmap.npz")]["sha256"] == historical["model_files_sha256"]["costmap.npz"],
          "Planning and execution costmap differ")

    with np.load(package / "collision.npz") as asset:
        collision = dict(asset)
    for kind in ("floor", "obstacle"):
        vertices, faces = collision[kind+"_v"], collision[kind+"_f"]
        ply = read_collision_ply(package / f"{kind}_collision.ply", len(vertices), len(faces))
        check(np.array_equal(vertices, ply[0]) and np.array_equal(faces, ply[1]), f"PLY versus NPZ {kind}")

    with np.load(package / "occupancy.npz") as asset:
        occupancy = dict(asset)
    with np.load(planning / "costmap.npz") as asset:
        grid = dict(asset)
    with np.load(package / "traversability.npz") as asset:
        phase5_traversability_counts = count_states(asset["state_2d"])
        check(np.array_equal(asset["grid_origin_m"], occupancy["grid_origin_m"]), "Phase V origins differ")
    phase2_report = read_json(phase2 / "occupancy_retry/occupancy.json")
    grid["phase2_body_bottom_m"] = phase2_report["body_bottom_m"]
    counts_3d = count_states(occupancy["state"])
    check(counts_3d == {"-1": 1194995, "0": 244958, "1": 72047}, "3D tri-state changed")
    state = grid["state_2d"]
    origin = grid["grid_origin_m"]
    cell = float(grid["resolution_m"])
    plane = grid["floor_plane"]
    check(np.array_equal(origin, coord["map_grid_origin_xyz_m"]) and cell == coord["resolution_m"],
          "Phase VI grid and map frame differ")
    check(np.array_equal(coord["T_world_from_map"], np.eye(4)), "Stage requires map/world identity")
    check(np.allclose(coord["T_map_from_fastlio_camera_init"], occupancy["T_world_from_lio"]), "LiDAR frame mismatch")
    rotation = occupancy["T_world_from_lio"][:3, :3]
    check(np.allclose(rotation.T @ rotation, np.eye(3)) and np.isclose(np.linalg.det(rotation), 1), "Frame is not rigid")
    gravity = rotation @ coord["gravity_lio_m_s2"]
    check(np.allclose(gravity, coord["gravity_map_m_s2"]) and gravity[2] < 0, "Measured gravity is not Z-down")
    with (package / "survey_poses.csv").open() as stream:
        survey = list(csv.DictReader(stream))
    with np.load(phase2 / "recording/rays.npz") as rays:
        pose_stamps = np.array([int(row["lidar_clock_ns"]) for row in survey])
        pose_xyz = np.array([[float(row[key]) for key in ("x_m", "y_m", "z_m")] for row in survey])
        pose_q = np.array([[float(row[key]) for key in ("qx", "qy", "qz", "qw")] for row in survey])
        ray_count = len(rays["packet_index"])
        raw_points = rays["endpoints"][::20] + occupancy["T_world_from_level"][:3, 3]
        check(np.array_equal(rays["pose_stamp_ns"], pose_stamps) and np.all(np.diff(pose_stamps) > 0) and
              np.array_equal(rays["lio_xyz"], pose_xyz) and np.array_equal(rays["lio_xyzw"], pose_q), "Survey CSV is not the ray pose source")
        check(np.allclose(np.linalg.norm(pose_q, axis=1), 1), "Non-unit LiDAR pose quaternion")
    upper = origin + np.asarray(occupancy["state"].shape)*cell
    inside = np.all((raw_points >= origin) & (raw_points < upper), axis=1)
    lidar = np.load(package / "lidar_preview.npy")
    check(np.array_equal(lidar, raw_points[inside].astype(np.float32)), "Visual LiDAR preview frame mismatch")

    floor = FloorSurface(collision["floor_v"], collision["floor_f"], origin, cell, plane,
                         occupancy["floor_evidence_frames"] >= 2)
    authority = read_json(phase6 / "p1_plan_02/planning_receipt.json")
    field = Field(state, origin)
    negative = []
    cases = {c["id"]: c for c in plan["cases"]}
    start = np.asarray(cases["closed_loop"]["waypoints_xy_m"][0])
    for probe in authority["rejected"]:
        if probe["case"] not in {"occupied", "unknown"}:
            continue
        goal = np.asarray(probe["goal_xy_m"])
        idx = tuple(np.floor((goal-origin[:2])/cell).astype(int))
        code = int(state[idx])
        supported = bool(field.allowed[tuple(field.ij(goal))])
        clearance = field.segment(start, goal)
        check(code == probe["state"] and not supported and clearance < grid["min_margin_m"], "Blocked goal accepted")
        negative.append({"label": probe["case"], "xy_m": goal.tolist(), "state": code,
                         "planner_center_admitted": supported, "direct_swept_clearance_lower_m": clearance})
    route_data = {}
    geometry = {**collision, "lidar": lidar}
    all_xy = []
    for name in ROUTE_IDS:
        case = cases[name]
        check(not case["fixture_boxes"], f"Base presentation cannot include {name} fixtures")
        wp = np.asarray(case["waypoints_xy_m"])
        dense = sample_route(wp)
        wp_xyz, dense_xyz = floor.xyz(wp), floor.xyz(dense)
        minimum = min(field.segment(a, b) for a, b in zip(wp[:-1], wp[1:]))
        check(minimum >= grid["min_margin_m"], f"Route fails full envelope margin {name}")
        max_z_jump = float(np.abs(np.diff(dense_xyz[:, 2])).max())
        route_data[name] = {"waypoints_xyz_m": wp_xyz.tolist(), "ground_samples_n": len(dense),
                            "floor_z_min_max_m": [float(dense_xyz[:, 2].min()), float(dense_xyz[:, 2].max())],
                            "max_adjacent_ground_z_change_m": max_z_jump,
                            "max_mesh_minus_archived_plane_m": float(abs(dense_xyz[:, 2] - (dense@plane[:2]+plane[2])).max()),
                            "continuous_envelope_clearance_lower_m": minimum}
        geometry[f"route_{name}"] = dense_xyz
        all_xy.append(dense)
    with (execution / record["trajectory_file"]).open() as source:
        historical_trace = list(csv.DictReader(source))
    historical_xyz = np.array([[float(row[k]) for k in ("x_m", "y_m", "z_m")] for row in historical_trace])
    historical_floor = floor.xyz(historical_xyz[:, :2])
    geometry["history_closed_loop_base"] = historical_xyz
    geometry["history_closed_loop_ground"] = historical_floor
    states_xy = origin[:2] + (np.indices(state.shape).transpose(1, 2, 0) + .5)*cell
    for label, code in (("Unknown", -1), ("Free", 0), ("Occupied", 1)):
        xy = states_xy[state == code]
        mesh_z = floor.heights(xy)
        # Diagnostic symbols use an explicit datum in cells lacking collision support.
        z = np.where(np.isfinite(mesh_z), mesh_z, xy @ plane[:2] + plane[2])
        geometry[f"map_{label}"] = np.column_stack((xy, z))
    segments = nearby_unknown_guards(state, origin, cell)
    edge_xy = segments.reshape(-1, 2)
    geometry["unknown_guard"] = np.column_stack((edge_xy, edge_xy@plane[:2] + plane[2])).reshape(-1, 2, 3)
    collision_receipt = topology(collision, plane, floor, np.vstack(all_xy), grid, occupancy)
    np.savez_compressed(out / "assembly_inputs.npz", **geometry)

    for name in ("dynamic_scene.usdc", "burger_dynamics.usda", "costmap.npz", "model.json"):
        source = execution / name
        shutil.copyfile(source, out / ("phase6_measured_scene.usdc" if name == "dynamic_scene.usdc" else name))
    for name in ("coordinates.json", "occupancy.npz", "traversability.npz", "survey_poses.csv"):
        shutil.copyfile(package / name, out / name)
    replay = read_json(execution / "replay.json")
    replay.update({"exported_scene": "s20_patrol_scene.usdc", "source_layers": ["s20_patrol_scene.usdc"]})
    write_json(out / "replay.json", replay)
    write_json(out / "input_assets.json", sources)
    write_json(out / "scene_preflight.json", {
        "raw_rays_n": ray_count, "visual_lidar_returns_n": len(lidar), "survey_poses_n": len(survey),
        "measured_gravity_world_m_s2": gravity.tolist(), "world_from_fastlio": coord["T_map_from_fastlio_camera_init"],
        "world_from_map": coord["T_world_from_map"], "voxel_origin_xyz_m": origin.tolist(),
        "voxel_resolution_m": cell, "voxel_shape_xyz": list(occupancy["state"].shape),
        "map_upper_xyz_m": upper.tolist(), "3d_occupancy_counts_unknown_free_occupied_codes": counts_3d,
        "phase6_costmap_counts_unknown_free_occupied_codes": count_states(state), "non_free_goal_controls": negative,
        "phase5_traversability_counts_unknown_free_occupied_codes": phase5_traversability_counts,
        "phase5_occupancy_2d_counts_unknown_free_occupied_codes": count_states(occupancy["state_2d"]),
        "routes": route_data, "route_sample_max_spacing_m": FLOOR_STEP_M,
        "base_excluded_fixture_case": "detour (an introduced static box was present in Phase VI)",
        "historical_closed_loop": {"source": str(execution / record["trajectory_file"]), "rows": len(historical_xyz),
                                   "xy_length_m": record["path_length_m"], "status": record["status"],
                                   "base_to_collision_surface_z_m_min_max": [
                                       float((historical_xyz[:, 2]-historical_floor[:, 2]).min()),
                                       float((historical_xyz[:, 2]-historical_floor[:, 2]).max())]},
        "collision": collision_receipt, "visual_cut_world_z_m": VIEW_LIDAR_CUT_M,
        "virtual_unknown_guard_segments_n": len(segments), "virtual_unknown_guard_collision_enabled": False,
        "triangle_overlap_scope": "Indexed top faces, exact tile cover, and potential obstacle/floor slab voxel overlap. Triangle intersection across arbitrary non-walkable geometry was not computed."
    })


def count_states(array):
    counts = {str(code): int(np.count_nonzero(array == code)) for code in (-1, 0, 1)}
    check(sum(counts.values()) == array.size, "Unsupported occupancy code")
    return counts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.work.resolve(), args.output.resolve())
