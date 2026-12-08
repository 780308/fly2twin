"""Prepare a metric patrol package from read-only Phase II LiDAR evidence."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

CODE = Path(__file__).resolve().parent

UNKNOWN, FREE, OCCUPIED = -1, 0, 1


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def level_at(xy, plane):
    return np.asarray(xy) @ plane[:2] + plane[2]


def project(state, centers_z, floor, slope, resolution, bottom, height, support):
    variation = np.abs(slope).sum() * resolution / 2
    relative = centers_z - floor[..., None]
    lower, upper = relative - resolution / 2, relative + resolution / 2
    body = (upper > bottom - variation + 1e-9) & (lower < bottom + height + variation - 1e-9)
    nav = np.full(floor.shape, UNKNOWN, dtype="i1")
    nav[np.all((state == FREE) | ~body, axis=-1) & support] = FREE
    nav[np.any((state == OCCUPIED) & body, axis=-1)] = OCCUPIED
    return nav


def terrain(source, recording, grid, nav, xy, z, resolution):
    floor = grid["floor_model_z_m"]
    plane = grid["floor_plane"]
    support = grid["floor_evidence_frames"] >= 2
    returns = recording["endpoints"] + grid["T_world_from_level"][:3, 3]
    indices = np.floor((returns[:, :2] - grid["grid_origin_m"][:2]) / resolution).astype("i4")
    residual = returns[:, 2] - level_at(returns[:, :2], plane)
    use = (np.abs(residual) <= .08) & (indices >= 0).all(axis=1) & (indices < np.asarray(nav.shape)).all(axis=1)
    flat = np.ravel_multi_index(indices[use].T, nav.shape)
    order = np.argsort(flat, kind="stable")
    cells, starts = np.unique(flat[order], return_index=True)
    offsets = residual[use][order]
    raw_height = np.full(nav.shape, np.nan)
    roughness = np.full(nav.shape, np.nan)
    for cell, begin, end in zip(cells, starts, np.r_[starts[1:], len(offsets)]):
        if support.flat[cell] and end - begin >= 5:
            values = offsets[begin:end]
            raw_height.flat[cell] = floor.flat[cell] + np.median(values)
            roughness.flat[cell] = np.percentile(values, 90) - np.percentile(values, 10)
    local_slope = np.full(nav.shape, np.nan)
    step_proxy = np.full(nav.shape, np.nan)
    for i, j in np.argwhere(np.isfinite(raw_height)):
        rows, cols = np.mgrid[max(0,i-1):i+2, max(0,j-1):j+2]
        rows, cols = rows.clip(0, nav.shape[0]-1), cols.clip(0, nav.shape[1]-1)
        h = raw_height[rows, cols]
        good = np.isfinite(h)
        if good.sum() >= 6:
            design = np.c_[xy[rows[good], cols[good]] - xy[i, j], np.ones(good.sum())]
            fit, _, rank, _ = np.linalg.lstsq(design, h[good], rcond=None)
            if rank == 3:
                local_slope[i, j] = np.degrees(np.arctan(np.linalg.norm(fit[:2])))
        neighbors = [(i+a, j+b) for a,b in ((0,1),(0,-1),(1,0),(-1,0))
                     if 0 <= i+a < nav.shape[0] and 0 <= j+b < nav.shape[1]]
        diffs = [abs(raw_height[a,b] - raw_height[i,j]) for a,b in neighbors if np.isfinite(raw_height[a,b])]
        if len(diffs) == 4:
            step_proxy[i,j] = max(diffs)

    relative = z - floor[..., None]
    variation = np.abs(plane[:2]).sum() * resolution / 2
    top = relative + resolution / 2 + variation
    lower = relative - resolution / 2 - variation
    occupied = ((grid["state"] == OCCUPIED) & (lower > .05))
    max_obstacle = np.where(occupied, top, -np.inf).max(axis=-1)
    max_obstacle[~np.isfinite(max_obstacle)] = np.nan
    above_bottom = top > source["model"]["ground_clearance_m"]
    ceiling_candidates = np.where((grid["state"] != FREE) & above_bottom, lower, np.inf)
    first = np.argmin(ceiling_candidates, axis=-1)
    headroom = np.min(ceiling_candidates, axis=-1)
    limiter = np.take_along_axis(grid["state"], first[..., None], axis=-1)[..., 0].copy()
    limiter[(nav != FREE) | ~np.isfinite(headroom)] = UNKNOWN
    headroom[nav != FREE] = np.nan
    headroom[~np.isfinite(headroom)] = np.nan
    inflated_width = np.maximum(0, ndimage.distance_transform_edt(np.pad(nav == FREE, 1))[1:-1,1:-1]
                                * resolution - resolution / np.sqrt(2)) * 2
    inflated_width[nav != FREE] = np.nan
    return {
        "floor_height_repeat_supported_m": np.where(support, floor, np.nan),
        "floor_return_median_m": raw_height, "roughness_p90_p10_m": roughness,
        "local_slope_deg": local_slope, "adjacent_height_difference_proxy_m": step_proxy,
        "free_disk_diameter_lower_bound_m": inflated_width,
        "max_obstacle_return_voxel_top_m": max_obstacle,
        "surveyed_clear_height_lower_bound_m": headroom, "surveyed_clear_height_limiter": limiter,
    }


class Clearance:
    """Exact distance to the union of the blocked map cells in this projection."""
    def __init__(self, state, origin, res, radius, margin, sample):
        self.state, self.origin, self.res, self.radius, self.margin = state, origin, res, radius, margin
        self.sample = sample
        self.shape = state.shape
        pad = np.pad(state, 1, constant_values=UNKNOWN)
        self.blocked = self.xy(np.argwhere(pad != FREE) - 1)
        self.occupied = self.xy(np.argwhere(pad == OCCUPIED) - 1)
        self.tree = cKDTree(self.blocked)
        self.occupied_tree = cKDTree(self.occupied)
        center = ndimage.distance_transform_edt(pad == FREE)[1:-1,1:-1] * res - res / np.sqrt(2)
        self.pass_cells = (state == FREE) & (center >= radius + margin + self.sample / 2)

    def xy(self, ij):
        return self.origin + (np.asarray(ij) + .5) * self.res

    def distance(self, points, occupied_only=False):
        centers, tree = (self.occupied, self.occupied_tree) if occupied_only else (self.blocked, self.tree)
        p = np.atleast_2d(points)
        best_center, _ = tree.query(p)
        potential = tree.query_ball_point(p, best_center + self.res / np.sqrt(2) + 1e-9)
        return np.array([np.linalg.norm(np.maximum(0, np.abs(centers[v] - q) - self.res / 2), axis=1).min()
                         for q, v in zip(p, potential)])

    def safe_link(self, a, b):
        length = np.linalg.norm(np.asarray(a) - b)
        segs = max(1, math.ceil(length / self.sample))
        points = np.linspace(a, b, segs + 1)
        return self.distance(points).min() - length / (2 * segs) >= self.radius + self.margin - 1e-10

    def path(self, start, goal):
        import sys
        historical_code = CODE.parents[2] / "phase2/2026-12-01/M6_navigation"
        if str(historical_code) not in sys.path:
            sys.path.insert(0, str(historical_code))
        from plan_routes import astar
        return astar(self.pass_cells, tuple(start), tuple(goal))

    def smooth(self, path):
        dense = self.xy(path)
        coarse = [dense[0]]
        a = 0
        while a < len(dense) - 1:
            for b in range(len(dense) - 1, a, -1):
                if self.safe_link(dense[a], dense[b]):
                    coarse.append(dense[b])
                    a = b
                    break
            else:
                raise ValueError(f"Adjacent route edge lacks certified clearance at {path[a]}")
        return np.asarray(coarse)


def route(name, field, path, plane, **details):
    smooth = field.smooth(path)
    return {"id": name, "path_grid_ij": path, "reference_base_xyz_m": np.c_[smooth, level_at(smooth, plane)].tolist(),
            "length_m": float(np.linalg.norm(np.diff(smooth, axis=0), axis=1).sum()), **details}


def with_patch(base, low, high):
    modified = base.state.copy()
    i,j = low
    u,v = high
    modified[i:u+1,j:v+1] = OCCUPIED
    return Clearance(modified, base.origin, base.res, base.radius, base.margin, base.sample)


def case_plan(config, base, plane, historical):
    waypoints = config["waypoints_ij"]
    at = base.xy(waypoints)
    if np.linalg.matrix_rank(at[1:] - at[0]) != 2:
        raise ValueError("Patrol waypoints must span a loop in the map plane")
    main = []
    for i, (a, b) in enumerate(zip(waypoints, waypoints[1:] + waypoints[:1]), 1):
        path = base.path(a, b)
        if not path:
            raise ValueError(f"Missing patrol leg {i}")
        main.append(route(f"loop_leg_{i}", base, path, plane))
    loop = {"id": "closed_loop", "legs": main, "waypoint_ij": waypoints}
    tests = []
    for candidate in config["alt_candidates"]:
        old = historical[candidate["reference_id"]]
        a,b = old["start_ij"], old["goal_ij"]
        nominal_path = base.path(a,b)
        if not nominal_path:
            continue
        nominal = route("nominal", base, nominal_path, plane)
        for patch in candidate["patch_centers_ij"]:
            alternate = with_patch(base, patch, patch)
            # The candidate must block the original reference or its sweep.
            blocked_segments = [i for i,(p,q) in enumerate(zip(nominal["reference_base_xyz_m"][:-1],
                                                                nominal["reference_base_xyz_m"][1:]))
                                if not alternate.safe_link(p[:2], q[:2])]
            p = alternate.path(a,b)
            if p and blocked_segments:
                tests.append(route(f"alternative_{len(tests)+1}", alternate, p, plane,
                                   kind="local_replan", historical_id=old["route_id"],
                                   patch_ij_bounds_inclusive=[patch,patch], blocked_segments=blocked_segments,
                                   nominal=nominal))
                break
    if len(tests) < 3:
        raise ValueError(f"Expected three distinct local replans, found {len(tests)}")

    narrow_config = config["narrow"]
    a, b = narrow_config["start_ij"], narrow_config["goal_ij"]
    path = base.path(a,b)
    narrow = route("narrow_passage", base, path, plane, kind="narrow_passage")
    wider_radius = narrow_config["comparison_robot_disk_radius_m"]
    wide = Clearance(base.state, base.origin, base.res, wider_radius, base.margin, base.sample)
    if not (wide.pass_cells[tuple(a)] and wide.pass_cells[tuple(b)] and not wide.path(a,b)):
        raise ValueError("Narrow passage requires two independently feasible endpoints for the wider envelope")
    narrow["wide_probe"] = {
        "compared_robot_disk_radius_m": wider_radius, "start_ij": a, "goal_ij": b,
        "wide_endpoints_valid": True, "wide_plan_exists": False, "normal_plan_exists": True,
    }
    tests.append(narrow)

    old = historical[config["dead_end"]["reference_id"]]
    a,b = old["start_ij"], old["goal_ij"]
    low,high = config["dead_end"]["patch_ij_bounds_inclusive"]
    closed = with_patch(base, low, high)
    c_labels,_ = ndimage.label(closed.pass_cells)
    a_count = int((c_labels == c_labels[tuple(a)]).sum()) if c_labels[tuple(a)] else 0
    if not (closed.pass_cells[tuple(a)] and closed.pass_cells[tuple(b)] and base.path(a,b)
            and not closed.path(a,b) and a_count > 1):
        raise ValueError("Dead-end fixture must isolate a valid start from a valid, previously reachable goal")
    tests.append({"id":"dead_end","kind":"sealed_dead_end","start_ij":a,"goal_ij":b,
                  "patch_ij_bounds_inclusive":[low,high], "baseline_reachable": True,
                  "reachable_center_cells_after_seal":a_count,"planner_result":"REJECTED_DISCONNECTED"})
    for case in historical.values():
        if case["label"] not in ("unknown_goal_rejected","occupied_goal_rejected"):
            continue
        a,b = case["start_ij"], case["goal_ij"]
        g = int(base.state[tuple(b)])
        expected = UNKNOWN if case["label"].startswith("unknown") else OCCUPIED
        if g != expected or base.path(a,b):
            raise ValueError(f"Rejected target category drifted for {case['route_id']}")
        verb = "REJECTED_UNKNOWN" if g == UNKNOWN else "REJECTED_OCCUPIED"
        tests.append({"id":case["route_id"],"kind":"target_rejection","start_ij":a,"goal_ij":b,
                      "goal_cell_state":g,"planner_result":verb})
    return {"loop":loop, "tests":tests}


def run(source, out):
    config = json.loads((CODE / "navigation.json").read_text())
    historical = json.loads((source / "path_tests/routes.json").read_text())
    history = {r["route_id"]:r for r in historical["routes"]}
    occ = source / "occupancy_retry"
    grid = np.load(occ / "occupancy.npz")
    recording = np.load(source / "recording/rays.npz")
    rec = json.loads((source / "recording/recording.json").read_text())
    summary = json.loads((occ / "occupancy.json").read_text())
    dims = np.asarray(config["model"]["body_dimensions_m"])
    r = float(grid["resolution_m"])
    xyz = [lo + (np.arange(n)+.5)*r for lo,n in zip(grid["grid_origin_m"], grid["state"].shape)]
    xy = np.stack(np.meshgrid(*xyz[:2], indexing="ij"), axis=-1)
    model = config["model"]
    nav = project(grid["state"], xyz[2], grid["floor_model_z_m"], grid["floor_plane"][:2], r,
                  model["ground_clearance_m"], dims[2], grid["floor_evidence_frames"] >= 2)
    radius = float(np.linalg.norm(dims[:2]/2))
    field = Clearance(nav, grid["grid_origin_m"][:2], r, radius, model["safety_margin_m"],
                      config["segment_sample_spacing_m"])
    plan = case_plan(config, field, grid["floor_plane"], history)
    terrain_maps = terrain(config, recording, grid, nav, xy, xyz[2], r)
    gravity = recording["gravity_lio"][-200:]
    med = np.median(gravity, axis=0)
    transform = grid["T_world_from_lio"]
    world_g = transform[:3,:3] @ med
    angles = np.degrees(np.arccos(np.clip(gravity @ med /
                       (np.linalg.norm(gravity,axis=1) * np.linalg.norm(med)), -1,1)))
    if not (np.allclose(transform[:3,:3].T @ transform[:3,:3], np.eye(3), atol=1e-12)
            and np.linalg.det(transform[:3,:3]) > 0 and np.linalg.norm(world_g[:2]) < 1e-9 and world_g[2] < 0):
        raise ValueError("Map transform does not map measured FAST-LIO IMU gravity to -Z")
    write_json(out / "coordinates.json", {
        "convention": "T_destination_from_source, column vectors, right-handed, meters; quaternion xyzw",
        "T_world_from_map": np.eye(4).tolist(), "T_map_from_level": grid["T_world_from_level"].tolist(),
        "T_level_from_fastlio_camera_init": grid["T_level_from_lio"].tolist(),
        "T_map_from_fastlio_camera_init": transform.tolist(), "T_imu_from_lidar": rec["T_imu_from_lidar"],
        "T_fastlio_camera_init_from_imu": "time-indexed survey pose from survey_poses.csv, LiDAR point time",
        "T_map_from_base_link": "translation [x,y,floor(x,y)], Rz(yaw), virtual proxy, time-indexed patrol traces",
        "T_base_link_from_body_box_center": [[1,0,0,0],[0,1,0,0],[0,0,1, model["ground_clearance_m"]+dims[2]/2],[0,0,0,1]],
        "T_base_link_from_survey_sensor": None, "T_map_from_RGB_Gaussian": None,
        "survey_pose_n": rec["pose_samples"], "posed_LiDAR_rays_n": rec["posed_rays"],
        "gravity_lio_m_s2": med.tolist(), "gravity_map_m_s2": world_g.tolist(),
        "gravity_samples_n": len(gravity), "gravity_angle_scatter_p50_p95_max_deg": np.percentile(angles,[50,95,100]).tolist(),
        "stage_gravity_m_s2": summary["world_gravity"],
        "gravity_source": rec["gravity_source"], "scale_source":"Livox MID-360 meters and same-segment metric FAST-LIO odometry",
        "map_grid_origin_xyz_m":grid["grid_origin_m"].tolist(), "resolution_m":r,
        "ground_plane": summary["floor"],
    })
    with (out / "survey_poses.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["lidar_clock_ns","x_m","y_m","z_m","qx","qy","qz","qw"])
        writer.writerows(zip(recording["pose_stamp_ns"], *recording["lio_xyz"].T, *recording["lio_xyzw"].T))
    with (out / "gravity_source_last200.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["gx_m_s2","gy_m_s2","gz_m_s2"])
        writer.writerows(gravity)
    with (out / "waypoints.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["waypoint","grid_i","grid_j","x_m","y_m","z_m"])
        for i, (ij, xy_i) in enumerate(zip(config["waypoints_ij"], field.xy(config["waypoints_ij"]))):
            writer.writerow([f"W{i}", *ij, *xy_i, level_at(xy_i, grid["floor_plane"])])
    sources = {"occupancy.npz": occ / "occupancy.npz", "collision.npz":occ / "collision.npz",
               "floor_collision.ply":occ / "floor_collision.ply", "obstacle_collision.ply":occ / "obstacle_collision.ply",
               "original_scene.usda":source / "isaac_05/floor9_metric_navigation.usda"}
    for dest, file in sources.items():
        shutil.copyfile(file, out / dest)
    receipt = {name: {"path":str(path),"sha256":sha(path)} for name,path in sources.items()}
    for name in ["recording/rays.npz","recording/recording.json","path_tests/routes.json","inputs.sha256","source_commit.txt"]:
        receipt[name] = {"path":str(source/name),"sha256":sha(source/name)}
    rgb = out / "rgb_independent"
    rgb.mkdir(exist_ok=True)
    frame_csv = source / "visual/frames.csv"
    rgb_rows = []
    with frame_csv.open() as stream:
        for row in csv.DictReader(stream):
            filename = row["image"]
            if filename not in {"000120.jpg","000300.jpg","000480.jpg"}:
                continue
            path = source / "visual/images" / filename
            shutil.copyfile(path, rgb / filename)
            rgb_rows.append({"filename":filename, "sha256":sha(path), "header_ns":int(row["header_ns"]),
                             "sequence":int(row["sequence"]), "raw_rgb_index":int(row["raw_rgb_index"])})
    write_json(rgb / "manifest.json", {
        "role":"Camera-only historical visual reference; open distinctly from the navigation scene.",
        "phase3_rgb_binding":"failed", "T_map_from_camera":None,
        "usable_floor9_rgb_gaussian_found":False, "frames":rgb_rows,
        "source_frames_csv":{"path":str(frame_csv),"sha256":sha(frame_csv)},
    })
    write_json(out / "sources.json", receipt)
    shutil.copyfile(CODE / "navigation.json", out / "navigation.json")
    np.savez_compressed(out / "traversability.npz", state_2d=nav, footprint_pass=field.pass_cells,
                        grid_origin_m=grid["grid_origin_m"], resolution_m=r, floor_plane=grid["floor_plane"],
                        **terrain_maps)
    write_json(out / "map_summary.json", {
        "2d_cells": nav.size, "2d_counts": {str(i):int(np.sum(nav == i)) for i in [-1,0,1]},
        "3d_voxels": int(np.prod(grid["state"].shape)), "3d_counts": summary["state_3d_counts"],
        "3d_count_order": ["unknown","free","occupied"], "footprint_pass_n":int(field.pass_cells.sum()),
        "phase2_body_state_cells_changed": int(np.sum(nav != grid["state_2d"])),
        "body_radius_m": radius, "safety_margin_m": field.margin,
        "terrain_valid_cells": {k: int(np.isfinite(v).sum()) for k,v in terrain_maps.items() if v.dtype.kind == "f"},
        "physical_step_height": None, "unknown_encoding": "NaN in terrain maps; -1 in occupancy",
    })
    write_json(out / "routes.json", plan)
    print("Prepared", out, "loop leg lengths", [round(l["length_m"], 2) for l in plan["loop"]["legs"]])
    print("Tests", [(t["id"],t.get("historical_id"),t.get("patch_ij_bounds_inclusive")) for t in plan["tests"]])
    print("Narrow wider envelope control", next(t["wide_probe"] for t in plan["tests"] if t["kind"] == "narrow_passage"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args=p.parse_args()
    run(args.source, args.out)
