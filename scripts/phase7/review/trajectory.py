"""Read raw S20 patrol telemetry and bound whole-body clearance along each segment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def read_json(path):
    return json.loads(path.read_text())


def clearance(xy, state, origin, cell):
    """Point-to-closed-square distance, including Unknown and the finite survey border."""
    centers = origin + (np.argwhere(state != 0) + 0.5) * cell
    tree = cKDTree(centers)
    upper = tree.query(xy)[0]
    near = tree.query_ball_point(xy, upper + cell / np.sqrt(2) + 1e-9)
    distance = np.minimum((xy - origin).min(axis=1), (origin + np.array(state.shape)*cell - xy).min(axis=1))
    for i, indices in enumerate(near):
        delta = np.maximum(abs(centers[indices] - xy[i]) - cell / 2, 0.)
        distance[i] = min(distance[i], np.linalg.norm(delta, axis=1).min())
    return distance


def segment_bound(start_gap, end_gap, displacements):
    # Distance to a closed set is 1-Lipschitz along the linear interpolant.
    return np.minimum(start_gap, end_gap) - displacements / 2


def review(folder, package):
    case = read_json(folder / "case_spec.json")["case"]
    name = case["id"]
    with (folder / f"trajectory_{name}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with (folder / f"contacts_{name}.csv").open() as stream:
        contacts = list(csv.DictReader(stream))
    def col(key):
        return np.asarray([float(r[key]) for r in rows])
    tick = col("tick")
    dt = read_json(package / "model.json")["physics"]["dt_s"]
    if not (np.array_equal(tick, np.arange(len(rows))) and np.allclose(col("t_s"), tick * dt)):
        raise ValueError(f"Invalid tick sequence in {name}")
    xy = np.stack((col("x_m"), col("y_m")), axis=1)
    dx = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    events = read_json(folder / "events.json")["events"]
    by_name = {e["event"]: e for e in events}
    with np.load(package / "costmap.npz") as grid:
        initial = grid["state_2d"]
        origin = grid["grid_origin_m"][:2]
        cell = float(grid["resolution_m"])
        radius = float(grid["envelope_radius_m"])
        margin = float(grid["min_margin_m"])
    with np.load(folder / "costmaps_before_after.npz") as recorded:
        if not np.array_equal(initial, recorded["state_before"]):
            raise ValueError(f"Bad initial map for {name}")
        updated = recorded["state_after"]
    gaps = clearance(xy, initial, origin, cell) - radius
    bounds = segment_bound(gaps[:-1], gaps[1:], dx)
    changed = np.argwhere(initial != updated)
    if np.any(initial[tuple(changed.T)] != 0) or np.any(updated[tuple(changed.T)] != 1):
        raise ValueError(f"Invalid map change in {name}")
    if len(changed):
        cut = by_name["stopped_replan"]["tick"]
        gaps = clearance(xy[cut:], updated, origin, cell) - radius
        bounds[cut:] = np.minimum(bounds[cut:], segment_bound(gaps[:-1], gaps[1:], dx[cut:]))
    if case.get("during_motion_obstacle"):
        start = by_name["obstacle_activated"]["tick"]
        box = case["during_motion_obstacle"]
        distances = np.linalg.norm(np.maximum(abs(xy[start:] - box["center_xyz_m"][:2])
                                              - np.asarray(box["size_xyz_m"][:2]) / 2, 0), axis=1) - radius
        bounds[start:] = np.minimum(bounds[start:], segment_bound(distances[:-1], distances[1:], dx[start:]))
    model = read_json(package / "model.json")
    tilt = np.arccos(np.clip(np.cos(col("roll_rad"))*np.cos(col("pitch_rad")), -1., 1.))
    # Bound each collider separately. Tilting cannot enlarge the projection of
    # a horizontal disk; the additional XY extent of height z is |z| sin(tilt).
    chassis = model["chassis"]
    edges = np.abs(chassis["center_m"]) + np.array(chassis["size_m"]) / 2
    sensor = chassis["sensor_collision"]
    wheel = model["wheel"]
    radii_heights = [
        (np.hypot(*edges[:2]), edges[2]),
        (np.linalg.norm(sensor["center_m"][:2]) + sensor["radius_m"],
         abs(sensor["center_m"][2]) + sensor["length_m"] / 2),
        (np.hypot(abs(wheel["x_m"]) + wheel["radius_m"],
                  (wheel["track_m"] + wheel["width_m"]) / 2),
         abs(wheel["z_m"]) + wheel["radius_m"]),
    ]
    for part in model["supports"]:
        radii_heights.append((np.linalg.norm(part["position_m"][:2]) + part["radius_m"],
                              abs(part["position_m"][2]) + part["radius_m"]))
    max_tilted = max(r + h*np.sin(tilt.max()) for r, h in radii_heights)
    if max_tilted > radius:
        raise ValueError(f"Tilted footprint exceeds planning disk in {name}: {max_tilted}")
    non_floor = [r for r in contacts if r["kind"] != "ground" or r["collider"] != "/World/Collision/Floor"]
    errors = []
    waypoints = np.asarray(case["waypoints_xy_m"])
    replan = by_name.get("stopped_replan")
    for i, r in enumerate(rows):
        leg = int(r["segment"])
        if leg < 0:
            continue
        active = np.asarray(replan["waypoints_xy_m"]) if replan and i > replan["tick"] else waypoints
        a, b = active[leg:leg+2]
        vector = b-a
        along = np.clip((xy[i]-a) @ vector / (vector @ vector), 0., 1.)
        errors.append(np.linalg.norm(xy[i] - (a + along*vector)))
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    native = read_json(folder / "metrics.json")["native_metrics"]
    if not np.isclose(rmse, native["tracking_rmse_m"], rtol=1e-6, atol=1e-8):
        raise ValueError(f"Tracking readback mismatch for {name}: {rmse} vs {native['tracking_rmse_m']}")
    for key in ("trajectory", "contact"):
        path = folder / native[key+"_file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != native[key+"_sha256"]:
            raise ValueError(f"Telemetry changed: {path}")
    index = int(bounds.argmin())
    return {
        "case": name, "raw_run": str(folder.resolve()), "ticks": len(rows), "duration_s": float(tick[-1]*dt),
        "actual_length_m": float(dx.sum()), "goal_error_m": float(np.linalg.norm(xy[-1]-waypoints[-1])),
        "tracking_samples": len(errors), "tracking_rmse_m": rmse, "all_contact_rows": len(contacts),
        "non_floor_contact_rows": len(non_floor), "positive_non_floor_impulses": sum(float(r["normal_impulse_N_s"]) > 0 for r in non_floor),
        "worst_floor_contact_separation_m": min(float(r["separation_m"]) for r in contacts if r["kind"] == "ground"),
        "tilted_model_radius_upper_bound_m": float(max_tilted),
        "all_heading_envelope_m": radius, "max_interstep_displacement_m": float(dx.max()),
        "swept_intervals": len(bounds), "tightest_interval_start_tick": index, "swept_clearance_lower_m": float(bounds[index]),
        "required_clearance_m": margin, "xy_cells_changed": len(changed),
        "geometric_pass": bool(bounds[index] >= margin and not non_floor),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("cases", type=Path, nargs="+")
    args = parser.parse_args()
    data = [review(case, args.package) for case in args.cases]
    with args.out.open("x") as stream:
        stream.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if not all(row["geometric_pass"] for row in data):
        raise SystemExit("Geometric audit failed")
