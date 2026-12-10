"""Recompute route clearance, contact evidence, and rendered floor alignment from raw telemetry."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from source import open_ply, require, sha


LINKS = ("LeftWheel", "RightWheel", "Support0")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def columns(rows, names):
    return np.array([[float(row[name]) for name in names] for row in rows])


def clearance(xy, map_file):
    """Bound the swept distance using endpoints/midpoints and the distance Lipschitz bound."""
    with np.load(map_file) as data:
        state = data["state_2d"]
        origin = data["grid_origin_m"][:2]
        h = float(data["resolution_m"])
        radius = float(data["envelope_radius_m"])
        required = float(data["min_margin_m"])
    forbidden = origin + h * (np.argwhere(state != 0) + .5)
    starts = np.vstack((xy[:1], xy[:-1]))
    mids = (starts + xy) / 2
    intervals = np.linalg.norm(xy - starts, axis=1)
    query_points = np.column_stack((starts, mids, xy)).reshape(-1, 2)
    bound = origin + h * np.asarray(state.shape)
    distances = []
    for batch in np.array_split(query_points, max(1, len(query_points) // 256)):
        delta = np.maximum(abs(forbidden[None, :, :] - batch[:, None, :]) - h / 2, 0.)
        exterior = np.min(np.column_stack((batch - origin, bound - batch)), axis=1)
        distances.extend(np.minimum(exterior, np.sqrt(np.square(delta).sum(axis=2).min(axis=1))))
    swept = np.asarray(distances).reshape(-1, 3).min(axis=1) - intervals / 4 - radius
    return swept, required


class ObservedFloor:
    """Cast vertical rays through visual geometry at actual support contact locations."""

    def __init__(self, points, triangles, contacts):
        xyz = points[triangles]
        low, high = xyz.min(axis=1), xyz.max(axis=1)
        mask = ((high >= contacts.min(axis=0) - [.001, .001, .08]).all(axis=1)
                & (low <= contacts.max(axis=0) + [.001, .001, .08]).all(axis=1))
        xyz, low, high = xyz[mask], low[mask], high[mask]
        dx = xyz[:, 1, :] - xyz[:, 0, :]
        dy = xyz[:, 2, :] - xyz[:, 0, :]
        determinant = dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0]
        mask = abs(determinant) > 1e-12
        self.origin, self.dx, self.dy = xyz[mask, 0, :], dx[mask], dy[mask]
        self.det = determinant[mask]
        self.low, self.high = low[mask], high[mask]

    def delta_at(self, contacts_xyz):
        differences = []
        for query in contacts_xyz:
            xy = query[:2]
            candidate = ((self.low[:, :2] <= xy + 1e-10) & (self.high[:, :2] >= xy - 1e-10)).all(axis=1)
            p = self.origin[candidate]
            u, v = self.dx[candidate], self.dy[candidate]
            off = xy - p[:, :2]
            s = (off[:, 0] * v[:, 1] - off[:, 1] * v[:, 0]) / self.det[candidate]
            t = (u[:, 0] * off[:, 1] - u[:, 1] * off[:, 0]) / self.det[candidate]
            inside = (s >= -1e-8) & (t >= -1e-8) & (s + t <= 1 + 1e-8)
            dz = (p[:, 2] + s * u[:, 2] + t * v[:, 2] - query[2])[inside]
            valid = dz[abs(dz) <= .08]
            differences.append(valid[np.argmin(abs(valid))] if len(valid) else np.nan)
        return np.array(differences)


def inspect_contacts(rows, contacts, dt, ply):
    support = np.zeros(len(rows))
    active = defaultdict(list)
    stray = []
    for entry in contacts:
        tick = int(entry["tick"])
        impulse = float(entry["normal_impulse_N_s"])
        require(0 <= tick < len(rows) and abs(float(entry["t_s"]) - tick * dt) < 1e-12 and impulse >= 0,
                "Contact step or impulse invalid")
        if entry["kind"] != "ground":
            if impulse > 0:
                stray.append(entry)
            continue
        body = entry["link"].rsplit("/", 1)[-1]
        require(entry["collider"] == "/World/Collision/Floor" and body in LINKS, "Unexpected floor contact")
        support[tick] += impulse / dt
        if rows[tick]["phase"] != "settle" and impulse > 0:
            active[body].append([float(entry[name]) for name in ("point_x_m", "point_y_m", "point_z_m")])
    force_error = float(abs(support - columns(rows, ("floor_force_N",)).ravel()).max())
    require(force_error < 1e-9, f"Cannot reconstruct logged support forces: {force_error}")
    require(all(active.get(link) for link in LINKS), "No positive load at a drive wheel or rear support")
    points, _, _, triangles = open_ply(ply)
    floor = ObservedFloor(points, triangles, np.concatenate([active[link] for link in LINKS]))
    fit = {}
    for name in LINKS:
        locations = np.asarray(active[name])
        # Work on contact points rounded to 0.1 mm. Retain frequency when aggregating.
        unique, inv = np.unique(locations.round(4), axis=0, return_inverse=True)
        delta = floor.delta_at(unique)[inv]
        hits = np.isfinite(delta)
        finite = delta[hits]
        require(len(finite), f"Visual floor missing at all measured {name} contact points")
        fit[name] = {"positive_normal_impulse_contacts": len(locations), "visual_surface_hits": int(hits.sum()),
                     "visual_z_minus_contact_z_m_min_median_p95_max": np.percentile(finite, [0, 50, 95, 100]).tolist(),
                     "absolute_z_error_p95_m": float(np.percentile(abs(finite), 95))}
    post = np.array([row["phase"] != "settle" for row in rows])
    return {"raw_rows": len(contacts), "positive_nonground_impulses": len(stray), "force_readback_max_error_N": force_error,
            "after_settling_ticks": int(post.sum()), "ground_supported_after_settling_ticks": int((post & (support > .01)).sum()),
            "mean_ground_force_after_settling_N": float(support[post].mean()), "contact_to_visual_floor": fit}


def review(trajectory, contact_log, model, occupancy, ply, goal):
    rows = read_csv(trajectory)
    config = json.loads(model.read_text())
    dt = config["physics"]["dt_s"]
    require(len(rows) > round(2 / dt), "Motion run is incomplete")
    time = columns(rows, ("tick", "t_s"))
    require(np.array_equal(time[:, 0], np.arange(len(rows))) and np.allclose(time[:, 1], time[:, 0] * dt, rtol=0., atol=1e-12),
            "Solver ticks are discontinuous")
    poses = columns(rows, ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"))
    require(np.isfinite(poses).all() and np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1., atol=1e-6, rtol=0.),
            "Non-finite solve or invalid attitude")
    solved = columns(rows, ("speed_m_s", "forward_m_s", "yaw_rad", "wz_rad_s", "left_wheel_position_rad",
                            "right_wheel_position_rad", "left_projected_joint_Nm", "right_projected_joint_Nm",
                            "left_target_rad_s", "right_target_rad_s", "map_swept_clearance_m"))
    phases = np.array([row["phase"] for row in rows])
    settle, drive, turn, parked = (phases == name for name in ("settle", "drive", "turn", "brake"))
    require(all(mask.any() for mask in (settle, drive, turn, parked)), "Missing required motion phase")
    stopped = config["controller"]["stopped_speed_m_s"]
    stopped_yaw = config["controller"]["stopped_yaw_rate_rad_s"]
    motion = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1)
    turn_yaw = np.diff(np.unwrap(solved[:, 2]))[turn[1:]]
    reconstructed, minimum = clearance(poses[:, :2], occupancy)
    contacts = inspect_contacts(rows, read_csv(contact_log), dt, ply)
    end = slice(-round(.5 / dt), None)
    results = {"samples": len(rows), "solver_hz": 1 / dt, "duration_s": float(time[-1, 1]),
               "path_length_m": float(motion.sum()), "max_tick_displacement_m": float(motion.max()),
               "peak_forward_m_s": float(solved[drive, 1].max()), "absolute_turn_yaw_rad": float(abs(turn_yaw).sum()),
               "initial_settle_speed_m_s": float(solved[settle, 0].max()),
               "initial_gravity_drop_m": float(poses[0, 2] - np.median(poses[settle, 2])),
               "terminal_half_second_max_yaw_rad_s": float(abs(solved[end, 3]).max()),
               "terminal_half_second_max_speed_m_s": float(solved[end, 0].max()),
               "end_error_m": float(np.linalg.norm(poses[-1, :2] - goal)),
               "maximum_joint_torque_Nm": abs(solved[:, 6:8]).max(axis=0).tolist(),
               "dof_span_rad": np.ptp(solved[:, 4:6], axis=0).tolist(),
               "recorded_min_map_clearance_m": float(solved[:, -1].min()),
               "independent_min_map_clearance_lower_m": float(reconstructed.min()), "required_map_clearance_m": minimum,
               "path_by_solver_phase": {str(phase): int((phases == phase).sum()) for phase in np.unique(phases)},
               "contacts": contacts}
    checks = {"moves_forward_and_turns": results["peak_forward_m_s"] >= .04 and results["absolute_turn_yaw_rad"] >= np.pi,
              "gravity_and_initial_rest": results["initial_gravity_drop_m"] >= .001
              and results["initial_settle_speed_m_s"] < stopped and not solved[settle, 8:10].any(),
              "ends_at_rest_and_at_goal": results["end_error_m"] <= config["controller"]["position_tolerance_m"]
              and results["terminal_half_second_max_speed_m_s"] < stopped
              and results["terminal_half_second_max_yaw_rad_s"] < stopped_yaw and not solved[end, 8:10].any(),
              "normal_ground_support_without_obstacle_contact": contacts["positive_nonground_impulses"] == 0
              and contacts["ground_supported_after_settling_ticks"] >= .975 * contacts["after_settling_ticks"],
              "solved_joint_motion_and_effort": min(results["maximum_joint_torque_Nm"]) > 0
              and min(results["dof_span_rad"]) > 1.,
              "swept_route_respects_known_space": reconstructed.min() >= minimum,
              "observed_floor_under_loaded_support": all(item["visual_surface_hits"] >= .975 * item["positive_normal_impulse_contacts"]
                           and item["absolute_z_error_p95_m"] < .025 for item in contacts["contact_to_visual_floor"].values())}
    return {"passed": all(checks.values()), "checks": {key: bool(value) for key, value in checks.items()}, "metrics": results,
            "inputs_sha256": {path.name: sha(path) for path in (trajectory, contact_log, model, occupancy, ply)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trajectory", "contacts", "model", "occupancy", "ply", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--goal", type=float, nargs=2, required=True)
    args = parser.parse_args()
    result = review(args.trajectory, args.contacts, args.model, args.occupancy, args.ply, args.goal)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if not result["passed"]:
        raise SystemExit(f"Physics audit failed: {result['checks']}")


if __name__ == "__main__":
    main()
