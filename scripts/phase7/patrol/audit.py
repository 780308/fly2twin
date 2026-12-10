"""Independently audit S20 run evidence from raw telemetry and the packaged maps."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_s20 import Field, FloorSurface, check, write_json

WALK_M = .01
RAY_M = 4.
HEIGHTS_M = (.16, .35, .75, 1.05)
FACE_GRID_ALIGNMENT_M = .001


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def xy_track(rows):
    return np.array([[float(row["x_m"]), float(row["y_m"])] for row in rows])


def first_non_free(state, origin, cell, xy, direction):
    """Visit exact next grid boundaries in ray order, with the exterior Unknown."""
    ij = np.floor((xy-origin)/cell).astype(int)
    sign = np.sign(direction).astype(int)
    edge = origin + (ij+(sign > 0))*cell
    distance = np.full(2, np.inf)
    interval = np.full(2, np.inf)
    np.divide(edge-xy, direction, out=distance, where=sign != 0)
    np.divide(cell, abs(direction), out=interval, where=sign != 0)
    traveled = 0.
    while traveled <= RAY_M:
        inside = np.all((ij >= 0) & (ij < state.shape))
        code = int(state[tuple(ij)]) if inside else -1
        if code:
            return {"ij": ij.tolist(), "state": code, "entry_m": traveled, "inside_map": bool(inside)}
        traveled = float(distance.min())
        axes = distance <= traveled + 1e-12
        ij[axes] += sign[axes]
        distance[axes] += interval[axes]
    return None


class MeasuredMesh:
    """Intersect the existing collision triangles and retain original face indices."""

    def __init__(self, vertices, faces):
        self.triangles = vertices[faces].astype(float)
        self.low = self.triangles.min(axis=1)
        self.high = self.triangles.max(axis=1)

    def first_hit(self, origin, vector):
        endpoint = origin + RAY_M*vector
        bounds_min = np.minimum(origin, endpoint) - 2e-7
        bounds_max = np.maximum(origin, endpoint) + 2e-7
        ids = np.flatnonzero(np.all((self.high >= bounds_min) & (self.low <= bounds_max), axis=1))
        a, b, c = self.triangles[ids].transpose(1, 0, 2)
        u, v = b-a, c-a
        direction = np.broadcast_to(vector, v.shape)
        cross = np.cross(direction, v)
        determinant = np.einsum("ij,ij->i", u, cross)
        hitplane = abs(determinant) > 1e-11
        ids = ids[hitplane]
        det = determinant[hitplane]
        d = origin - a[hitplane]
        s = np.einsum("ij,ij->i", d, cross[hitplane])/det
        q = np.cross(d, u[hitplane])
        t = (q @ vector)/det
        distance = np.einsum("ij,ij->i", v[hitplane], q)/det
        hit = (s >= -1e-7) & (t >= -1e-7) & (s+t <= 1.+1e-7) & (distance > 1e-7) & (distance <= RAY_M)
        if not np.any(hit):
            return None
        distances = distance[hit]
        k = int(np.argmin(distances))
        length = float(distances[k])
        return {"face_id": int(ids[hit][k]), "distance_m": length, "xyz_m": (origin+length*vector).tolist()}


def section(state, origin, cell, mesh, xy, floor_z, normal, leg, along):
    sides = []
    for sign in (-1., 1.):
        direction = normal*sign
        boundary = first_non_free(state, origin, cell, xy, direction)
        rays = []
        for height in HEIGHTS_M:
            hit = mesh.first_hit(np.r_[xy, floor_z+height], np.r_[direction, 0.])
            if hit and boundary:
                hit["difference_from_costmap_entry_m"] = abs(hit["distance_m"]-boundary["entry_m"])
            rays.append({"above_floor_m": height, "hit": hit})
        sides.append({"sign": int(sign), "first_nonfree": boundary, "measured_faces": rays})
    aligned = all(side["first_nonfree"] and side["first_nonfree"]["state"] == 1 and
                  all(ray["hit"] and ray["hit"]["difference_from_costmap_entry_m"] <= FACE_GRID_ALIGNMENT_M
                      for ray in side["measured_faces"]) for side in sides)
    return {"leg": leg+1, "distance_along_leg_m": float(along), "xy_m": xy.tolist(), "floor_z_m": float(floor_z),
            "cross_section_normal_xy": normal.tolist(), "sides": sides, "all_heights_measured_on_both_sides": aligned,
            "costmap_width_m": sum(side["first_nonfree"]["entry_m"] for side in sides) if all(
                side["first_nonfree"] for side in sides) else None}


def narrow_profiles(case, rows, state, origin, cell, floor, mesh):
    points = np.array(case["waypoints_xy_m"])
    nominal, observed = [], []
    xy = xy_track(rows)
    ticks = np.array([int(row["tick"]) for row in rows])
    for leg, (a, b) in enumerate(zip(points[:-1], points[1:])):
        length = float(np.linalg.norm(b-a))
        along_grid = np.r_[np.arange(0, length-1e-10, WALK_M), length]
        unit = (b-a)/length
        normal = np.array([-unit[1], unit[0]])
        nominal_xy = a + along_grid[:, None]*unit
        for along, p in zip(along_grid, nominal_xy):
            floor_z = floor.xyz(p[None, :])[0, 2]
            nominal.append(section(state, origin, cell, mesh, p, floor_z, normal, leg, along))
        # One actual pose nearest each centimetre crossed in the matching drive leg.
        is_drive = np.array([row["phase"] == "drive" and int(row["segment"]) == leg for row in rows])
        actual_pos = xy[is_drive]
        projections = (actual_pos-a) @ unit
        step = along_grid[(along_grid >= projections.min()) & (along_grid <= projections.max())]
        picked = np.unique([np.argmin(abs(projections-s)) for s in step])
        for idx in picked:
            p = actual_pos[idx]
            floor_z = floor.xyz(p[None, :])[0, 2]
            item = section(state, origin, cell, mesh, p, floor_z, normal, leg, projections[idx])
            item["physx_tick"] = int(ticks[is_drive][idx])
            observed.append(item)
    return nominal, observed


def profile_summary(profiles):
    by_leg = {}
    for leg in sorted({row["leg"] for row in profiles}):
        rows = [row for row in profiles if row["leg"] == leg]
        accepted = np.array([row["all_heights_measured_on_both_sides"] for row in rows])
        chunks = np.split(np.flatnonzero(accepted), np.flatnonzero(np.diff(np.flatnonzero(accepted)) > 1)+1)
        by_leg[leg] = {"sections_n": len(rows), "matched_measured_both_sides_n": int(accepted.sum()),
                       "matched_contiguous_groups": [summarize_group([rows[i] for i in group])
                                                    for group in chunks if len(group)]}
    return by_leg


def summarize_group(rows):
    return {
        "sections_n": len(rows),
        "distance_along_leg_min_max_m": [rows[0]["distance_along_leg_m"], rows[-1]["distance_along_leg_m"]],
        "costmap_width_min_max_m": [min(row["costmap_width_m"] for row in rows), max(row["costmap_width_m"] for row in rows)],
        "max_grid_vs_triangle_entry_delta_m": max(
            ray["hit"]["difference_from_costmap_entry_m"] for row in rows
            for side in row["sides"] for ray in side["measured_faces"]),
    }


def cylinder_bound_local(center, axis, radius, length):
    # Circumscribe each flat cap so the polygon bounds the whole cylinder.
    angles = np.arange(64)*2*np.pi/64
    scale = radius/np.cos(np.pi/64)
    wrap = np.array([np.cos(angles), np.sin(angles)]).T*scale
    caps = np.empty((2, len(angles), 3))
    dims = [k for k in range(3) if k != axis]
    caps[:, :, dims] = wrap
    caps[0, :, axis] = -length/2
    caps[1, :, axis] = length/2
    return caps.reshape((-1, 3)) + center


def robot_projection_bounds(model, rows):
    ch = model["chassis"]
    box = (np.indices((2, 2, 2)).reshape(3, -1).T-.5)*ch["size_m"]+ch["center_m"]
    housing = ch["sensor_collision"]
    sensor = cylinder_bound_local(housing["center_m"], 2, housing["radius_m"], housing["length_m"])
    wheels = model["wheel"]
    representations = [box, sensor]
    for sign in (-1, 1):
        center = [wheels["x_m"], sign*wheels["track_m"]/2, wheels["z_m"]]
        representations.append(cylinder_bound_local(center, 1, wheels["radius_m"], wheels["width_m"]))
    vertices = np.vstack(representations)
    quats = np.array([[float(row[k]) for k in ("qx", "qy", "qz", "qw")] for row in rows])
    quaternion_length = np.linalg.norm(quats, axis=1)
    check(np.allclose(quaternion_length, 1., atol=1e-5), "A PhysX rotation quaternion is invalid")
    quats /= quaternion_length[:, None]

    def transform(local):
        vector = quats[:, None, :3]
        return local + 2*np.cross(vector, np.cross(vector, local)+quats[:, None, 3:]*local)

    polar = np.linalg.norm(transform(vertices)[:, :, :2], axis=2).max(axis=1)
    spatial_bound = float(np.linalg.norm(vertices, axis=1).max())
    for support in model["supports"]:
        anchor = np.array(support["position_m"])
        radius = support["radius_m"]
        polar = np.maximum(polar, np.linalg.norm(transform(anchor[None])[:, 0, :2], axis=1)+radius)
        spatial_bound = max(spatial_bound, np.linalg.norm(anchor)+radius)
    # Cover the interpolation between sampled quaternions with a bound on
    # the movement of every primitive under the largest intermediate rotation.
    chord = np.minimum(np.linalg.norm(np.diff(quats, axis=0), axis=1), np.linalg.norm(
        quats[:-1]+quats[1:], axis=1))
    separation_angle = 4*np.arcsin(np.clip(chord*.5, 0., 1.))
    interval_polar = np.maximum(polar[:-1], polar[1:]) + .5*spatial_bound*separation_angle
    return polar, interval_polar


def actual_sweep(rows, receipt, pack, floor, model, events):
    xy = xy_track(rows)
    ticks = np.array([int(row["tick"]) for row in rows])
    time_subdivision = np.linalg.norm(np.diff(xy, axis=0), axis=1)*.5
    radius = receipt["full_robot_circle_radius_m"]
    sampled_radius, interval_radius = robot_projection_bounds(model, rows)
    radius_for_sweep = np.maximum(radius, interval_radius)
    cutoff = next((event["tick"] for event in events if event["event"] == "map_updated"), None)
    second = np.zeros(len(xy)-1, dtype=bool) if cutoff is None else ticks[:-1] >= cutoff
    clearance = np.empty(len(xy)-1, dtype=float)
    fields = [Field(pack["state_before"], pack["grid_origin_xy_m"]),
              Field(pack["state_after"], pack["grid_origin_xy_m"])]
    for mask, field in zip((~second, second), fields):
        if np.any(mask):
            endpoints = np.unique(np.r_[np.flatnonzero(mask), np.flatnonzero(mask)+1])
            distance = np.zeros(len(xy))
            distance[endpoints] = field.distances(xy[endpoints])
            clearance[mask] = (np.minimum(distance[:-1], distance[1:])-radius_for_sweep-time_subdivision)[mask]
    minimum = float(clearance.min())
    check(minimum >= receipt["guard_margin_m"], "Independent continuous sweep fell below known-space margin")
    z = np.array([float(row["z_m"]) for row in rows])
    floor_z = floor.xyz(xy)[:, 2]
    by_stage = {
        "before_runtime_map_update": float(clearance[~second].min()) if np.any(~second) else None,
        "after_runtime_map_update": float(clearance[second].min()) if np.any(second) else None,
    }
    fixture = next((event for event in events if event["event"] == "obstacle_activated"), None)
    fixture_min = None
    if fixture:
        from_injection = ticks[:-1] >= fixture["tick"]
        center = np.array(fixture["center_xyz_m"][:2])
        half = np.array(fixture["size_xyz_m"][:2])*.5
        dist = np.linalg.norm(np.maximum(abs(xy-center)-half, 0.), axis=1)
        fixture_min = float((np.minimum(dist[:-1], dist[1:])-radius_for_sweep-time_subdivision)[from_injection].min())
        check(fixture_min > 0., "Recorded sweep intersects the injected object's horizontal envelope")
    return {
        "source_pose_rows_n": len(rows), "actual_swept_intervals_n": len(clearance),
        "reference": "Exact cell-square distance less the larger of the planner envelope and the interval bound on actual full-robot projection, and half the interval XY length",
        "planner_all_heading_circle_radius_m": radius,
        "maximum_sampled_full_robot_projected_radius_m": float(sampled_radius.max()),
        "maximum_interval_full_robot_projected_radius_bound_m": float(interval_radius.max()),
        "intervals_requiring_larger_radius_than_planner_n": int((interval_radius > radius).sum()),
        "minimum_swept_envelope_known_space_clearance_m": minimum, "clearance_by_map_revision_m": by_stage,
        "min_physical_test_box_swept_xy_clearance_m": fixture_min,
        "base_xyz_z_minus_floor_m_range": [float((z-floor_z).min()), float((z-floor_z).max())],
    }


def verify_matched_control(control, dynamic, base, updated):
    def event(name):
        return next(row for row in dynamic["events"] if row["event"] == name)

    injected_at = event("obstacle_activated")["tick"]
    detected_at = event("first_detection")["tick"]
    rows, opposite = dynamic["rows"], control["rows"]
    equal_n = injected_at+1
    check(rows[:equal_n] == opposite[:equal_n], "Matched trajectories differ before obstacle activation")
    obstacle_path = event("obstacle_activated")["collider"]
    injected_hits = [r for r in read_rows(dynamic["path"] / "scan_rays.csv") if r["collider"] == obstacle_path]
    check(injected_hits and min(int(r["tick"]) for r in injected_hits) > injected_at,
          "The ray log contains a collider hit at or before activation")
    detection_hits = [r for r in injected_hits if int(r["tick"]) == detected_at and int(r["initial_map_state"]) == 0]
    check(len(detection_hits) >= 2, "Detection tick lacks measured ray support from the introduced obstacle")
    check(not any(r["collider"] == obstacle_path for r in read_rows(control["path"] / "scan_rays.csv")),
          "Counterfactual scan contains the obstacle")
    points = np.array(dynamic["receipt"]["planned_waypoints_xy_m"])
    revised = np.array(event("replan_ready")["waypoints_xy_m"])
    minimum = min(updated.segment(a, b) for a, b in zip(revised[:-1], revised[1:]))
    threshold = dynamic["receipt"]["guard_margin_m"]
    before = base.segment(points[0], points[-1])
    after = updated.segment(points[0], points[-1])
    check(before >= threshold and after < threshold and minimum >= threshold,
          "Old plan was not invalidated or replacement plan did not clear the same margin")
    return {"prefix_identical_through_activation_tick": injected_at, "prefix_pose_rows_n": equal_n,
            "direct_known_space_envelope_clearance_before_and_after_m": [before, after],
            "replacement_path_clearance_lower_m": minimum,
            "actual_detected_beams_on_activated_collider_n": len(detection_hits),
            "first_ray_hit_tick": min(int(r["tick"]) for r in injected_hits),
            "detection_tick": detected_at,
            "replacement_route_planned_length_m": float(np.linalg.norm(np.diff(revised, axis=0), axis=1).sum())}


def run(package, out, case_paths):
    out.mkdir()
    with np.load(package / "costmap.npz") as pack:
        initial = dict(pack)
    with np.load(package / "occupancy.npz") as pack:
        support = pack["floor_evidence_frames"] >= 2
    with np.load(package / "assembly_inputs.npz") as geom:
        origin = initial["grid_origin_m"]
        cell = float(initial["resolution_m"])
        floor = FloorSurface(geom["floor_v"], geom["floor_f"], origin, cell, initial["floor_plane"], support)
        mesh = MeasuredMesh(geom["obstacle_v"], geom["obstacle_f"])
    model = read_json(package / "model.json")
    sweeps, measurements, cases = {}, {}, {}
    for path in case_paths:
        receipt = read_json(path / "metrics.json")
        check(receipt["status"] == "PASS", f"Execution failed {path}")
        native = receipt["native_metrics"]
        for kind in ("trajectory", "contact"):
            target = path / native[f"{kind}_file"]
            check(sha256(target) == native[f"{kind}_sha256"], f"{kind} identity mismatch")
        events = read_json(path / "events.json")["events"]
        case = read_json(path / "case_spec.json")["case"]
        rows = read_rows(path / native["trajectory_file"])
        with np.load(path / "costmaps_before_after.npz") as source:
            grids = dict(source)
        check(np.array_equal(initial["state_2d"], grids["state_before"]), "A run had different initial costmap")
        sweeps[case["id"]] = actual_sweep(rows, receipt, grids, floor, model, events)
        cases[case["id"]] = {"path": path, "rows": rows, "grids": grids, "receipt": receipt, "events": events}
        if case["id"] == "narrow_measured":
            nominal, observed = narrow_profiles(case, rows, grids["state_before"], origin[:2], cell, floor, mesh)
            measurements = {"input_height_offsets_m": HEIGHTS_M, "ray_alignment_tolerance_m": FACE_GRID_ALIGNMENT_M,
                            "query": "10cm map DDA to first nonfree boundary and independent original triangle rays",
                            "nominal_by_leg": profile_summary(nominal), "physx_actual_by_leg": profile_summary(observed)}
            check(all(item["matched_measured_both_sides_n"] for item in measurements["nominal_by_leg"].values()),
                  "The planned B route lacks two-sided measured clearance on one leg")
            check(all(item["matched_measured_both_sides_n"] for item in measurements["physx_actual_by_leg"].values()),
                  "The actual B run misses an independently corroborated measured section")
            write_json(out/"measured_corridor_cross_sections.json", {"summary": measurements,
                                                                    "nominal": nominal, "physx_actual": observed})
    matched = None
    if "control_no_obstacle" in cases and "dynamic_obstacle" in cases:
        c = cases["dynamic_obstacle"]
        matched = verify_matched_control(cases["control_no_obstacle"], c,
                                         Field(c["grids"]["state_before"], origin),
                                         Field(c["grids"]["state_after"], origin))
    write_json(out / "patrol_audit.json", {"swept_actual": sweeps, "pair_control": matched,
                                          "measured_corridor": measurements})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("case_outputs", type=Path, nargs="+")
    args = parser.parse_args()
    run(args.package, args.output, args.case_outputs)
