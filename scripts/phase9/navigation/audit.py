"""Recompute historical center access, repeatability, motion and contact metrics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/phase6/dynamics"))
from safety import MapGuard


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def label_facts(center, step):
    labels, n = ndimage.label(center)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    if not n:
        return {"cells": 0, "largest_cells": 0, "largest_span_m": [0., 0.]}
    region = np.argwhere(labels == sizes.argmax() + 1)
    return {"cells": int(center.sum()), "largest_cells": len(region),
            "largest_area_m2": len(region) * step**2, "largest_span_m": (np.ptp(region, axis=0) * step).tolist()}


def map_audit(old_file, new_file, observed_file):
    with np.load(old_file) as old, np.load(new_file) as current, np.load(observed_file) as obs:
        shape = old["state_2d"].shape
        fine_cell = .02
        fine = np.repeat(np.repeat(old["state_2d"] == 0, 5, axis=0), 5, axis=1)
        distance = ndimage.distance_transform_edt(fine) * fine_cell - fine_cell / np.sqrt(2)
        old_radius, old_margin = float(old["envelope_radius_m"]), float(old["min_margin_m"])
        old_limits = [(0., 0.), (old_radius, 0.), (old_radius, old_margin), (old_radius, old_margin + .012)]
        before = [dict(radius_m=r, margin_and_reserve_m=m, **label_facts(fine & (distance >= r + m), fine_cell))
                  for r, m in old_limits]
        new = current["state_2d"]
        origin, cell = current["grid_origin_m"][:2], float(current["resolution_m"])
        center = current["center_allowed"]
        coordinates = np.moveaxis(np.indices(new.shape), 0, -1) * cell + origin + cell / 2
        old_lo = old["grid_origin_m"][:2]
        old_hi = old_lo + np.asarray(shape) * float(old["resolution_m"])
        old_footprint = ((coordinates >= old_lo) & (coordinates < old_hi)).all(axis=2)
        no_reserve = (new == 0) & (current["center_clearance_m"] >= old_margin)
        raw_floor = obs["floor_evidence_frames"] >= 3
        ray_band = np.all(obs["state"][..., obs["body_band"]] == 0, axis=-1)
        hit_band = np.any(obs["state"][..., obs["body_band"]] == 1, axis=-1)
        metrics = {
            "historical_sha256": sha(old_file),
            "historical_grid_fine_reconstruction_2cm": before,
            "new_grid_5cm_strict": label_facts(center, cell),
            "new_grid_5cm_without_extra_planning_reserve": label_facts(no_reserve, cell),
            "new_grid_5cm_inside_old_crop": label_facts(center & old_footprint, cell),
            "new_free_cells_outside_old_crop": int(((new == 0) & ~old_footprint).sum()),
            "new_safe_center_cells_outside_old_crop": int((center & ~old_footprint).sum()),
            "new_repeated_floor_support_missing_body_band_free_cells": int((raw_floor & ~ray_band).sum()),
            "new_ray_free_body_band_missing_repeated_floor_support_cells": int((ray_band & ~raw_floor).sum()),
            "new_occupied_body_band_cells_with_floor_support": int((hit_band & raw_floor).sum()),
            "new_map_undilated": label_facts(new == 0, cell),
        }
    return metrics


def run_audit(path, package):
    receipt = json.loads((path / "physics_validation.json").read_text())
    d = receipt["native_metrics"]
    source = path / d["trajectory_file"]
    with source.open() as handle:
        rows = list(csv.DictReader(handle))
    with (path / d["contact_file"]).open() as handle:
        contacts = list(csv.DictReader(handle))
    model = json.loads((package / "model.json").read_text())
    guard = MapGuard(package / "costmap.npz", model)
    t = np.array([float(row["t_s"]) for row in rows])
    ticks = np.array([int(row["tick"]) for row in rows])
    max_time_error = np.max(np.abs(t - ticks / 120))
    xyz = np.array([[float(row[k]) for k in ("x_m", "y_m", "z_m")] for row in rows])
    xy = xyz[:, :2]
    points = np.asarray(receipt["planned_waypoints_xy_m"])
    delta = np.diff(points, axis=0)
    frac = np.clip(np.einsum("nkj,kj->nk", xy[:, None] - points[:-1], delta) /
                   np.square(delta).sum(axis=1), 0., 1.)
    closest = points[:-1] + frac[..., None] * delta
    cross_track = np.linalg.norm(xy[:, None] - closest, axis=2).min(axis=1)
    drive = np.array([row["phase"] == "drive" for row in rows])
    raw_support = {link: len({int(row["tick"]) for row in contacts if row["kind"] == "ground"
                             and row["link"].endswith(link) and float(row["normal_impulse_N_s"]) > 0})
                   for link in ("/LeftWheel", "/RightWheel", "/Support0")}
    collisions = [row for row in contacts if row["kind"] == "collision" and float(row["normal_impulse_N_s"]) > 0]
    clearance = min(guard.clearance(a, b) for a, b in zip(xy[:-1], xy[1:]))
    heading_distance = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    solver_odom = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    return {"status": receipt["status"], "scene": receipt["scene"], "input_case_spec_sha256": sha(path / "case_spec.json"),
            "duration_s": float(t[-1]), "samples_n": len(rows), "trajectory_sha256": sha(source),
            "contacts_sha256": sha(path / d["contact_file"]), "all_ticks_consecutive": bool(np.array_equal(ticks, np.arange(len(rows)))),
            "max_time_schedule_delta_s": float(max_time_error), "drive_xy_length_m": float(heading_distance[drive[1:]].sum()),
            "drive_xy_steps": int(drive.sum()), "full_xy_length_m": float(heading_distance.sum()), "full_xyz_length_m": float(solver_odom.sum()),
            "start_goal_displacement_m": float(np.linalg.norm(xy[-1] - xy[0])),
            "base_z_range_m": [float(xyz[:, 2].min()), float(xyz[:, 2].max())],
            "drive_polyline_rmse_m": float(np.sqrt(np.mean(cross_track[drive]**2))),
            "controller_rmse_m": d["tracking_rmse_m"], "goal_error_m": float(np.linalg.norm(xy[-1] - points[-1])),
            "min_swept_clearance_after_radius_m": clearance, "margin_m": guard.margin,
            "motion_tiles_2m": np.unique(np.floor(xy / 2.).astype(int), axis=0).tolist(),
            "allsweeps_pass": bool(clearance >= guard.margin), "support_ticks_by_link": raw_support,
            "support_after_settling": [d["supported_after_settling_samples_n"], d["after_settling_samples_n"]],
            "nonsupport_positive_contact_points": len(collisions), "nonsupport_contact_manifolds": d["collision_events_n"],
            "wheel_slip_ratio_abs_p95": d["slip_abs_ratio_p95"], "wheel_slip_measurements": d["slip_wheel_samples_n"],
            "termination": d["termination"], "guard_stops": d["guard_stops_n"], "waypoints_reached": len(d["waypoints"])}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    cmds = p.add_subparsers(dest="kind", required=True)
    maps = cmds.add_parser("map")
    for name in ("old", "new", "observed"):
        maps.add_argument(name, type=Path)
    motion = cmds.add_parser("motion")
    motion.add_argument("package", type=Path)
    motion.add_argument("runs", type=Path, nargs="+")
    a = p.parse_args()
    if a.kind == "map":
        result = map_audit(a.old, a.new, a.observed)
    else:
        result = {path.name: run_audit(path, a.package) for path in a.runs}
    with a.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
