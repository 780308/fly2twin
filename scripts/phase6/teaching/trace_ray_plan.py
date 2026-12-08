"""Check one historical ray against the accepted Phase VI map and patrol."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


def compare(plan, trace, execution=None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scenes"))
    from near_floor import refine
    from prepare import Field

    execution_roi = trace["probes"][0]
    i, j, _ = execution_roi["ijk"]
    q = np.asarray(execution_roi["center_xyz_m"][:2])
    exp = json.loads((plan / "experiment.json").read_text())
    route = next(case for case in exp["cases"] if case["id"] == "closed_loop")
    a, b = np.asarray(route["waypoints_xy_m"][:2])
    if not (a[0] <= q[0] <= b[0] and a[1] == b[1]):
        raise ValueError("The recorded example expects a sweep along the first horizontal leg")
    with np.load(plan / "costmap.npz") as f:
        grid = {name: f[name] for name in f.files}
    radius, delta = float(grid["envelope_radius_m"]), float(grid["resolution_m"])
    center_to_cell = max(0, abs(a[1] - q[1]) - delta / 2)
    observed = grid["state_2d"]
    counterfactual = observed.copy()
    counterfactual[i, j] = -1
    known = Field(observed, grid["grid_origin_m"])
    unknown = Field(counterfactual, grid["grid_origin_m"])
    with np.load(trace["ray_file"]) as f:
        rays = {name: f[name] for name in ("origins", "endpoints", "packet_index")}
    for name in rays:
        row = trace["ray_row"]
        rays[name] = np.concatenate((rays[name][:row], rays[name][row + 1:]))
    with np.load(trace["grid_file"]) as phase2_grid:
        without_hit, without_free = refine(rays, phase2_grid)
    h, f = grid["near_floor_hits"], grid["near_floor_free"]
    dh, df = h.astype(int) - without_hit, f.astype(int) - without_free
    positions = (trace["probes"][0]["ijk"][:2], trace["probes"][1]["ijk"][:2])
    probes = [{"ij": [u,v], "projected_state": int(observed[u,v]), "h": h[u,v].tolist(), "f": f[u,v].tolist(),
               "delta_without_ray_h": dh[u,v].tolist(), "delta_without_ray_f": df[u,v].tolist(),
               "fine_center_allowed": bool(grid["planner_center_pass"][5*u + 2, 5*v + 2])} for u,v in positions]
    result = dict(plan=str(plan), traced_cell_ij=[i, j], first_leg_xy_m=[a.tolist(), b.tolist()],
                  traced_cell_center_distance_from_reference_m=float(abs(a[1] - q[1])),
                  traced_cell_square_distance_from_reference_m=float(center_to_cell),
                  robot_envelope_radius_m=radius, first_leg_sweep_covers_part_of_cell=bool(center_to_cell < radius),
                  first_leg_envelope_clearance_lower_m=known.segment(a, b),
                  if_entire_cell_unknown_clearance_lower_m=unknown.segment(a, b),
                  route_planned_length_m=route["planned_length_m"],
                  route_planned_envelope_clearance_lower_m=route["planned_envelope_clearance_lower_m"],
                  near_floor_probes=probes, changed_near_floor_bins_h=int(np.count_nonzero(dh)),
                  changed_near_floor_bins_f=int(np.count_nonzero(df)))
    if execution is not None:
        with (execution / "trajectory_closed_loop.csv").open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["segment"] == "0" and r["phase"] == "drive"]
        chosen = min(rows, key=lambda r: abs(float(r["x_m"]) - q[0]))
        tick = chosen["tick"]
        with (execution / "contacts_closed_loop.csv").open() as stream:
            contacts = [r for r in csv.DictReader(stream) if r["tick"] == tick]
        receipt = json.loads((execution / "physx_execution.json").read_text())
        metrics_raw = receipt["executions"]
        metrics = (metrics_raw["closed_loop"] if isinstance(metrics_raw, dict) else
                   next(c for c in metrics_raw if c["id"] == "closed_loop"))
        fields = ("physx_steps_n", "tracking_samples_n", "tracking_rmse_m", "end_error_m",
                  "min_map_swept_clearance_m", "collision_samples_n", "collision_events_n",
                  "after_settling_samples_n", "supported_after_settling_samples_n",
                  "guard_stops_n", "slip_abs_ratio_p95", "slip_wheel_samples_n", "termination")
        result.update(execution=str(execution), nearest_drive_row=chosen, contacts_at_tick=contacts,
                      metrics={key: metrics[key] for key in fields})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("ray_trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--execution", type=Path)
    args = parser.parse_args()
    trace = json.loads(args.ray_trace.read_text())
    result = compare(args.plan, trace, args.execution)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
