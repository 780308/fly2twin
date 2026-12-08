"""Independently read and validate the trajectory, actual bounds, and map evidence."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from prepare import Clearance, level_at, sha, with_patch, write_json


def minimum(values):
    good = values[np.isfinite(values)]
    return float(good.min()) if len(good) else None


def audit(package, execution):
    config = json.loads((package / "navigation.json").read_text())
    coords = json.loads((package / "coordinates.json").read_text())
    plan = json.loads((package / "routes.json").read_text())
    evidence = json.loads((execution / "physx_execution.json").read_text())
    assert evidence["stage_sha256"] == sha(package / "scene.usdc")
    assert evidence["status"] == "PASS"
    grid = np.load(package / "traversability.npz")
    c = config["controller"]
    model = config["model"]
    field = Clearance(grid["state_2d"], grid["grid_origin_m"][:2], float(grid["resolution_m"]),
                      float(np.linalg.norm(np.asarray(model["body_dimensions_m"][:2])/2)),
                      model["safety_margin_m"], config["segment_sample_spacing_m"])
    tests = {t["id"]:t for t in plan["tests"]}
    outcomes = []
    for row in evidence["executions"]:
        route_name = row["id"]
        t = tests.get(route_name, {})
        run_field = with_patch(field, *t["patch_ij_bounds_inclusive"]) if "patch_ij_bounds_inclusive" in t else field
        file = execution / row["trajectory_file"]
        assert sha(file) == row["trajectory_sha256"]
        with file.open() as stream:
            samples = list(csv.DictReader(stream))
        sample_n = len(samples)
        assert sample_n == row["observations_n"]
        pose = np.asarray([[float(s[k]) for k in ("x_m","y_m","z_m","qx","qy","qz","qw")] for s in samples])
        div = np.arange(sample_n)
        times = np.asarray([float(s["time_s"]) for s in samples])
        assert np.array_equal([int(s["tick"]) for s in samples], div) and np.allclose(times,div*c["dt_s"])
        assert np.max(np.linalg.norm(pose[:,3:5],axis=1)) < 1e-6
        assert np.allclose(np.linalg.norm(pose[:,3:7],axis=1),1,atol=1e-6,rtol=0)
        assert np.max(np.abs(pose[:,2] - level_at(pose[:,:2],grid["floor_plane"]))) < 1e-5
        assert all(abs(float(s["cmd_v_m_s"])) <= c["max_speed_m_s"]+1e-10 and
                   abs(float(s["cmd_omega_rad_s"])) <= c["max_yaw_rate_rad_s"]+1e-10 for s in samples)
        assert row["max_actual_speed_xyz_m_s"] <= c["max_speed_m_s"]+.001
        assert row["max_actual_yaw_rate_rad_s"] <= c["max_yaw_rate_rad_s"]+.001
        assert sum(bool(s["body_hit_paths"]) for s in samples) == row["collision_ticks_n"] == 0
        feet = sum(int(s["floor_supported_feet_n"]) for s in samples)
        assert feet == row["foot_support_hits_n"] == row["foot_probes_n"]
        xyz = pose[:,:3]
        locations = np.floor((xyz[:,:2]-run_field.origin)/run_field.res).astype(int)
        occupied_center = int(np.sum(run_field.state[tuple(locations.T)] == 1))
        unknown_center = int(np.sum(run_field.state[tuple(locations.T)] == -1))
        assert occupied_center == unknown_center == 0
        delta = np.linalg.norm(np.diff(xyz[:,:2],axis=0),axis=1)
        d_map = run_field.distance(xyz[:,:2])
        d_occ = run_field.distance(xyz[:,:2],occupied_only=True)
        # Distance to a closed set is 1-Lipschitz. Between the tick endpoints,
        # the minimum is bounded by both distances and the actual segment length.
        bound = (d_map[:-1]+d_map[1:]-delta)/2-run_field.radius
        occ_bound = (d_occ[:-1]+d_occ[1:]-delta)/2-run_field.radius
        assert bound.min() >= run_field.margin
        legs = plan["loop"]["legs"] if route_name == "closed_loop" else [t]
        margins = d_map-run_field.radius
        errors=[]
        for target,item in zip(legs,row["waypoint_metrics"], strict=True):
            error = float(np.linalg.norm(xyz[item["reached_at_tick"]] - target["reference_base_xyz_m"][-1]))
            errors.append(error)
            assert abs(error-item["error_m"]) < 1e-9 and error <= c["waypoint_pass_m"]
        closure_xyz = float(np.linalg.norm(xyz[-1]-xyz[0])) if route_name == "closed_loop" else None
        closure_yaw = abs(float(np.angle(np.exp(1j*(float(samples[-1]["yaw_rad"])-float(samples[0]["yaw_rad"])))))) if closure_xyz is not None else None
        if closure_xyz is not None:
            assert closure_xyz <= c["waypoint_pass_m"] and closure_yaw <= c["loop_yaw_pass_rad"]
        assert row["status"] == "PASS"

        stats = {}
        for key in ("floor_return_median_m","roughness_p90_p10_m","local_slope_deg",
                    "adjacent_height_difference_proxy_m","free_disk_diameter_lower_bound_m",
                    "surveyed_clear_height_lower_bound_m","max_obstacle_return_voxel_top_m"):
            values = grid[key][tuple(locations.T)]
            good = np.isfinite(values)
            stats[key] = {"valid_frames_n":int(good.sum()),"sample_frames_n":sample_n,
                          "min":minimum(values),"max":float(values[good].max()) if good.any() else None}
        output_csv = execution / f"clearance_{route_name}.csv"
        with output_csv.open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["tick","time_s","footprint_clearance_to_occupied_or_unknown_m",
                             "footprint_clearance_to_occupied_only_m", "continuous_next_interval_lower_bound_m"])
            writer.writerows(zip(div,times,margins,d_occ-run_field.radius,np.r_[bound,np.nan]))
        actual_horizontal_speed = delta/c["dt_s"]
        combined = {"id":route_name,"role":t.get("kind","closed_loop"),"pass":True,
                    "ticks_n":sample_n,"continuous_intervals_n":len(bound),"body_hit_ticks_n":0,
                    "unsafe_intervals_n":int((bound < run_field.margin).sum()),
                    "unknown_center_ticks_n":unknown_center,"occupied_center_ticks_n":occupied_center,
                    "floor_supported_probe_n":feet,"floor_probe_count":row["foot_probes_n"],
                    "least_certified_footprint_clearance_to_occupied_or_unknown_m":float(bound.min()),
                    "least_certified_footprint_clearance_to_projected_occupied_only_m":float(occ_bound.min()),
                    "safety_margin_m":field.margin,"least_margin_surplus_m":float(bound.min()-field.margin),
                    "all_waypoint_errors_m":errors,"closed_loop_xyz_error_m":closure_xyz,"closed_loop_yaw_error_rad":closure_yaw,
                    "duration_s":float(times[-1]),"distance_xy_m":float(delta.sum()),
                    "max_actual_horizontal_speed_m_s":float(actual_horizontal_speed.max()),
                    "terrain_frames":stats,"trace_file":file.name,"clearance_file":output_csv.name}
        outcomes.append(combined)
    rejected = [t for t in plan["tests"] if t["kind"] == "target_rejection"]
    assert all(field.state[tuple(t["goal_ij"])] == t["goal_cell_state"] and
               not field.pass_cells[tuple(t["goal_ij"])] for t in rejected)
    rejections = {}
    for cls in ("UNKNOWN","OCCUPIED"):
        denominator = sum(t["goal_cell_state"] == (-1 if cls=="UNKNOWN" else 1) for t in rejected)
        numerator = sum(t["planner_result"]=="REJECTED_"+cls for t in rejected)
        assert denominator > 0 and numerator == denominator
        rejections[cls.lower()] = {"rejected_n":numerator, "tested_n":denominator}
    n_replans = sum(r["role"] == "local_replan" for r in outcomes)
    expected = {"closed_loop"} | {t["id"] for t in plan["tests"] if t["kind"] in ("local_replan","narrow_passage")}
    assert {item["id"] for item in outcomes} == expected and n_replans >= 3
    assert evidence["dead_end_physx"]["fixture_hit"]
    assert np.linalg.norm(coords["gravity_map_m_s2"][:2]) < 1e-9
    summary = {
        "status":"PASS","phase_scope":"Pose-feedback kinematic proxy and geometric collision in metric surveyed space",
        "executions":outcomes,
        "case_stats":{"successful":len(outcomes),"executed":len(evidence["executions"]),
                      "local_replans_successful":n_replans, "local_replans_executed":n_replans,
                      "nominal_paths_physically_hit_by_fixture":evidence["forced_fixture_hits_n"],
                      "nominal_paths_force_checked":n_replans,
                      "closed_loop_count":1,"closed_loop_passed":1,
                      "dead_end_fixture":evidence["dead_end_physx"],"goal_rejections":rejections},
        "metric_convention":"Lower bound on continuous horizontal clearance of the circumscribed chassis disk "
        "to the union of body-band cells (occupied and/or unknown in the map, including synthetic barriers). "
        "The 0.05 m safety requirement is compared once. PhysX checks physical overlap and linear sweeps separately.",
    }
    write_json(execution / "collision_report.json",summary)
    print("AUDIT PASS", len(outcomes), "executions,", n_replans, "full replans,", rejections)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("package",type=Path)
    cli.add_argument("execution",type=Path)
    args=cli.parse_args()
    audit(args.package,args.execution)
