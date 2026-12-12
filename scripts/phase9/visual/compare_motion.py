"""Check absolute and paired PhysX gates using independent fresh-process receipts."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def case_result(path, cfg):
    receipt = json.loads((path / "physics_validation.json").read_text())
    native = receipt["native_metrics"]
    motion = receipt["motion"]
    limits = cfg["absolute"]
    values = dict(contact_rows=receipt["positive_nonsupport_contact_rows_n"], guard_stops=native["guard_stops_n"],
                  path_length_m=native["path_length_m"], rmse_m=native["tracking_rmse_m"],
                  min_clearance_m=native["min_map_swept_clearance_m"], finish_xy_error_m=motion["finish_xy_error_m"],
                  terminal_speed_m_s=motion["end_hold_peak_speed_m_s"], terminal_yaw_rate_rad_s=motion["end_hold_peak_yaw_rate_rad_s"],
                  support_fraction=native["supported_after_settling_samples_n"]/native["after_settling_samples_n"],
                  slip_p95=native["slip_abs_ratio_p95"], waypoints=len(native["waypoints"]),
                  expected_waypoints=len(receipt["planned_waypoints_xy_m"])-1)
    tests = dict(
        engine_pass=receipt["status"] == "PASS", physics_rate=receipt["trajectory_rate_hz"] == cfg["physics_rate_hz"],
        positive_non_support_contacts=values["contact_rows"] <= limits["positive_nonsupport_contact_rows_max"],
        guard_stops=values["guard_stops"] <= limits["guard_stops_max"],
        clearance=values["min_clearance_m"] >= limits["ground_swept_clearance_min_m"],
        terminal_distance=values["finish_xy_error_m"] <= limits["terminal_xy_error_max_m"],
        terminal_speed=values["terminal_speed_m_s"] <= limits["terminal_speed_max_m_s"],
        terminal_turn=values["terminal_yaw_rate_rad_s"] <= limits["terminal_yaw_rate_max_rad_s"],
        settled_support=values["support_fraction"] >= limits["settled_support_fraction_min"],
        route_complete=values["waypoints"] == values["expected_waypoints"],
    )
    return receipt, dict(scored_values=values, gates=tests)


def compare(t0, t2, gates, output, arm="T2"):
    cfg = json.loads(gates.read_text())
    baseline, original = case_result(t0, cfg)
    candidate, newer = case_result(t2, cfg)
    limits = cfg["relative_t2_against_t0"]
    old, new = original["scored_values"], newer["scored_values"]
    deltas = dict(rmse_increase_m=new["rmse_m"]-old["rmse_m"], goal_increase_m=new["finish_xy_error_m"]-old["finish_xy_error_m"],
                  path_length_delta=abs(new["path_length_m"]-old["path_length_m"])/old["path_length_m"],
                  slip_p95_increase=new["slip_p95"]-old["slip_p95"])
    tests = dict(
        rmse=deltas["rmse_increase_m"] <= limits["tracking_rmse_increase_max_m"],
        terminal_error=deltas["goal_increase_m"] <= limits["terminal_error_increase_max_m"],
        path_length=deltas["path_length_delta"] <= limits["path_length_relative_delta_max"],
        slip_p95=deltas["slip_p95_increase"] <= limits["wheel_slip_p95_increase_max"],
    )
    case0 = json.loads((t0 / "case_spec.json").read_text())
    case2 = json.loads((t2 / "case_spec.json").read_text())
    inputs = ("burger_dynamics.usda", "measured_collision.usdc", "dynamic_scene.usdc", "costmap.npz",
              "robot_visual.usdc", "route.json", "replay.json", "model.json")
    # The first TUM dry-run predates the per-leg cap field. An empty mapping applies no cap.
    for entry in (case0, case2):
        entry["case"].setdefault("linear_speed_caps_m_s", {})
    identity = {
        "same_physics_files": all(baseline["stage_assets_sha256"][file] == candidate["stage_assets_sha256"][file] for file in inputs),
        "same_case": case0["case"] == case2["case"],
        "same_controller": case0["controller"] == case2["controller"],
        "same_initial_pose": case0["initial_pose"] == case2["initial_pose"],
    }
    raw_hash_matches = {}
    for name in ("trajectory_tum_patrol.csv", "contacts_tum_patrol.csv", "rigid_link_poses.jsonl",
                 "costmaps_before_after.npz", "events.json"):
        one, two = digest(t0 / name), digest(t2 / name)
        raw_hash_matches[name] = {"same": one == two, "T0_sha256": one, f"{arm}_sha256": two}
    passed = all([*original["gates"].values(), *newer["gates"].values(), *tests.values(), *identity.values()])
    output.mkdir(parents=True)
    (output / "motion_pair.json").write_text(json.dumps({
        "status": "PASS" if passed else "FAIL", "T0": original, arm: newer,
        "deltas": deltas, "paired_gates": tests, "same_physics_inputs": identity, "raw_hash_matches": raw_hash_matches,
        "gates_sha256": digest(gates), "input_runs": [t0.name, t2.name],
    }, indent=2) + "\n")
    if not passed:
        raise RuntimeError(f"{arm} PhysX failed at least one frozen absolute or paired gate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("t0", type=Path)
    parser.add_argument("t2", type=Path)
    parser.add_argument("gates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=("T2", "T3"), default="T2")
    args = parser.parse_args()
    compare(args.t0, args.t2, args.gates, args.output, args.arm)
