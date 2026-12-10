"""Freeze an experiment on the packaged S20 Geometry and Phase VI evidence map."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ASSETS = ("s20_patrol_scene.usdc", "phase6_measured_scene.usdc", "burger_dynamics.usda", "model.json", "costmap.npz")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(package, output, narrow_plan=None):
    historical = json.loads((package/"replay.json").read_text())
    initial = {record["id"]: record for record in historical["cases"]}
    closed = deepcopy(initial["closed_loop"])
    narrow_reference = deepcopy(initial["narrow"])
    narrow_reference["id"] = "narrow_reference"
    narrow_reference["description"] = "Historical known-space comparison. The nearest boundary can include Unknown."
    sensor = {
        "translation_from_base_m": [.065, 0., .085], "floor_plane_z": historical["floor_plane_z"],
        "orientation_from_base_xyzw": [0., 0., 0., 1.], "frequency_hz": 10,
        "fan_deg": [-60, 60], "beams": 61, "range_m": .90, "alert_range_m": .53,
        "return_rule": "closest PhysX hit, known-free discrepancy, minimum two beams",
        "local_grid_m": .05, "pose_source": "simulator ground truth", "time_source": "physics tick",
    }
    control = {
        **initial["straight"], "id": "control_no_obstacle", "start_yaw_rad": 0.,
        "live_sensor": True, "sensor_config": sensor,
    }
    obstacle = {**deepcopy(control), "id": "dynamic_obstacle"}
    a, b = np.asarray(control["waypoints_xy_m"])
    xy = a + .65*(b-a)
    plane = np.asarray(historical["floor_plane_z"])
    height = .15
    floor_z = float(xy @ plane[:2]+plane[2])
    obstacle["during_motion_obstacle"] = {
        "center_xyz_m": [*xy.tolist(), floor_z+height/2], "size_xyz_m": [.08, .10, height],
        "trigger_progress_m": .045, "trigger_min_speed_m_s": .10,
    }
    measured_turn = {
        "id": "narrow_measured",
        "description": "Known Free wide two-sided passage and 160 degree turn, at a separate placement in component 3",
        "waypoints_xy_m": [[5.727037086855466, .05940952255126036],
                           [6.422503681783595, -.12694018992255457],
                           [6.053885261853549, .13116920643541613]],
        "start_yaw_rad": math.radians(-15.), "terminal_yaw_rad": math.radians(145.),
        "known_component": 3,
        "measured_sections": {"sample_spacing_m": .01, "heights_above_floor_m": [.16, .35, .75, 1.05]},
        "fixture_boxes": [],
    }
    cases = [closed, measured_turn, narrow_reference, control, obstacle]
    if narrow_plan:
        candidate = json.loads(narrow_plan.read_text())
        if candidate["id"] != "narrow_measured":
            raise ValueError("Supplemental route must be identified as narrow_measured")
        cases[1] = candidate
    data = {
        "name": "s20_phase7_patrol", "scene": "S20 Floor 9", "floor_prim": "/World/Collision/Floor",
        "floor_plane_z": historical["floor_plane_z"], "gravity_m_s2": historical["gravity_m_s2"],
        "p0_assets_sha256": {name: sha256(package/name) for name in ASSETS}, "cases": cases,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        stream.write(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--narrow-plan", type=Path)
    args = parser.parse_args()
    run(args.package, args.experiment, args.narrow_plan)
