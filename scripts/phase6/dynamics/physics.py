"""Isaac Sim entry point for author, export, reopen, and CPU PhysX execution."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import traceback

import numpy as np
import omni.kit.app
import omni.usd
from pxr import UsdGeom, UsdPhysics

sys.path[:0] = ["/code", "/scene_code"]

from robot import ROBOT, SCENE
from runner import CaseRun
from safety import MapGuard
from scene import FLOOR, build_stage
from telemetry import sha, write_csv

OUTPUT = Path("/execution")
CODE = Path("/code")
INPUT = Path(os.environ["DYNAMICS_INPUT"])
MODE = os.environ["DYNAMICS_MODE"]
CASE = os.environ.get("DYNAMICS_CASE", "")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(path.read_text())


def build_experiment():
    experiment = read_json(INPUT)
    model = OUTPUT / "model.json"
    shutil.copyfile(CODE / model.name, model)
    map_input = INPUT.parent / experiment.get("costmap", "costmap.npz")
    if map_input.exists():
        shutil.copyfile(map_input, OUTPUT / "costmap.npz")
        experiment["costmap"] = "costmap.npz"
        if "floor_plane_z" not in experiment:
            with np.load(map_input) as costs:
                experiment["floor_plane_z"] = costs["floor_plane"].tolist()
    else:
        experiment.pop("costmap", None)
    scene_path = build_stage(INPUT, experiment, OUTPUT, read_json(model))
    experiment["exported_scene"] = scene_path.name
    experiment["robot_model"] = "burger_dynamics.usda"
    experiment["model_config"] = model.name
    write_json(OUTPUT / "replay.json", experiment)
    return experiment, OUTPUT


def inspect(stage):
    if UsdGeom.GetStageMetersPerUnit(stage) != 1. or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("Expected a reopened meter and Z-up stage")
    if stage.GetPrimAtPath(SCENE).GetAttribute("physxScene:enableGPUDynamics").Get():
        raise ValueError("Expected the exported scene to use CPU dynamics")
    robot = stage.GetPrimAtPath(ROBOT)
    if not robot or not robot.HasAPI(UsdPhysics.ArticulationRootAPI):
        raise ValueError("Reopened scene lacks the robot articulation")
    links, joints = [], []
    for prim in stage.Traverse():
        prim_path = str(prim.GetPath())
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            api = UsdPhysics.RigidBodyAPI(prim)
            if not prim_path.startswith(ROBOT + "/") or api.GetKinematicEnabledAttr().Get():
                raise ValueError(f"Unexpected rigid body {prim_path}")
            mass = UsdPhysics.MassAPI(prim)
            props = {name: getattr(mass, f"Get{name}Attr")().Get() for name in ("Mass", "CenterOfMass", "DiagonalInertia")}
            links.append({"path": prim_path, "mass_kg": props["Mass"], "com_m": list(props["CenterOfMass"]),
                          "principal_inertia_kg_m2": list(props["DiagonalInertia"]),
                          "kinematic": api.GetKinematicEnabledAttr().Get()})
        if prim.IsA(UsdPhysics.Joint):
            info = {"path": prim_path, "type": prim.GetTypeName()}
            if prim.IsA(UsdPhysics.RevoluteJoint):
                drive = UsdPhysics.DriveAPI.Get(prim, "angular")
                info.update({"drive": drive.GetTypeAttr().Get(), "maximum_drive_force": drive.GetMaxForceAttr().Get(),
                             "damping_Nm_per_deg_s": drive.GetDampingAttr().Get()})
            joints.append(info)
    expect = 2
    if len([j for j in joints if j["type"] == "PhysicsRevoluteJoint" and j.get("drive") == "force"]) != expect:
        raise ValueError(f"Expected {expect} velocity-driven revolute joints")
    static_geometry = {}
    for location in (FLOOR, "/World/Collision/MeasuredObstacles"):
        prim = stage.GetPrimAtPath(location)
        if prim and prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype="<f4")
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype="<i4")
            static_geometry[location] = {"vertices_n": len(points), "indices_n": len(indices),
                "vertices_sha256_float32_le": hashlib.sha256(points.tobytes()).hexdigest(),
                "indices_sha256_int32_le": hashlib.sha256(indices.tobytes()).hexdigest()}
    return links, joints, static_geometry


async def run():
    if MODE == "replay":
        experiment, package = read_json(INPUT), INPUT.parent
    else:
        experiment, package = build_experiment()
    model = package / experiment["model_config"]
    stage_path = package / experiment["exported_scene"]
    context = omni.usd.get_context()
    success, details = await context.open_stage_async(str(stage_path))
    if not success:
        raise ValueError(details)
    links, joints, static_geometry = inspect(context.get_stage())
    await context.close_stage_async()
    cfg = read_json(model)
    results = []
    for case in experiment["cases"]:
        if not re.fullmatch("[A-Za-z0-9_-]+", case["id"]):
            raise ValueError(f"Invalid case identifier {case['id']}")
        for i in range(case.get("repeat", 1)):
            case_id = f"{case['id']}_r{i+1:02d}" if case.get("repeat", 1) > 1 else case["id"]
            if CASE and CASE not in (case["id"], case_id):
                continue
            guard = None
            if experiment.get("costmap") and not case.get("intentional_contact"):
                guard = MapGuard(package / experiment["costmap"], cfg)
            success, details = await context.open_stage_async(str(stage_path))
            if not success:
                raise ValueError(details)
            stage = context.get_stage()
            live_gravity = UsdPhysics.Scene(stage.GetPrimAtPath(SCENE))
            grav = np.asarray(live_gravity.GetGravityDirectionAttr().Get()) * live_gravity.GetGravityMagnitudeAttr().Get()
            result = CaseRun(stage, experiment, case, case_id, cfg, guard, OUTPUT).run()
            await context.close_stage_async()
            result["intentional_contact"] = bool(case.get("intentional_contact") or experiment["name"] == "flat" and case.get("kind") == "contact")
            print(f"{case_id} {result['status']} t={result['duration_s']:.3f}s "
                  f"collision_samples={result['collision_samples_n']} termination={result['termination']}", flush=True)
            results.append(result)
    if not results:
        raise ValueError("No cases matched")
    replay_source = package / "replay.json"
    collision_summary = {r["id"]: {key: r[key] for key in (
        "kind", "status", "collision_samples_n", "collision_events_n", "samples_n", "physx_steps_n",
        "peak_collision_force_N", "contact_pairs", "contact_file", "contact_sha256",
        "min_map_swept_clearance_m", "clearance_samples_n", "guard_stops_n",
        "guard_label", "intentional_contact")} for r in results}
    used = [stage_path, model, package / experiment["robot_model"], replay_source]
    if experiment.get("costmap"):
        used.append(package / experiment["costmap"])
    used_sensor = any(case.get("live_sensor") for case in experiment["cases"])
    write_json(OUTPUT / "physx_execution.json", {
        "engine": "Isaac Sim 5.0.0 CPU PhysX TGS",
        "mode": MODE, "name": experiment["name"], "dt_s": cfg["physics"]["dt_s"],
        "gravity_m_s2": grav.tolist(), "model_config": cfg["name"],
        "model_files_sha256": {file.name: sha(file) for file in used},
        "controlled_stage": str(stage_path), "links": links, "joints": joints,
        "static_geometry": static_geometry,
        "live_sensor_code_sha256": sha(Path("/scene_code/live_sensor.py")) if used_sensor else None,
        "model_envelope_radius_m": cfg["envelope_radius_m"],
        "model_height_m": cfg["extent_above_ground_m"],
        "total_mass_kg": sum(link["mass_kg"] for link in links),
        "pass_count": sum(item["status"] == "PASS" for item in results), "runs_n": len(results), "executions": results,
        "drive_torque_readback": "PhysX projected joint force in angular DOF separately from clipped drive-law torque proxy.",
        "force_method": "Absolute impulse projected onto the contact normal divided by the physics time step, summed by link and category.",
        "collision_event_method": "Contiguous positive non-support contact samples count as one event.",
        "trajectory_rate_hz": 1 / cfg["physics"]["dt_s"],
        "qualified_map_distance_method": "Exact point-to-square field with sweep sampling bound less full robot planning envelope.",
    })
    write_json(OUTPUT / "collision_report.json", collision_summary)
    cols = ["id", "kind", "status", "duration_s", "path_length_m", "end_error_m", "end_heading_error_rad",
            "samples_n", "tracking_rmse_m", "tracking_samples_n", "max_speed_m_s", "max_yaw_rate_rad_s",
            "min_map_swept_clearance_m", "clearance_samples_n", "collision_samples_n", "collision_events_n",
            "peak_ground_normal_force_N", "max_abs_roll_rad", "max_abs_pitch_rad", "slip_abs_ratio_p95",
            "odom_rmse_m", "final_odom_error_m", "peak_abs_projected_joint_Nm", "peak_abs_drive_law_Nm"]
    write_csv(OUTPUT / "metrics.csv", [{key: item[key] for key in cols} for item in results], cols)


async def main():
    status = 0
    try:
        await omni.kit.app.get_app().next_update_async()
        await run()
    except Exception:
        status = 1
        (OUTPUT / "exception.txt").write_text(traceback.format_exc())
        traceback.print_exc()
    omni.kit.app.get_app().post_quit(status)


asyncio.ensure_future(main())
