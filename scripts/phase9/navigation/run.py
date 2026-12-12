"""Run a frozen Phase IX route in a new Isaac Sim 5 process."""
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import omni.usd
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parents[1]
sys.path[:0] = [str(HERE), str(SCRIPTS / "phase8" / "film"), str(SCRIPTS / "phase7"),
                str(SCRIPTS / "phase7" / "patrol"), str(SCRIPTS / "phase7" / "video")]
from patrol import audit_plan, evidence_report
from robot import ROBOT, SCENE
from safety import MapGuard
from scene import FLOOR, load_case_pose
from scene_common import OUTPUT, get_json, put_json, require, run_kit_task, sha256
from simulation import APPEARANCE, OBSTACLES, ROOM, RealRoomPatrol, motion_metrics

PACKAGE = Path("/package")
MODE = os.environ["PHASE9_MODE"]
ISAAC_VERSION = os.environ.get("PHASE9_ENGINE_VERSION", "5.0.0")
STAGE = PACKAGE / os.environ["PHASE9_STAGE"]


def audit_stage(stage, replay, assets):
    authored = assets["sha256"]
    for path, digest in authored.items():
        require(sha256(PACKAGE / path) == digest, f"Package digest changed: {path}")
    require(UsdGeom.GetStageMetersPerUnit(stage) == 1. and UsdGeom.GetStageUpAxis(stage) == "Z",
            "Expected metric Z-up stage")
    root = stage.GetPrimAtPath(ROBOT)
    require(root.HasAPI(UsdPhysics.ArticulationRootAPI), "Expected the original articulation")
    scene = UsdPhysics.Scene.Get(stage, SCENE)
    require(scene.GetPrim().GetAttribute("physxScene:enableGPUDynamics").Get() is False,
            "This route must use CPU physics")
    require(scene.GetPrim().GetAttribute("physxScene:timeStepsPerSecond").Get() == 120, "Expected 120 Hz")
    gravity = np.asarray(scene.GetGravityDirectionAttr().Get()) * scene.GetGravityMagnitudeAttr().Get()
    require(np.allclose(gravity, replay["gravity_m_s2"], rtol=1e-6, atol=1e-8), "Stage gravity mismatch")
    for path in (FLOOR, OBSTACLES):
        geom = UsdGeom.Mesh.Get(stage, path)
        api = UsdPhysics.CollisionAPI(geom.GetPrim())
        require(geom and geom.ComputeVisibility() == UsdGeom.Tokens.invisible and api.GetCollisionEnabledAttr().Get(),
                f"Hidden collision mesh invalid: {path}")
        require(geom.ComputeLocalToWorldTransform(Usd.TimeCode.Default()) == Gf.Matrix4d(1.),
                f"Collision frame changed: {path}")
    room = UsdGeom.Mesh.Get(stage, ROOM)
    require(room and not room.GetPrim().HasAPI(UsdPhysics.CollisionAPI), "Visual mesh is expected to have no collision")
    for relative in APPEARANCE:
        prim = stage.GetPrimAtPath(f"{ROBOT}/{relative}")
        require(prim and not prim.HasAPI(UsdPhysics.CollisionAPI), f"Invalid Burger appearance prim {relative}")
    return gravity.tolist()


def config_for_route(points):
    distance = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    return {"capture_size_px": [1920, 1080], "capture_rate_hz": 30,
            "local_lap_xy_m": points.tolist(), "distance_m": distance, "fps_physics": 120,
            "resolved_scene": STAGE.name, "capture_msaa_samples": 1, "mode": MODE,
            "resolution_units": "pixels", "route_usage_count": 1}


class LongPatrol(RealRoomPatrol):
    async def advance(self, command=(0., 0.), phase="hold", leg=-1, brake=False):
        speed_cap = self.case["linear_speed_caps_m_s"].get(str(leg))
        if speed_cap is not None and phase == "drive":
            command = (min(command[0], speed_cap), command[1])
        return await super().advance(command, phase, leg, brake)

    async def capture_state(self, frame):
        if self.mode == "record" and self.film is None:
            if "survey_shots" in self.config:
                from survey_film import SurveyFilm
                self.film = SurveyFilm(self.stage, self.config, self.output, self.config["survey_shots"])
            else:
                from film_camera import LongCamera
                self.film = LongCamera(self.stage, self.config, self.output, self.evidence.rows)
        await super().capture_state(frame)


async def execute(stage):
    started = time.monotonic()
    replay = get_json(PACKAGE / "replay.json")
    asset_record = get_json(PACKAGE / "package_receipt.json")
    gravity = audit_stage(stage, replay, asset_record)
    model = get_json(PACKAGE / "model.json")
    if MODE == "dry":
        model["controller"]["max_speed_m_s"] = .10
    route_record = get_json(PACKAGE / "route.json")
    points = np.array(route_record["waypoints_xy_m"])
    long_route = replay["scene"] == "castle"
    config = config_for_route(points)
    if MODE == "record" and not long_route and (PACKAGE / "survey_film.json").is_file():
        survey_film = get_json(PACKAGE / "survey_film.json")
        config.update(survey_shots=survey_film["shots"], capture_size_px=survey_film["shots"][0]["capture_resolution"],
                      capture_rate_hz=survey_film["shots"][0]["film_rate_hz"])
        # Match the low-speed engineering pair exactly for same-tick comparison.
        model["controller"]["max_speed_m_s"] = .10
    maximum = 240 if MODE == "dry" and long_route else 125 if long_route else 45
    case = {"id": f"{replay['scene']}_patrol", "kind": "route", "waypoints_xy_m": points.tolist(),
            "start_hold_s": 5. if long_route else 1., "stop_hold_s": 5. if long_route else 2.,
            "max_time_s": maximum, "drop_height_m": .009 if long_route else .003,
            "linear_speed_caps_m_s": {str(leg): .10 for leg in (10, 11, 12)} if long_route else {}}
    yaw_delta = points[-1] - points[-2]
    case["terminal_yaw_rad"] = math.atan2(yaw_delta[1], yaw_delta[0])
    guard = MapGuard(PACKAGE / "costmap.npz", model)
    plan_length, plan_net = audit_plan(guard, points)
    put_json(OUTPUT / "case_spec.json", {"mode": MODE, "case": case, "engine": f"Isaac Sim {ISAAC_VERSION}, PhysX CPU",
                                       "initial_pose": load_case_pose(case, replay, model),
                                       "assets": asset_record["sha256"], "controller": model["controller"]})
    put_json(OUTPUT / "film_config.json", config)
    patrol = LongPatrol(stage, replay, case, model, guard, OUTPUT, config, MODE)
    links = OUTPUT / "rigid_link_poses.jsonl"
    ledger = OUTPUT / "native_frames.jsonl"
    with links.open("x") as poses:
        patrol.raw_links = poses
        if MODE == "record":
            with ledger.open("x", buffering=1) as frames:
                patrol.frame_log = frames
                result = await patrol.run_real_room()
        else:
            result = await patrol.run_real_room()
    receipt = evidence_report(patrol, result, plan_length, plan_net, guard.state.copy(), asset_record["sha256"])
    motion = motion_metrics(patrol.evidence.rows, points[0], points[-1], guard) if result["path_length_m"] > .05 else {}
    drive_rows = [r for r in patrol.evidence.rows if r["phase"] == "drive"]
    xyz = np.array([[r["x_m"], r["y_m"], r["z_m"]] for r in patrol.evidence.rows])
    receipt.update({"mode": MODE, "scene": replay["scene"], "gravity_m_s2": gravity, "motion": motion,
                    "raw_rigid_link_poses_file": links.name, "raw_rigid_link_poses_sha256": sha256(links),
                    "trajectory_rate_hz": 120, "elapsed_wall_s": time.monotonic() - started,
                    "actual_xyz_length_m": float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()),
                    "actual_xy_path_while_driving_m": float(sum(np.linalg.norm(xyz[i, :2] - xyz[i - 1, :2])
                          for i, row in enumerate(patrol.evidence.rows) if i > 0 and row["phase"] == "drive")),
                    "planned_turns_over_25_deg": route_record["turns_over_25_deg"],
                    "planned_2m_spatial_tiles": route_record["spatial_tiles_2m"],
                    "rigid_link_and_visual_readback": {
                        "checked_ticks_n": patrol.checked_states, "max_rigid_translation_delta_m": patrol.max_position_error,
                        "max_rigid_rotation_delta_rad": patrol.max_rotation_error,
                        "max_visual_world_matrix_abs_delta": patrol.max_appearance_delta,
                        "max_visual_matrix_inheritance_abs_delta": patrol.max_appearance_inheritance_delta,
                        "max_relative_wheel_angle_delta_rad": patrol.max_angle_error}})
    receipt["criteria"].update({
        "continuous_minimum_clearance": min(r["map_swept_clearance_m"] for r in patrol.evidence.rows) >= guard.margin,
        "no_guard_stops": result["guard_stops_n"] == 0,
        "completed_all_waypoints": len(result["waypoints"]) == len(points) - 1,
        "forward_drive_samples": bool(drive_rows),
        "distance_gate": not long_route or receipt["actual_xy_path_while_driving_m"] > 10.0,
    })
    receipt["criteria"] = {key: bool(value) for key, value in receipt["criteria"].items()}
    receipt["status"] = "PASS" if all(receipt["criteria"].values()) else "FAIL"
    put_json(OUTPUT / "physics_validation.json", receipt)
    if MODE == "record":
        native = [json.loads(line) for line in ledger.open()]
        rows = patrol.evidence.rows
        max_error = max(abs(frame[key] - rows[frame["tick"]][key])
                        for frame in native for key in ("t_s", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"))
        expected_ticks = list(range(0, len(rows), patrol.frame_stride))
        require([frame["tick"] for frame in native] == expected_ticks and max_error == 0.
                and all(frame["phase"] == rows[frame["tick"]]["phase"] for frame in native),
                f"Native frame ledger lost solver alignment: {max_error}")
        put_json(OUTPUT / "capture_receipt.json", {
            "capture_resolution": config["capture_size_px"], "native_capture_fps": config["capture_rate_hz"],
            "renderer": f"Isaac Sim {ISAAC_VERSION} native Hydra RTX viewport LdrColor",
            "frame_ledger_file": ledger.name, "frame_ledger_sha256": sha256(ledger),
            "frame_count": len(native), "start_tick": native[0]["tick"], "end_tick": native[-1]["tick"],
            "frame_tick_stride": patrol.frame_stride, "max_frame_to_solver_pose_delta": max_error,
            "max_camera_matrix_delta": max(frame["render"]["view_matrix_max_abs_delta"] for frame in native),
            "room_mesh_blocks_robot_center_frames": sum(bool(frame["render"]["room_mesh_hits_before_robot_center_m"]) for frame in native),
            "trajectory_file": result["trajectory_file"], "trajectory_sha256": result["trajectory_sha256"],
            "physics_validation_sha256": sha256(OUTPUT / "physics_validation.json")})
    print(f"{replay['scene']} {MODE}: {receipt['status']}, {result['duration_s']:.3f} s, "
          f"{result['path_length_m']:.3f} m, stop {result['termination']}", flush=True)
    require(receipt["status"] == "PASS", f"PhysX route checks failed: {receipt['criteria']}")


async def run():
    context = omni.usd.get_context()
    opened, detail = await context.open_stage_async(str(STAGE))
    require(opened, detail)
    try:
        await execute(context.get_stage())
    finally:
        await context.close_stage_async()


run_kit_task(run, "phase9")
