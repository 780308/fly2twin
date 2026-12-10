"""Run the frozen, measured TUM collision world with the existing wheel controller."""
import json
import math
import time

import numpy as np
import omni.physx
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from patrol import PatrolRun, audit_plan, evidence_report
from controller import wrap
from robot import BASE, ROBOT, SCENE, WHEELS
from safety import MapGuard
from scene import FLOOR, load_case_pose
from scene_common import get_json, put_json, require, sha256

ROOM = "/World/RealRoom/Surface"
OBSTACLES = "/World/Collision/MeasuredObstacles"
LINKS = ("Base", *WHEELS, "Support0")
APPEARANCE = {
    "Base/Appearance/Chassis": "Base",
    "Base/Appearance/Lidar": "Base",
    "LeftWheel/Appearance/Tire": "LeftWheel",
    "RightWheel/Appearance/Tire": "RightWheel",
    "Support0/Appearance/Ball": "Support0",
}
ORIGINAL_PHYSICS = {
    "model.json": "272d506117870acef1474aaa17054cf54b89bbd27d5ecc90a7e052cb3892105d",
    "costmap.npz": "b11ec2a25138495e9e860c2d80d47373a48dc750dd560d4baff62ffee17d928d",
    "dynamic_scene.usdc": "362a1f886080ad35988d22055e91bb0e89c1155599a03e2beda2f4b5f9cd1b50",
    "burger_dynamics.usda": "929e0180f277ca0950b03cad22796fbb888065157166cf93825e5430b1f732bc",
    "replay.json": "e969b38a977d8ed6f3974edf652f288675b8011b1ad96680d0dec03b59ed26cb",
}
POSE_KEYS = ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")


def gf_quat(pose):
    return Gf.Quatd(float(pose[6]), Gf.Vec3d(*pose[3:6])).GetNormalized()


def matrix_for_pose(pose):
    return Gf.Matrix4d(1).SetRotate(gf_quat(pose)).SetTranslateOnly(Gf.Vec3d(*pose[:3]))


def world(stage, path):
    return UsdGeom.Xformable.Get(stage, path).ComputeLocalToWorldTransform(Usd.TimeCode.Default())


def encoded_row(handle, row):
    handle.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def stage_and_input_audit(stage, package):
    all_hashes = {str(path.relative_to(package)): sha256(path) for path in sorted(package.rglob("*")) if path.is_file()}
    require(all(all_hashes.get(path) == digest for path, digest in ORIGINAL_PHYSICS.items()),
            "Phase VI collision USD, model, map or replay digest changed")
    require(UsdGeom.GetStageMetersPerUnit(stage) == 1. and UsdGeom.GetStageUpAxis(stage) == "Z",
            "Stage must preserve metric Z-up coordinates")
    root = stage.GetPrimAtPath(ROBOT)
    require(root.HasAPI(UsdPhysics.ArticulationRootAPI), "Expected the original Phase VI articulation")
    scene = UsdPhysics.Scene.Get(stage, SCENE)
    require(scene.GetPrim().GetAttribute("physxScene:enableGPUDynamics").Get() is False,
            "The original physics scene must run CPU dynamics")
    require(scene.GetPrim().GetAttribute("physxScene:timeStepsPerSecond").Get() == 120,
            "The original physics scene must solve at 120 Hz")
    gravity = np.asarray(scene.GetGravityDirectionAttr().Get()) * scene.GetGravityMagnitudeAttr().Get()
    replay = get_json(package / "replay.json")
    require(np.allclose(gravity, replay["gravity_m_s2"], rtol=1e-6, atol=1e-8), "Stage gravity changed")
    for path in (FLOOR, OBSTACLES):
        geom = UsdGeom.Mesh.Get(stage, path)
        api = UsdPhysics.CollisionAPI(geom.GetPrim())
        require(geom and geom.ComputeVisibility() == UsdGeom.Tokens.invisible and api.GetCollisionEnabledAttr().Get(),
                f"Measured geometry must be enabled for collision and hidden from display: {path}")
        require(world(stage, path) == Gf.Matrix4d(1.), f"Collision geometry frame changed: {path}")
    room = UsdGeom.Mesh.Get(stage, ROOM)
    require(room and room.ComputeVisibility() == UsdGeom.Tokens.inherited and world(stage, ROOM) == Gf.Matrix4d(1.) and
            not room.GetPrim().HasAPI(UsdPhysics.CollisionAPI), "The room mesh must be visible in the map frame")
    for appearance, owner in APPEARANCE.items():
        mesh = UsdGeom.Gprim.Get(stage, f"{ROBOT}/{appearance}")
        require(mesh and mesh.ComputeVisibility() == UsdGeom.Tokens.inherited and
                str(mesh.GetPath().GetParentPath().GetParentPath()) == f"{ROBOT}/{owner}" and
                not mesh.GetPrim().HasAPI(UsdPhysics.CollisionAPI), f"Unexpected robot mesh at {appearance}")
    return all_hashes, replay, gravity.tolist()


class RealRoomPatrol(PatrolRun):
    def __init__(self, stage, plan, case, model, guard, output, config, mode):
        self.mode = mode
        self.raw_links = None
        self.views = None
        self.rigid_poses = None
        self.film = None
        self.frame_index = 0
        self.max_position_error = 0.
        self.max_rotation_error = 0.
        self.max_angle_error = 0.
        self.max_appearance_delta = 0.
        self.max_appearance_inheritance_delta = 0.
        self.checked_states = 0
        self.config = config
        rate = config["capture_rate_hz"] if mode == "record" else 15
        require(isinstance(rate, int) and 0 < rate <= 30 and 120 % rate == 0,
                "Capture rate must be an integer factor of 120 Hz")
        super().__init__(stage, plan, case, model, guard, output, self.capture_state, 120 // rate)

    def observe(self, phase, leg, wheels, contact):
        super().observe(phase, leg, wheels, contact)
        if self.views is None:
            self.views = {"Base": self.base, **{
                link: self.sim_view.create_rigid_body_view(f"{ROBOT}/{link}") for link in LINKS if link != "Base"
            }}
            require(all(view.count == 1 for view in self.views.values()), "Expected one rigid body per link")
        self.rigid_poses = {
            link: self.views[link].get_transforms()[0].astype(float).tolist() for link in LINKS
        }
        encoded_row(self.raw_links, {"tick": self.tick, "t_s": self.tick * self.dt, "links_xyzw": self.rigid_poses})

    def visible_poses(self):
        usd_bodies = {}
        for link, rigid in self.rigid_poses.items():
            m = world(self.stage, f"{ROBOT}/{link}")
            translation = np.asarray(m.ExtractTranslation())
            q = m.ExtractRotationQuat().GetNormalized()
            expected = gf_quat(rigid)
            delta = expected.GetInverse() * q
            error = 2. * math.atan2(delta.GetImaginary().GetLength(), abs(delta.GetReal()))
            self.max_position_error = max(self.max_position_error, float(np.linalg.norm(translation - rigid[:3])))
            self.max_rotation_error = max(self.max_rotation_error, error)
            usd_bodies[link] = [*translation.tolist(), *list(q.GetImaginary()), q.GetReal()]
        root_q = gf_quat(self.rigid_poses["Base"])
        sampled_angles = {}
        for index, wheel in enumerate(WHEELS):
            relative = root_q.GetInverse() * gf_quat(self.rigid_poses[wheel])
            angle = wrap(2. * math.atan2(relative.GetImaginary()[1], relative.GetReal()))
            sampled_angles[wheel] = angle
            self.max_angle_error = max(self.max_angle_error, abs(wrap(angle - self.state["wheel_angle"][index])))
        appearance_world = {}
        for mesh, link in APPEARANCE.items():
            path = f"{ROBOT}/{mesh}"
            actual = world(self.stage, path)
            m_local = UsdGeom.Xformable.Get(self.stage, path).GetLocalTransformation()
            parent = UsdGeom.Xformable.Get(self.stage, f"{ROBOT}/{mesh.rsplit('/', 1)[0]}").GetLocalTransformation()
            expected = m_local * parent * matrix_for_pose(self.rigid_poses[link])
            self.max_appearance_delta = max(self.max_appearance_delta,
                                           float(np.max(np.abs(np.asarray(actual) - np.asarray(expected)))))
            from_usd_body = m_local * parent * world(self.stage, f"{ROBOT}/{link}")
            self.max_appearance_inheritance_delta = max(
                self.max_appearance_inheritance_delta,
                float(np.max(np.abs(np.asarray(actual) - np.asarray(from_usd_body)))))
            appearance_world[mesh] = np.asarray(actual).tolist()
        self.checked_states += 1
        require(self.max_position_error < 3e-5 and self.max_rotation_error < 1e-3 and
                self.max_appearance_delta < 1e-3 and self.max_angle_error < 1e-3 and
                self.max_appearance_inheritance_delta < 1e-11,
                f"Wheel or rigid USD transform mismatch, tick {self.tick}: "
                f"position {self.max_position_error}, orientation {self.max_rotation_error}, "
                f"visual {self.max_appearance_delta}, wheel angle {self.max_angle_error}")
        return usd_bodies, appearance_world, sampled_angles

    async def capture_state(self, frame):
        usd_bodies, appearance_world, sampled_angles = self.visible_poses()
        if self.mode != "record":
            return
        if self.film is None:
            from camera import FilmCamera
            self.film = FilmCamera(self.stage, self.config, self.output)
        render = await self.film.capture_at(frame, self.frame_index)
        row = {
            "index": self.frame_index,
            "tick": frame.tick,
            "t_s": frame.t_s,
            "phase": frame.phase,
            "segment": self.evidence.rows[-1]["segment"],
            **dict(zip(POSE_KEYS, frame.state["pose"].tolist())),
            "wheel_angle_rad": frame.state["wheel_angle"].tolist(),
            "wheel_velocity_rad_s": frame.state["wheel_rate"].tolist(),
            "wheel_angles_from_relative_link_rotation_rad": sampled_angles,
            "rigid_physx_xyzw": self.rigid_poses,
            "rigid_live_usd_xyzw": usd_bodies,
            "appearance_live_usd_world_matrices": appearance_world,
            "render": render,
        }
        encoded_row(self.frame_log, row)
        self.frame_index += 1
        if self.frame_index == 1 or self.frame_index % 90 == 0:
            print(f"Recorded {self.frame_index} native frames (tick {frame.tick}, {frame.phase})", flush=True)

    async def run_real_room(self):
        try:
            self.install()
            await self.frame("settle", force=True)
            await self.hold_live(self.case["start_hold_s"], "settle")
            self.longest_still_n = 0
            await self.follow_live()
            self.stop_limit += round((self.case["stop_hold_s"] + 1.) / self.dt)
            await self.hold_live(self.case["stop_hold_s"], "brake", brake=True)
            self.note("final_stop", termination=self.terminated)
        finally:
            self.subscriber = None
            self.views = None
            self.base = self.drive = self.sim_view = None
            omni.physx.get_physx_interface().reset_simulation()
            self.sim.detach_stage()
            if self.film:
                self.film.close()
        return self.receipt("route")


def motion_metrics(rows, target_start, target_end, guard):
    rows_by_phase = {phase: [r for r in rows if r["phase"] == phase] for phase in ("settle", "turn", "drive", "brake")}
    drive = rows_by_phase["drive"]
    held = rows_by_phase["settle"][-max(1, round(.5 * 120)):]
    brake = rows_by_phase["brake"][-max(1, round(.5 * 120)):]
    pose = np.array([[row[key] for key in ("x_m", "y_m", "z_m")] for row in rows])
    run_progress = np.r_[0., np.linalg.norm(np.diff(pose[:, :2], axis=0), axis=1).cumsum()]
    windows = []
    for begin in range(0, len(rows), 120 * 5):
        end = min(len(rows) - 1, begin + 120 * 5)
        windows.append({"begin_t_s": rows[begin]["t_s"], "end_t_s": rows[end]["t_s"],
                        "path_progress_m": float(run_progress[end] - run_progress[begin])})
    return {
        "ticks_total": len(rows),
        "ticks_by_phase": {phase: len(values) for phase, values in rows_by_phase.items()},
        "path_progress_by_5_s_window": windows,
        "xy_swept_bounds_m": [pose[:, :2].min(axis=0).tolist(), pose[:, :2].max(axis=0).tolist()],
        "base_z_range_m": [float(pose[:, 2].min()), float(pose[:, 2].max())],
        "observed_initial_gravity_drop_m": float(pose[0, 2] - np.median([r["z_m"] for r in held])),
        "start_xy_error_m": float(np.linalg.norm(pose[0, :2] - target_start)),
        "finish_xy_error_m": float(np.linalg.norm(pose[-1, :2] - target_end)),
        "start_hold_peak_speed_m_s": max(r["speed_m_s"] for r in held),
        "end_hold_peak_speed_m_s": max(r["speed_m_s"] for r in brake),
        "end_hold_peak_yaw_rate_rad_s": max(abs(r["wz_rad_s"]) for r in brake),
        "drive_forward_peak_m_s": max(r["forward_m_s"] for r in drive),
        "turn_yaw_accumulated_rad": sum(abs(wrap(r1["yaw_rad"] - r0["yaw_rad"]))
                                        for r0, r1 in zip(rows, rows[1:]) if r1["phase"] == "turn"),
        "positive_margin_m": min(r["map_swept_clearance_m"] for r in rows) - guard.margin,
    }


async def execute(stage, package, config, mode, output):
    started = time.monotonic()
    asset_hashes, experiment, gravity = stage_and_input_audit(stage, package)
    model = get_json(package / "model.json")
    guard = MapGuard(package / "costmap.npz", model)
    laps = 1 if mode == "short" else config["laps"]
    lap = config["local_lap_xy_m"]
    points = [lap[0], *(lap[1:] * laps)]
    case = {"id": "tum_local_patrol", "kind": "route", "waypoints_xy_m": points,
            "start_hold_s": .65 if mode == "short" else config["start_hold_s"],
            "stop_hold_s": 1. if mode == "short" else config["stop_hold_s"],
            "max_time_s": 90, "terminal_yaw_rad": math.atan2(lap[1][1] - lap[0][1], lap[1][0] - lap[0][0])}
    planned_length, planned_clearance = audit_plan(guard, np.asarray(points))
    put_json(output / "case_spec.json", {"case": case, "laps": laps, "initial_position_and_yaw": load_case_pose(case, experiment, model),
                                      "stage_assets_sha256": asset_hashes})
    patrol = RealRoomPatrol(stage, experiment, case, model, guard, output, config, mode)
    links = output / "rigid_link_poses.jsonl"
    frame_log = output / "native_frames.jsonl"
    with links.open("x") as raw_links:
        patrol.raw_links = raw_links
        if mode == "record":
            with frame_log.open("x", buffering=1) as raw_frames:
                patrol.frame_log = raw_frames
                result = await patrol.run_real_room()
        else:
            result = await patrol.run_real_room()

    receipt = evidence_report(patrol, result, planned_length, planned_clearance, guard.state.copy(), asset_hashes)
    receipt["gravity_m_s2"] = gravity
    receipt["mode"] = mode
    receipt["laps"] = laps
    receipt["trajectory_rate_hz"] = 120
    receipt["raw_rigid_link_poses_file"] = links.name
    receipt["raw_rigid_link_poses_sha256"] = sha256(links)
    receipt["rigid_link_and_visual_readback"] = {
        "checked_ticks_n": patrol.checked_states,
        "max_rigid_translation_delta_m": patrol.max_position_error,
        "max_rigid_rotation_delta_rad": patrol.max_rotation_error,
        "max_visual_world_matrix_abs_delta": patrol.max_appearance_delta,
        "max_visual_matrix_inheritance_abs_delta": patrol.max_appearance_inheritance_delta,
        "max_relative_wheel_angle_delta_rad": patrol.max_angle_error,
    }
    rows = patrol.evidence.rows
    motion = motion_metrics(rows, points[0], points[-1], guard)
    receipt["motion"] = motion
    receipt["criteria"].update({
        "completes_turns": motion["turn_yaw_accumulated_rad"] > math.pi,
        "forward_motion": motion["drive_forward_peak_m_s"] > .04,
        "positive_swept_clearance_margin": motion["positive_margin_m"] >= 0,
        "settled_before_driving": motion["start_hold_peak_speed_m_s"] < model["controller"]["stopped_speed_m_s"],
        "settled_at_end": motion["end_hold_peak_speed_m_s"] < model["controller"]["stopped_speed_m_s"] and
                          motion["end_hold_peak_yaw_rate_rad_s"] < model["controller"]["stopped_yaw_rate_rad_s"],
        "gravity_settling": motion["observed_initial_gravity_drop_m"] > .001,
    })
    receipt["criteria"] = {key: bool(value) for key, value in receipt["criteria"].items()}
    receipt["status"] = "PASS" if all(receipt["criteria"].values()) else "FAIL"
    receipt["elapsed_wall_s"] = time.monotonic() - started
    put_json(output / "physics_validation.json", receipt)
    if mode == "record":
        native = [json.loads(line) for line in frame_log.open()]
        fields = (*POSE_KEYS, "t_s")
        max_error = max(abs(frame[key] - rows[frame["tick"]][key]) for frame in native for key in fields)
        expected_ticks = list(range(0, len(rows), patrol.frame_stride))
        require([frame["tick"] for frame in native] == expected_ticks and max_error == 0.,
                f"Native frames diverged from the solver tick schedule: {max_error}")
        require(all(frame["phase"] == rows[frame["tick"]]["phase"] for frame in native),
                "A native frame disagreed with the solver phase")
        put_json(output / "capture_receipt.json", {
            "capture_resolution": config["capture_size_px"], "native_capture_fps": config["capture_rate_hz"],
            "renderer": "Isaac Sim 5.0.0 native Hydra RTX viewport LdrColor",
            "frame_ledger_file": frame_log.name, "frame_ledger_sha256": sha256(frame_log),
            "frame_count": len(native), "start_tick": native[0]["tick"], "end_tick": native[-1]["tick"],
            "frame_tick_stride": patrol.frame_stride, "max_frame_to_solver_pose_delta": max_error,
            "max_camera_matrix_delta": max(frame["render"]["view_matrix_max_abs_delta"] for frame in native),
            "room_mesh_blocks_robot_center_frames": sum(bool(frame["render"]["room_mesh_hits_before_robot_center_m"]) for frame in native),
            "shots": {shot["name"]: sum(frame["render"]["shot"] == shot["name"] for frame in native)
                      for shot in config["shots"]},
            "trajectory_file": result["trajectory_file"], "trajectory_sha256": result["trajectory_sha256"],
            "physics_validation_sha256": sha256(output / "physics_validation.json"),
        })
    require(receipt["status"] == "PASS",
            f"Patrol validation failed: {receipt['criteria']}, reason {result['termination']}")
    print(f"TUM patrol {mode}: {receipt['status']}, {result['duration_s']:.3f} s, {result['path_length_m']:.3f} m", flush=True)
