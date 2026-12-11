"""Render live CPU PhysX motion through the TUM Gaussian stage in Isaac Sim 6."""

import asyncio
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

import omni.usd
from omni.kit.viewport.utility import create_viewport_window
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

sys.path[:0] = ["/scripts/phase8/film", "/scripts/phase7", "/scripts/phase7/video", "/scripts/phase7/patrol",
                "/scripts/phase6/dynamics"]
from camera import lights, subject_projection, Surface, visibility
from patrol import audit_plan, evidence_report
from robot import ROBOT
from safety import MapGuard
from scene_common import OUTPUT, get_json, put_json, require, run_kit_task, sha256
from simulation import POSE_KEYS, RealRoomPatrol, motion_metrics
from viewport import capture_file


PACKAGE = Path("/package")
STAGE = PACKAGE / "tum_gaussian_patrol.usda"
GAUSSIAN = "/World/Visual/PhaseIXGaussian"
CAMERA = "/World/PhaseVIIIPresentation/TUMSurveyCamera"
ROOM = "/World/RealRoom/Surface"


class SurveyCamera:
    def __init__(self, stage, output, selected):
        self.stage = stage
        self.width, self.height = selected["capture_resolution"]
        self.output = output
        self.frames_path = output / "frames"
        self.frames_path.mkdir()
        self.frame_id = selected["survey_frame"]
        self.focal = selected["focal_mm_at_36mm_aperture"]
        self.view_world = np.asarray(selected["pose_camera_to_world_optical"])
        self.eye = self.view_world[:3, 3]
        self.surface = Surface(stage)
        stage.SetEditTarget(stage.GetSessionLayer())
        UsdGeom.Xform.Define(stage, "/World/PhaseVIIIPresentation")
        lights(stage)
        camera = UsdGeom.Camera.Define(stage, CAMERA)
        camera.CreateHorizontalApertureAttr(36.)
        camera.CreateVerticalApertureAttr(36. * self.height / self.width)
        camera.CreateFocalLengthAttr(self.focal)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.015, 30.))
        usd_camera_world = self.view_world @ np.diag([1., -1., -1., 1.])
        camera.AddTransformOp().Set(Gf.Matrix4d(*usd_camera_world.T.ravel()))
        self.expected = np.asarray(camera.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse())
        self.viewport = create_viewport_window("TUM Gaussian patrol", width=self.width, height=self.height,
                                               camera_path=Sdf.Path(CAMERA))
        require(self.viewport, "Could not create native Gaussian viewport")
        self.api = self.viewport.viewport_api
        self.api.resolution = (self.width, self.height)
        print(f"Native camera {self.frame_id:03d}, viewport {self.width}x{self.height}", flush=True)

    async def read(self, path, wait):
        require(self.api.camera_path == Sdf.Path(CAMERA), "Active viewport camera changed")
        if os.environ.get("PHASE9_T2_DIRECT_CAPTURE") != "1":
            await asyncio.wait_for(self.api.wait_for_rendered_frames(wait), timeout=75.)
        return await capture_file(self.api, path, self.width, self.height, self.expected)

    async def check_gaussians_visible(self, main):
        off = self.output / "native_gaussians_hidden.png"
        on = self.output / "native_gaussians_visible.png"
        visibility(self.stage, GAUSSIAN, False)
        await self.read(off, 6)
        visibility(self.stage, GAUSSIAN, True)
        await self.read(on, 6)
        with Image.open(off) as image:
            hidden = np.asarray(image.convert("RGB"), dtype=float)
        with Image.open(on) as image:
            visible = np.asarray(image.convert("RGB"), dtype=float)
        with Image.open(main) as image:
            frame = np.asarray(image.convert("RGB"), dtype=float)
        delta = abs(visible-hidden)
        active = (delta.max(axis=2) > 12).mean()
        require(active >= .15 and np.mean(abs(frame-visible)) < 14.,
                f"Native A/B did not show the Gaussian in the motion frame: visible fraction={active:.4f}")
        print(f"Native Gaussian visibility control pixel fraction: {active:.4f}", flush=True)
        put_json(self.output / "native_visibility_receipt.json", {
            "gaussian_prim": GAUSSIAN, "pose_tick": 0, "camera_survey_frame": self.frame_id,
            "tsdf_hidden_for_both": True, "pixels_differing_by_over_12_levels_fraction": float(active),
            "mean_absolute_rgb_change_8bit": float(delta.mean()),
            "motion_frame_mean_delta_to_gaussian_visible_8bit": float(np.mean(abs(frame-visible))),
            "sha256": {path.name: sha256(path) for path in (off, on, main)}
        })

    async def capture_at(self, frame, index):
        path = self.frames_path / f"{index:06}.png"
        if index == 0:
            print("Waiting for first Gaussian viewport image", flush=True)
        render_frame, view, projection, delta, retries = await self.read(path, 10 if index == 0 else 1)
        if index == 0:
            await self.check_gaussians_visible(path)
        look = frame.state["pose"][:3]
        receipt = {
            "file": str(path.relative_to(self.output)), "sha256": sha256(path),
            "camera_prim": CAMERA, "survey_frame_id": self.frame_id,
            "render_product": str(self.api.render_product_path), "hydra_frame_number": render_frame,
            "hydra_view_matrix": np.asarray(view).reshape(4, 4).tolist(),
            "hydra_projection_matrix": np.asarray(projection).reshape(4, 4).tolist(),
            "view_matrix_max_abs_delta": delta, "discarded_stale_captures": retries,
            "eye_xyz_m": self.eye.tolist(), "focal_mm": self.focal,
            "shot": "survey_camera", "shot_cut": index == 0,
            "room_mesh_hits_before_robot_center_m": self.surface.intersections(self.eye, look + [0., 0., .095])
        }
        receipt["robot_center_ndc"] = subject_projection(receipt, look)
        return receipt

    def close(self):
        self.viewport.destroy()


class GaussianPatrol(RealRoomPatrol):
    async def capture_state(self, frame):
        if self.film is None:
            self.film = SurveyCamera(self.stage, self.output, self.config["survey_camera"])
        await super().capture_state(frame)


async def film():
    context = omni.usd.get_context()
    opened, detail = await context.open_stage_async(str(STAGE))
    require(opened, detail)
    stage = context.get_stage()
    try:
        asset = get_json(PACKAGE / "package_receipt.json")
        for name, expected in asset["sha256"].items():
            require(sha256(PACKAGE / name) == expected, f"Input package hash differs for {name}")
        require(UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1., "Stage units changed")
        require(UsdGeom.Imageable.Get(stage, ROOM).ComputeVisibility() == UsdGeom.Tokens.invisible, "T0 TSDF visible")
        primitive = stage.GetPrimAtPath(GAUSSIAN)
        require(primitive.GetTypeName() == "ParticleField3DGaussianSplat" and
                primitive.GetAttribute("radiance:sphericalHarmonicsDegree").Get() == 3, "Native SH3 prim unavailable")
        robot = stage.GetPrimAtPath(ROBOT)
        require(robot.HasAPI(UsdPhysics.ArticulationRootAPI), "Base is not a wheel-driven articulation")
        spec = get_json(Path("/inputs/case_spec.json"))
        model = get_json(PACKAGE / "model.json")
        model["controller"] = spec["controller"]
        replay = get_json(PACKAGE / "replay.json")
        case = spec["case"]
        path = np.asarray(case["waypoints_xy_m"])
        print(f"Strict TUM route accepted with {len(path)} waypoints", flush=True)
        camera = get_json(Path("/camera/selected_camera.json"))
        if os.environ.get("PHASE9_T2_HALF_RESOLUTION") == "1":
            camera["capture_resolution"] = [value // 2 for value in camera["capture_resolution"]]
            camera["film_rate_hz"] = 12
        guard = MapGuard(PACKAGE / "costmap.npz", model)
        plan_length, plan_clearance = audit_plan(guard, path)
        config = {
            "captures": ["survey_camera"], "capture_size_px": camera["capture_resolution"], "survey_camera": camera,
            "capture_rate_hz": camera["film_rate_hz"], "fps_physics": 120, "mode": "record",
        }
        put_json(OUTPUT / "film_config.json", config)
        put_json(OUTPUT / "case_spec.json", dict(spec, engine="Isaac Sim 6.0.0 CPU PhysX"))
        patrol = GaussianPatrol(stage, replay, case, model, guard, OUTPUT, config, "record")
        links = OUTPUT / "rigid_link_poses.jsonl"
        frame_log = OUTPUT / "native_frames.jsonl"
        with links.open("x") as raw_links, frame_log.open("x", buffering=1) as raw_frames:
            patrol.raw_links = raw_links
            patrol.frame_log = raw_frames
            result = await patrol.run_real_room()
        receipt = evidence_report(patrol, result, plan_length, plan_clearance, guard.state.copy(), asset["sha256"])
        rows = patrol.evidence.rows
        motion = motion_metrics(rows, path[0], path[-1], guard)
        receipt.update({"engine": "Isaac Sim 6.0.0 PhysX CPU", "motion": motion, "trajectory_rate_hz": 120,
                        "raw_rigid_link_poses_file": links.name, "raw_rigid_link_poses_sha256": sha256(links)})
        receipt["criteria"].update({
            "continuous_minimum_clearance": min(r["map_swept_clearance_m"] for r in rows) >= guard.margin,
            "no_guard_stops": result["guard_stops_n"] == 0,
            "completed_all_waypoints": len(result["waypoints"]) == len(path)-1,
            "terminal_position_within_25mm": motion["finish_xy_error_m"] <= .025,
            "terminal_stop_under_limits": motion["end_hold_peak_speed_m_s"] < .02 and motion["end_hold_peak_yaw_rate_rad_s"] < .08,
            "min_settled_support_fraction": result["supported_after_settling_samples_n"] /
                                            result["after_settling_samples_n"] >= .975,
        })
        receipt["criteria"] = {key: bool(value) for key, value in receipt["criteria"].items()}
        receipt["status"] = "PASS" if all(receipt["criteria"].values()) else "FAIL"
        put_json(OUTPUT / "physics_validation.json", receipt)
        native = [json.loads(line) for line in frame_log.open()]
        keys = (*POSE_KEYS, "t_s")
        max_error = max(abs(frame[key] - rows[frame["tick"]][key]) for frame in native for key in keys)
        expected_ticks = list(range(0, len(rows), patrol.frame_stride))
        require([frame["tick"] for frame in native] == expected_ticks and max_error == 0.,
                "Capture frame alignment lost lock to live solver")
        put_json(OUTPUT / "capture_receipt.json", {
            "renderer": "Isaac Sim 6.0.0 native Hydra RTX viewport LdrColor and ParticleField3DGaussianSplat SH3",
            "frame_count": len(native), "capture_resolution": config["capture_size_px"],
            "native_capture_fps": config["capture_rate_hz"], "start_tick": native[0]["tick"], "end_tick": native[-1]["tick"],
            "frame_tick_stride": patrol.frame_stride, "max_frame_to_solver_pose_delta": max_error,
            "max_camera_matrix_delta": max(frame["render"]["view_matrix_max_abs_delta"] for frame in native),
            "frame_ledger_file": frame_log.name, "frame_ledger_sha256": sha256(frame_log),
            "trajectory_file": result["trajectory_file"], "trajectory_sha256": result["trajectory_sha256"],
            "physics_validation_sha256": sha256(OUTPUT / "physics_validation.json"),
            "native_visibility_sha256": sha256(OUTPUT / "native_visibility_receipt.json"),
        })
        require(receipt["status"] == "PASS", f"Native Isaac6 physics validation failed: {receipt['criteria']}")
    finally:
        await context.close_stage_async()


run_kit_task(film, "gaussian_native")
