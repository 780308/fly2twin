"""Record the frozen live TUM solve directly from Isaac Sim 5 Hydra LdrColor."""
import asyncio
import json
import math
import os
from pathlib import Path
import sys
import time

import carb
import numpy as np
import omni.usd
from omni.kit.viewport.utility import create_viewport_window, get_active_viewport
from PIL import Image
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdRender

SCRIPTS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SCRIPTS / domain) for domain in ("phase8/film", "phase7", "phase7/patrol", "phase7/video")]
from patrol import audit_plan, evidence_report
from camera import lights, visibility
from robot import ROBOT, SCENE
from safety import MapGuard
from scene import FLOOR, load_case_pose
from scene_common import OUTPUT, get_json, put_json, require, run_kit_task, sha256
from simulation import APPEARANCE, OBSTACLES, ROOM, RealRoomPatrol, motion_metrics
from viewport import capture_file, set_camera

PACKAGE = Path("/package")
CONFIG = Path("/film")
MODE = os.environ["PHASE10_FILM_MODE"]
FILM_ONLY = MODE in ("record-only", "production")
STAGE = PACKAGE / os.environ["PHASE10_STAGE"]
ARM = os.environ["PHASE10_ARM"]
ISAAC_VERSION = os.environ.get("PHASE10_ISAAC_VERSION", "5.0.0")
PARTICLE_FIELD = "/World/TUMParticleField"
PARTICLE_WARMUP_SECONDS = float(os.environ.get("PHASE10_PARTICLE_WARMUP_S", "16"))
SIZE = (1920, 1080)
CAMERA = "/World/PhaseXFilm/Camera"
SETTINGS = {
    "/rtx/post/aa/op": 4,
    "/rtx-transient/dlssg/enabled": False,
    "/rtx/pathtracing/dlss/enabled": False,
    "/rtx/pathtracing/dynamicResolution/ratio": 1.,
    "/rtx/post/dlss/manualScaling": 1.,
    "/rtx/post/motionblur/enabled": False,
    "/rtx/indirectDiffuse/enabled": False,
    "/rtx/reflections/enabled": False,
    "/rtx/translucency/enabled": ISAAC_VERSION == "6.0.0",
    "/rtx/ambientOcclusion/enabled": False,
    "/app/viewport/defaults/resolutionScale": 1.,
}
if MODE != "pilot" and ISAAC_VERSION == "5.0.0":
    SETTINGS.update({"/rtx/post/histogram/enabled": False, "/rtx/post/tonemap/op": 6})
POSTPROCESS_READBACK = (
    "/rtx/post/tonemap/exposure", "/rtx/post/tonemap/filmIso", "/rtx/post/tonemap/fNumber",
    "/rtx/post/tonemap/cameraExposure", "/rtx/post/histogram/enabled",
    "/rtx/directLighting/sampledLighting/samplesPerPixel", "/rtx/pathtracing/spp",
    "/rtx/pathtracing/totalSpp",
)
WARMUP = 20
PILOT_FRAMES = 150
SHORT_TAKE = MODE in ("pilot", "preview")
RENDERER = f"Isaac Sim {ISAAC_VERSION} native Hydra RTX viewport LdrColor"
LIGHT_PRESET = "historical" if MODE == "pilot" and ISAAC_VERSION == "5.0.0" else "tum_route"
LIGHTS = {
    "historical": {
        "SoftKey": ([2.35, -1.65, 2.40], [1.18, -.72, .07], 6400.),
        "SoftFill": ([.26, -.36, 1.24], [1.18, -.86, .09], 3300.),
    },
    "tum_route": {
        "SoftKey": ([-1.64, -1.31, 1.70], [-1.025, -.65, .075], 4200.),
        "SoftFill": ([-.24, .02, .92], [-1.025, -.65, .075], 1300.),
    },
}


def aim_lights(stage, preset):
    for name, (eye, target, intensity) in LIGHTS[preset].items():
        path = f"/World/PhaseVIIIPresentation/{name}"
        ops = UsdGeom.Xformable.Get(stage, path).GetOrderedXformOps()
        require(len(ops) == 1, f"Unexpected neutral rig for {path}")
        set_camera(ops[0], eye, target)
        UsdLux.RectLight.Get(stage, path).GetIntensityAttr().Set(intensity)



def audit_stage(stage, replay, assets):
    for path, digest in assets["sha256"].items():
        require(sha256(PACKAGE / path) == digest, f"Package digest changed: {path}")
    require(UsdGeom.GetStageMetersPerUnit(stage) == 1. and UsdGeom.GetStageUpAxis(stage) == "Z",
            "Expected metric Z-up stage")
    require(stage.GetPrimAtPath(ROBOT).HasAPI(UsdPhysics.ArticulationRootAPI), "Expected frozen articulation")
    scene = UsdPhysics.Scene.Get(stage, SCENE)
    require(scene.GetPrim().GetAttribute("physxScene:enableGPUDynamics").Get() is False, "Expected CPU dynamics")
    require(scene.GetPrim().GetAttribute("physxScene:timeStepsPerSecond").Get() == 120, "Expected 120 Hz PhysX")
    gravity = np.asarray(scene.GetGravityDirectionAttr().Get()) * scene.GetGravityMagnitudeAttr().Get()
    require(np.allclose(gravity, replay["gravity_m_s2"], rtol=1e-6, atol=1e-8), "Stage gravity mismatch")
    for path in (FLOOR, OBSTACLES):
        geom = UsdGeom.Mesh.Get(stage, path)
        api = UsdPhysics.CollisionAPI(geom.GetPrim())
        require(geom and geom.ComputeVisibility() == UsdGeom.Tokens.invisible and api.GetCollisionEnabledAttr().Get(),
                f"Hidden measured collider is invalid: {path}")
        require(geom.ComputeLocalToWorldTransform(Usd.TimeCode.Default()) == Gf.Matrix4d(1.), f"Collider frame changed: {path}")
    room = UsdGeom.Mesh.Get(stage, ROOM)
    field = stage.GetPrimAtPath(PARTICLE_FIELD)
    expected_room_visibility = UsdGeom.Tokens.invisible if field else UsdGeom.Tokens.inherited
    require(room and room.ComputeVisibility() == expected_room_visibility
            and not room.GetPrim().HasAPI(UsdPhysics.CollisionAPI), "Incorrect room mesh visibility or collision")
    particle_counts = []
    if field:
        require(ISAAC_VERSION == "6.0.0", "The full particle field uses the Isaac Sim 6 capture entry")
        require(UsdGeom.Imageable(field).ComputeVisibility() == UsdGeom.Tokens.inherited,
                "The complete particle field was hidden on stage load")
        declared = assets["prims"]
        require(len(declared) == len(assets["particles_per_prim"]) and declared, "Missing particle manifest")
        require({str(p.GetPath()) for p in field.GetChildren()} == set(declared), "Unexpected field composition")
        for name, count in zip(declared, assets["particles_per_prim"]):
            prim = stage.GetPrimAtPath(name)
            require(prim.GetTypeName() == "ParticleField3DGaussianSplat"
                    and int(prim.GetAttribute("radiance:sphericalHarmonicsDegree").Get()) == 3,
                    f"Missing full SH3 particle field {name}")
            actual = len(prim.GetAttribute("positions").Get())
            require(actual == count, f"Particle count at {name} changed: {actual} vs {count}")
            particle_counts.append(actual)
    for relative in APPEARANCE:
        prim = stage.GetPrimAtPath(f"{ROBOT}/{relative}")
        require(prim and not prim.HasAPI(UsdPhysics.CollisionAPI), f"Invalid appearance prim {relative}")
    return gravity.tolist(), particle_counts


class NativeFilm:
    def __init__(self, stage, config, output):
        self.stage, self.config, self.output = stage, config, output
        stage.SetEditTarget(stage.GetSessionLayer())
        UsdGeom.Xform.Define(stage, "/World/PhaseXFilm")
        lights(stage)
        aim_lights(stage, LIGHT_PRESET)
        visibility(stage, "/World/PlannedPatrol", False)
        self.settings = carb.settings.get_settings()
        for key, value in SETTINGS.items():
            self.settings.set(key, value)
        self.camera = UsdGeom.Camera.Define(stage, CAMERA)
        self.camera.CreateClippingRangeAttr(Gf.Vec2f(.015, 30.))
        self.camera.CreateHorizontalApertureAttr(36.)
        self.camera.CreateVerticalApertureAttr(36. * SIZE[1] / SIZE[0])
        self.transform = self.camera.AddTransformOp()
        initial = SIZE if FILM_ONLY or (MODE == "pilot" and ISAAC_VERSION == "5.0.0") else tuple(get_json(CONFIG / "dev_plan.json")["resolution"])
        self.field = UsdGeom.Imageable.Get(stage, PARTICLE_FIELD)
        self.window = None
        if ISAAC_VERSION == "6.0.0":
            self.viewport = get_active_viewport()
            require(self.viewport is not None, "The Isaac Sim 6 active viewport is missing")
            self.viewport.camera_path = self.camera.GetPath()
        else:
            self.window = create_viewport_window("Fly2Twin TUM Native", width=initial[0], height=initial[1],
                                                 camera_path=self.camera.GetPath())
            require(self.window is not None, "Native render product could not be created")
            self.viewport = self.window.viewport_api
        self.viewport.resolution = initial
        self.viewport.resolution_scale = 1.
        self.shots = config["shots"]
        self.transition = config.get("interpolated_optical_c2w_by_tick", {})
        self.transition_focal = config.get("interpolated_focal_by_tick", {})
        if self.transition_focal:
            require(self.transition.keys() == self.transition_focal.keys(), "Camera and lens keyframes differ")
        self.wide_diagnostic = config.get("diagnostic_wide_view")
        self.previous = None
        self.frames = output / "frames"
        self.frames.mkdir()
        self.control_ticks = {0, config["end_tick"], 1600}
        if self.field:
            self.field_end_tick = 4*(PILOT_FRAMES-1) if MODE == "pilot" else 2408
            self.control_ticks.add(self.field_end_tick)
        if self.transition:
            self.control_ticks.add(4 * round((config["start_tick"] + config["end_tick"]) / 8))

    def check_settings(self, size):
        current = {key: self.settings.get(key) for key in SETTINGS}
        require(all(current[key] == value for key, value in SETTINGS.items()),
                f"Unexpected RTX scale/post settings: {current}")
        viewport = tuple(self.viewport.resolution)
        scale = self.viewport.resolution_scale
        require(viewport == size and scale == 1.,
                f"Unexpected native viewport: request {size}, resolution {viewport}, scale {scale}")
        render = self.stage.GetPrimAtPath(self.viewport.render_product_path)
        product = UsdRender.Product(render) if render else None
        authored_res = product.GetResolutionAttr().Get() if product else None
        if authored_res is not None:
            require(tuple(authored_res) == size, f"Unexpected render product resolution: {authored_res}")
        return {"viewport_resolution": list(viewport),
                "output_buffer_resolution_verified_by_capture": list(size),
                "resolution_scale": scale, "usd_product_resolution": list(authored_res) if authored_res is not None else None,
                "settings": current, "renderer_mode": self.settings.get("/rtx/rendermode"),
                "tonemap_operator": self.settings.get("/rtx/post/tonemap/op"),
                "exposure_and_sample_settings": {key: self.settings.get(key) for key in POSTPROCESS_READBACK},
                "lighting_preset": LIGHT_PRESET, "lighting_rects": LIGHTS[LIGHT_PRESET]}

    def place(self, pose, focal, size):
        self.viewport.resolution = size
        self.camera.GetVerticalApertureAttr().Set(36. * size[1] / size[0])
        self.camera.GetFocalLengthAttr().Set(focal)
        usd_world = (pose @ np.diag([1., -1., -1., 1.])).T
        self.transform.Set(Gf.Matrix4d(usd_world.tolist()))
        return np.asarray(self.camera.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse())

    async def grab(self, path, size, expected, settle):
        api = self.viewport
        require(api.camera_path == self.camera.GetPath(), f"Wrong active camera: {api.camera_path}")
        await asyncio.wait_for(api.wait_for_rendered_frames(settle), timeout=85.)
        # RT2 may initialize its AA mode when the first render product becomes live.
        # DLAA operates on a native-resolution input, unlike DLSS Super Resolution.
        if self.settings.get("/rtx/post/aa/op") != SETTINGS["/rtx/post/aa/op"]:
            self.settings.set("/rtx/post/aa/op", SETTINGS["/rtx/post/aa/op"])
            await asyncio.wait_for(api.wait_for_rendered_frames(8), timeout=85.)
        require(self.settings.get("/rtx/post/aa/op") == 4, "RTX did not retain native-resolution DLAA")
        hydra_frame, view, projection, error, retries = await capture_file(api, path, *size, expected)
        if MODE != "pilot" and error > 1e-8:
            # The first smooth key has sub-pixel motion. Discard its previous queued view as well.
            await asyncio.wait_for(api.wait_for_rendered_frames(4), timeout=85.)
            hydra_frame, view, projection, error, extra = await capture_file(api, path, *size, expected)
            retries += extra + 1
            require(error <= 1e-8, f"Hydra camera still stale at {path}: {error}")
        proj = np.asarray(projection, dtype=float).reshape(4, 4)
        focal_px = self.camera.GetFocalLengthAttr().Get() * size[0] / 36
        got = np.diag(proj)[:2] * np.asarray(size) / 2
        require(np.max(np.abs(got - focal_px)) < .001 and abs(proj[2, 0]) < 1e-6 and abs(proj[2, 1]) < 1e-6,
                f"Viewport projection mismatch: expected {focal_px}, got {got} from {proj}")
        return {"file": str(path.relative_to(self.output)), "sha256": sha256(path),
                "camera_prim": str(api.camera_path), "render_product": str(api.render_product_path),
                "hydra_frame_number": hydra_frame, "hydra_view_matrix": np.asarray(view).reshape(4, 4).tolist(),
                "hydra_projection_matrix": proj.tolist(), "view_matrix_max_abs_delta": error,
                "discarded_stale_captures": retries, "warmup_render_frames": settle}

    async def dev_views(self):
        dev = get_json(CONFIG / "dev_plan.json")
        refs = self.output / "development"
        refs.mkdir()
        visibility(self.stage, ROBOT, False)
        try:
            rows = []
            for i, row in enumerate(dev["frames"]):
                size = tuple(dev["resolution"])
                K = np.asarray(row["intrinsic"])
                require(np.allclose(K, [[K[0, 0], 0., (size[0]-1)/2], [0., K[0, 0], (size[1]-1)/2], [0., 0., 1.]]),
                        f"Unexpected dev optical model for {row['label']}")
                expected = self.place(np.asarray(row["pose_camera_to_world_optical"]), float(K[0, 0]*36/size[0]), size)
                receipt = await self.grab(refs / f"{row['label']}.png", size, expected, WARMUP if i == 0 else 8)
                rows.append({"label": row["label"], "robot_hidden": True, **receipt})
            put_json(self.output / "development_capture.json",
                     {"frames": rows, "render_configuration": self.check_settings(tuple(dev["resolution"])),
                      "dev_plan_sha256": sha256(CONFIG / "dev_plan.json")})
        finally:
            visibility(self.stage, ROBOT, True)

    async def warm_resident(self):
        deadline = time.monotonic() + PARTICLE_WARMUP_SECONDS
        renders = 0
        while renders < WARMUP or time.monotonic() < deadline:
            await asyncio.wait_for(self.viewport.wait_for_rendered_frames(1), timeout=85.)
            renders += 1
        return renders

    async def field_dev_controls(self):
        """Capture OFF ahead of ON. Keep all SH3 prims resident across all ON camera changes."""
        dev = get_json(CONFIG / "dev_plan.json")
        size = tuple(dev["resolution"])
        names = ("extra_029", "extra_070", "extra_078")
        frozen = {row["label"]: row for row in dev["frames"]}
        folder = self.output / "particle_development"
        folder.mkdir()
        controls = {name: {} for name in names}
        visibility(self.stage, ROBOT, False)
        try:
            for mark, room_on, field_on in (("mesh", True, False), ("off", False, False), ("on", False, True)):
                visibility(self.stage, ROOM, room_on)
                visibility(self.stage, PARTICLE_FIELD, field_on)
                for name in names:
                    row = frozen[name]
                    K = np.asarray(row["intrinsic"])
                    expected = self.place(np.asarray(row["pose_camera_to_world_optical"]),
                                          float(K[0, 0]*36/size[0]), size)
                    waited = await self.warm_resident() if field_on else 12
                    entry = await self.grab(folder / f"{name}_{mark}.png", size, expected, 1 if field_on else waited)
                    entry["held_resident_frames_before_capture"] = waited if field_on else 0
                    controls[name][mark] = entry
        finally:
            visibility(self.stage, ROOM, False)
            visibility(self.stage, PARTICLE_FIELD, True)
            visibility(self.stage, ROBOT, True)
        result = {"known_dev_resolution": list(size), "controls": controls,
                  "native_settings": self.check_settings(size), "residency_warmup_seconds": PARTICLE_WARMUP_SECONDS,
                  "field_reenabled_between_on_cameras": False, "dev_plan_sha256": sha256(CONFIG / "dev_plan.json")}
        for name, row in controls.items():
            with Image.open(self.output / row["off"]["file"]) as image:
                off = np.asarray(image.convert("RGB"), dtype="i2")
            with Image.open(self.output / row["on"]["file"]) as image:
                on = np.asarray(image.convert("RGB"), dtype="i2")
            delta = np.abs(on-off).max(axis=2)
            row["changed12_px"] = int((delta>12).sum())
            row["pixel_denominator"] = int(delta.size)
            row["changed12_fraction"] = row["changed12_px"]/row["pixel_denominator"]
            print(f"Native field {name}: {row['changed12_fraction']:.2%} same-camera RGB pixels changed", flush=True)
        result["passed"] = all(row["changed12_fraction"] >= .15 for row in controls.values())
        put_json(self.output / "particle_development_capture.json", result)
        require(result["passed"], "Full native field failed a preregistered same-camera visible/hidden RGB control")

    async def room_controls(self, expected):
        folder = self.output / "controls"
        folder.mkdir(exist_ok=True)
        visibility(self.stage, ROOM, False)
        try:
            hidden = await self.grab(folder / "000000_room_hidden.png", SIZE, expected, 6)
        finally:
            visibility(self.stage, ROOM, True)
        visible = await self.grab(folder / "000000_room_restored.png", SIZE, expected, 6)
        return {"hidden_room_control": hidden, "visible_room_control": visible}

    async def capture_at(self, frame, index):
        tick = frame.tick
        shot = self.shots[int(tick >= self.config["end_tick"])]
        pose = np.asarray(self.transition.get(str(tick), shot["optical_c2w"]))
        camera_label = "survey_transition" if str(tick) in self.transition else f"survey_{shot['survey_frame']:03}"
        focal = self.transition_focal.get(str(tick), self.config["focal_mm_at_36mm_aperture"])
        cut = self.previous is None or (self.config["mode"] == "cut" and self.previous != camera_label)
        expected = self.place(pose, focal, SIZE)
        settle = 2 if MODE != "pilot" and camera_label == "survey_transition" else 1
        if self.field and index == 0:
            await self.warm_resident()
        row = await self.grab(self.frames / f"{index:06}.png", SIZE, expected, WARMUP if cut else settle)
        self.previous = camera_label
        row.update(shot=camera_label, shot_cut=cut, focal_mm=focal)
        if index == 0 or tick in self.control_ticks:
            row["render_configuration"] = self.check_settings(SIZE)
        wide = self.wide_diagnostic and tick == self.wide_diagnostic["tick"]
        if tick in self.control_ticks or wide:
            folder = self.output / "controls"
            folder.mkdir(exist_ok=True)
            visibility(self.stage, ROBOT, False)
            try:
                row["hidden_robot_control"] = await self.grab(folder / f"{index:06}_robot_hidden.png", SIZE, expected, 5)
            finally:
                visibility(self.stage, ROBOT, True)
            row["visible_robot_control"] = await self.grab(folder / f"{index:06}_robot_restored.png", SIZE, expected, 5)
            if MODE != "production" and not self.field and (tick in (0, 1600) or wide) and LIGHT_PRESET != "historical":
                aim_lights(self.stage, "historical")
                try:
                    row["historical_lighting_control"] = await self.grab(folder / f"{index:06}_historical_lights.png",
                                                                         SIZE, expected, 8)
                finally:
                    aim_lights(self.stage, LIGHT_PRESET)
                row["route_lighting_control"] = await self.grab(folder / f"{index:06}_route_lights.png", SIZE, expected, 8)
            if wide:
                wide_pose = np.asarray(self.wide_diagnostic["optical_c2w"])
                wide_focal = self.wide_diagnostic["focal_mm_at_36mm_aperture"]
                wide_matrix = self.place(wide_pose, wide_focal, SIZE)
                row["diagnostic_wide_control"] = await self.grab(
                    folder / f"{index:06}_original_wide_diagnostic.png", SIZE, wide_matrix, 8)
                self.place(pose, focal, SIZE)
            if tick == 0 and not self.field:
                if MODE == "production":
                    row.update(self.before_solve, room_control_phase="before_solve")
                    require(row["visible_room_control"]["hydra_frame_number"] < row["hydra_frame_number"],
                            "Room visibility probe overlapped the production solve")
                else:
                    row.update(await self.room_controls(expected))
            if self.field and tick == self.field_end_tick:
                visibility(self.stage, PARTICLE_FIELD, False)
                try:
                    row["particle_hidden_robot_visible_control"] = await self.grab(
                        folder / f"{index:06}_particle_hidden_robot_visible.png", SIZE, expected, 10)
                    visibility(self.stage, ROBOT, False)
                    row["particle_hidden_robot_hidden_control"] = await self.grab(
                        folder / f"{index:06}_particle_hidden_robot_hidden.png", SIZE, expected, 8)
                finally:
                    visibility(self.stage, ROBOT, True)
                    visibility(self.stage, PARTICLE_FIELD, True)
        return row

    def close(self):
        if self.window:
            self.window.destroy()


class FilmPatrol(RealRoomPatrol):
    async def capture_state(self, frame):
        if SHORT_TAKE and self.frame_index >= PILOT_FRAMES:
            self.visible_poses()
            return
        await super().capture_state(frame)


async def execute(stage):
    began = time.monotonic()
    replay = get_json(PACKAGE / "replay.json")
    assets = get_json(PACKAGE / "package_receipt.json")
    require(replay["scene"] == "tum", "Expected TUM metric room")
    gravity, counts = audit_stage(stage, replay, assets)
    model = get_json(PACKAGE / "model.json")
    model["controller"]["max_speed_m_s"] = .10
    route = get_json(PACKAGE / "route.json")
    points = np.asarray(route["waypoints_xy_m"])
    case = {"id": "tum_patrol", "kind": "route", "waypoints_xy_m": points.tolist(),
            "start_hold_s": 1., "stop_hold_s": 2., "max_time_s": 45, "drop_height_m": .003,
            "linear_speed_caps_m_s": {}}
    vector = points[-1] - points[-2]
    case["terminal_yaw_rad"] = math.atan2(vector[1], vector[0])
    guard = MapGuard(PACKAGE / "costmap.npz", model)
    plan_length, plan_net = audit_plan(guard, points)
    put_json(OUTPUT / "case_spec.json", {"mode": MODE, "case": case, "engine": f"Isaac Sim {ISAAC_VERSION}, PhysX CPU",
                                         "initial_pose": load_case_pose(case, replay, model),
                                         "assets": assets["sha256"], "controller": model["controller"]})
    config = {"capture_size_px": list(SIZE), "capture_rate_hz": 30}
    plan = get_json(CONFIG / "camera_plan.json")
    put_json(OUTPUT / "film_config.json", {**config, "camera_plan": plan, "camera_plan_sha256": sha256(CONFIG / "camera_plan.json"),
                                         "native_settings": SETTINGS, "renderer": RENDERER,
                                         "layout_sha256": assets.get("layout_sha256"),
                                         "particle_counts": counts, "particle_ply_sha256": assets.get("ply_sha256"),
                                         "lighting_preset": LIGHT_PRESET, "lighting_rects": LIGHTS[LIGHT_PRESET],
                                         "arm": ARM, "mode": MODE})
    film = NativeFilm(stage, plan, OUTPUT)
    if counts or (not SHORT_TAKE and not FILM_ONLY):
        try:
            if counts:
                await film.field_dev_controls()
            else:
                await film.dev_views()
        except BaseException:
            film.close()
            raise
        if MODE == "dev":
            film.close()
            return
    if not counts and MODE != "pilot":
        # Warm up the exact full-size target on the opening lens before the frozen solve starts.
        opening = film.place(np.asarray(plan["shots"][0]["optical_c2w"]), plan["focal_mm_at_36mm_aperture"], SIZE)
        await asyncio.wait_for(film.viewport.wait_for_rendered_frames(WARMUP), timeout=85.)
        if MODE == "production":
            # Complete the visual presence check before PhysX starts. Keep room and
            # route lighting stable for every live tick, including the first one.
            film.before_solve = await film.room_controls(opening)
            await asyncio.wait_for(film.viewport.wait_for_rendered_frames(3 * WARMUP), timeout=85.)
    patrol = FilmPatrol(stage, replay, case, model, guard, OUTPUT, config, "record")
    patrol.film = film
    links, ledger = (OUTPUT / f for f in ("rigid_link_poses.jsonl", "native_frames.jsonl"))
    with links.open("x") as poses, ledger.open("x", buffering=1) as frames:
        patrol.raw_links, patrol.frame_log = poses, frames
        results = await patrol.run_real_room()
    receipt = evidence_report(patrol, results, plan_length, plan_net, guard.state.copy(), assets["sha256"])
    motion = motion_metrics(patrol.evidence.rows, points[0], points[-1], guard)
    rows = patrol.evidence.rows
    receipt.update(mode=MODE, scene="tum", gravity_m_s2=gravity, motion=motion,
                   engine=f"Isaac Sim {ISAAC_VERSION}, PhysX CPU",
                   raw_rigid_link_poses_file=links.name, raw_rigid_link_poses_sha256=sha256(links),
                   trajectory_rate_hz=120, elapsed_wall_s=time.monotonic()-began,
                   rigid_link_and_visual_readback={"checked_ticks_n": patrol.checked_states,
                       "max_rigid_translation_delta_m": patrol.max_position_error,
                       "max_rigid_rotation_delta_rad": patrol.max_rotation_error,
                       "max_visual_world_matrix_abs_delta": patrol.max_appearance_delta,
                       "max_visual_matrix_inheritance_abs_delta": patrol.max_appearance_inheritance_delta,
                       "max_relative_wheel_angle_delta_rad": patrol.max_angle_error})
    receipt["criteria"].update(
        continuous_minimum_clearance=min(r["map_swept_clearance_m"] for r in rows) >= guard.margin,
        no_guard_stops=results["guard_stops_n"] == 0,
        completed_all_waypoints=len(results["waypoints"]) == len(points)-1,
        forward_drive_samples=any(r["phase"] == "drive" for r in rows),
        distance_gate=abs(results["path_length_m"]-1.5171121611580691) < .0005)
    receipt["criteria"] = {key: bool(value) for key, value in receipt["criteria"].items()}
    receipt["status"] = "PASS" if all(receipt["criteria"].values()) else "FAIL"
    put_json(OUTPUT / "physics_validation.json", receipt)
    native = [json.loads(line) for line in ledger.open()]
    trajectory_ticks = list(range(0, len(rows), 4))
    expected_ticks = trajectory_ticks[:PILOT_FRAMES] if SHORT_TAKE else trajectory_ticks
    require([f["tick"] for f in native] == expected_ticks, "Native frames differ from live tick schedule")
    fields = ("t_s", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")
    delta = max(abs(f[key] - rows[f["tick"]][key]) for f in native for key in fields)
    require(delta == 0. and all(f["phase"] == rows[f["tick"]]["phase"] for f in native), "Image/solve tick mismatch")
    put_json(OUTPUT / "capture_receipt.json", {
        "arm": ARM, "mode": MODE, "renderer": RENDERER, "capture_resolution": list(SIZE), "native_capture_fps": 30,
        "frame_ledger_file": ledger.name, "frame_ledger_sha256": sha256(ledger), "frame_count": len(native),
        "start_tick": native[0]["tick"], "end_tick": native[-1]["tick"], "frame_tick_stride": 4,
        "max_frame_to_solver_pose_delta": delta,
        "max_camera_matrix_delta": max(f["render"]["view_matrix_max_abs_delta"] for f in native),
        "trajectory_file": results["trajectory_file"], "trajectory_sha256": results["trajectory_sha256"],
        "physics_validation_sha256": sha256(OUTPUT / "physics_validation.json"),
        "elapsed_wall_s": time.monotonic()-began,
    })
    print(f"{ARM} {MODE}: {receipt['status']} for {len(native)} frames, {results['path_length_m']:.9f} m", flush=True)
    require(receipt["status"] == "PASS", f"Absolute PhysX gates failed: {receipt['criteria']}")


async def run():
    context = omni.usd.get_context()
    opened, detail = await context.open_stage_async(str(STAGE))
    require(opened, detail)
    try:
        await execute(context.get_stage())
    finally:
        await context.close_stage_async()


run_kit_task(run, "phase10_film")
