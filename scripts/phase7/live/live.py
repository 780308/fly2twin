"""Interactive live S20 patrol in an isolated Isaac Sim desktop process."""

import asyncio
import math
import os
from pathlib import Path
import sys
import time
import traceback

import carb
import numpy as np
import omni.kit.app
import omni.physx
import omni.usd
from pxr import Gf, Usd, UsdGeom, Vt

SCRIPT = Path(__file__).resolve()
BUNDLE = SCRIPT.parents[3]
sys.path.insert(0, str(SCRIPT.parents[1] / "patrol"))
from patrol import execute, write_json
from robot import ROBOT
from scene import FLOOR

PACKAGE = BUNDLE / "package"
EXPERIMENT = BUNDLE / "experiment.json"
OUTPUT = Path(os.environ["PHASE7_LIVE_RUN"])
CASE = os.environ["PHASE7_LIVE_CASE"]
CPU_CHECK = os.environ["PHASE7_LIVE_MODE"] == "cpu"
GUI_SMOKE = not CPU_CHECK and os.environ.get("PHASE7_LIVE_GUI_SMOKE") == "1"
PHASE7_LIVE_ROOT = "/World/InteractivePatrol"


def vec(coordinates):
    return carb.Float3(*(float(c) for c in coordinates))


def set_camera(op, eye, target, up):
    vectors = [Gf.Vec3d(*(float(c) for c in values)) for values in (eye, target, up)]
    op.Set(Gf.Matrix4d(1.).SetLookAt(*vectors).GetInverse())


def make_curve(stage, name, width, color):
    curve = UsdGeom.BasisCurves.Define(stage, f"{PHASE7_LIVE_ROOT}/{name}")
    curve.CreateTypeAttr(UsdGeom.Tokens.linear)
    curve.CreateWidthsAttr([width])
    curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    curve.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return curve


def set_curve(curve, segments):
    if not segments:
        curve.MakeInvisible()
        return
    xyz = np.concatenate(segments).astype(np.float32)
    curve.CreateCurveVertexCountsAttr().Set(Vt.IntArray([len(part) for part in segments]))
    curve.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz))
    extent = np.stack((xyz.min(axis=0)-.04, xyz.max(axis=0)+.04))
    curve.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(extent))
    curve.MakeVisible()


class Presentation:
    def __init__(self, view, status, output):
        self.view = view
        self.output = output
        self.smoke_image = None
        self.status = status
        self.app = omni.kit.app.get_app()
        self.query = omni.physx.get_physx_scene_query_interface()
        self.stage = None
        self.window = None
        self.api = None
        self.paths = {}
        self.ops = {}
        self.eye = None
        self.start_clock = None
        self.trace = []
        self.previous_plan = None
        self.camera_rows = []
        with np.load(PACKAGE / "costmap.npz") as grid:
            self.grid_origin = grid["grid_origin_m"][:2]
            self.cell_size = float(grid["resolution_m"])
        self.scan_tick = None
        self.drawn_cells = False

    def collisions(self, start, end, collider=None):
        delta = end-start
        length = np.linalg.norm(delta)
        if length < 1e-6:
            return []
        hits = []

        def callback(hit):
            path = str(hit.collision)
            if not path.startswith(ROBOT+"/") and (collider is None or path == collider):
                hits.append((float(hit.distance), float(hit.position[2])))
            return True

        self.query.raycast_all(vec(start), vec(delta/length), float(length), callback, True)
        return hits

    def floor_point(self, xy, offset):
        x, y = xy
        hits = self.collisions(np.array([x, y, .28]), np.array([x, y, -.32]), FLOOR)
        if not hits:
            raise RuntimeError(f"No measured S20 floor at {x:.3f}, {y:.3f}")
        return (x, y, min(hits)[1]+offset)

    def initialize(self, frame):
        self.stage = frame.stage
        for name in ("PlannedPhaseVI", "ActualPhysXPhaseVI", "PhaseVICostmap"):
            layer = UsdGeom.Imageable.Get(self.stage, f"/World/NavigationEvidence/{name}")
            if layer:
                layer.MakeInvisible()
        UsdGeom.Xform.Define(self.stage, PHASE7_LIVE_ROOT)
        self.planned = make_curve(self.stage, "CurrentPlan", .032, (.025, .98, .62))
        self.actual = make_curve(self.stage, "ActualPhysXTrace", .024, (1., .08, .46))
        self.sensor = make_curve(self.stage, "SensorHits", .009, (1., .32, .08))
        self.cells = make_curve(self.stage, "OnlineOccupiedCells", .012, (1., .20, .03))
        for name, focal in (("follow", 29.), ("area", 37.)):
            camera = UsdGeom.Camera.Define(self.stage, f"{PHASE7_LIVE_ROOT}/{name}")
            camera.CreateFocalLengthAttr(focal)
            camera.CreateHorizontalApertureAttr(36.)
            camera.CreateVerticalApertureAttr(20.25)
            camera.CreateClippingRangeAttr(Gf.Vec2f(.025, 90.))
            self.paths[name] = camera.GetPath()
            self.ops[name] = camera.AddTransformOp()

    def update_routes(self, frame):
        plan = np.asarray(frame.planned_xy_m)
        if self.previous_plan is None or not np.array_equal(plan, self.previous_plan):
            segments = [[self.floor_point(xy, .026)
                         for xy in np.linspace(a, b, math.ceil(np.linalg.norm(b-a)/.06)+1)]
                        for a, b in zip(plan[:-1], plan[1:])]
            set_curve(self.planned, segments)
            self.previous_plan = plan.copy()
        point = self.floor_point(frame.state["pose"][:2], .043)
        if not self.trace or np.linalg.norm(np.asarray(point)-self.trace[-1]) >= .01:
            self.trace.append(point)
            set_curve(self.actual, [self.trace] if len(self.trace) >= 2 else [])

        if frame.rays and frame.rays[0]["tick"] != self.scan_tick:
            self.scan_tick = frame.rays[0]["tick"]
            hits = [ray for ray in frame.rays if ray["collider"].endswith("/unmapped_test_block")]
            segments = [[ray["origin_xyz_m"], [ray[f"world_{axis}_m"] for axis in "xyz"]]
                        for ray in hits[::max(1, math.ceil(len(hits)/8))]]
            set_curve(self.sensor, segments)

        if not self.drawn_cells:
            map_event = next((e for e in frame.events if e["event"] == "map_updated"), None)
            if map_event:
                corners = np.array([[.12, .12], [.88, .12], [.88, .88], [.12, .88], [.12, .12]])
                boxes = [[self.floor_point(xy, .016)
                          for xy in self.grid_origin+(np.asarray(cell)+corners)*self.cell_size]
                         for cell in map_event["occupied_cells"]]
                set_curve(self.cells, boxes)
                self.drawn_cells = True

    def cameras(self, frame):
        position = frame.state["pose"][:3]
        yaw = frame.state["yaw"]
        target = position + [.08*math.cos(yaw), .08*math.sin(yaw), .10]
        for offset in ((-.82, -.80, 1.11), (-.53, -.48, 1.23), (-.28, -.22, 1.29), (-.15, -.12, 1.30)):
            wanted = position + offset
            eye = wanted if self.eye is None else self.eye + .30*(wanted-self.eye)
            if (not self.collisions(target, eye) and
                    (self.eye is None or not self.collisions(self.eye, eye))):
                set_camera(self.ops["follow"], eye, target, (0., 0., 1.))
                self.eye = eye
                follow_ok = True
                break
        else:
            follow_ok = False
        if len(self.camera_rows) == 0:
            plan = np.asarray(frame.planned_xy_m)
            center = .5*(plan.min(axis=0)+plan.max(axis=0))
            target_area = [*center, 0.]
            height = max(4.0, 2.6*float(np.ptp(plan, axis=0).max()))
            set_camera(self.ops["area"], [*center, height], target_area, (0., 1., 0.))
        if self.view == "follow" and follow_ok:
            return "follow"
        return "area"

    async def __call__(self, frame):
        first = self.stage is None
        if frame.stage != omni.usd.get_context().get_stage():
            raise RuntimeError("View and PhysX must share the same current Stage")
        with Usd.EditContext(frame.stage, frame.stage.GetSessionLayer()):
            if first:
                self.initialize(frame)
            self.update_routes(frame)
            camera_view = self.cameras(frame)
        if first and not CPU_CHECK:
            from omni.kit.viewport.utility import create_viewport_window
            self.window = create_viewport_window("Fly2Twin live viewport", width=950, height=575,
                                                 position_x=55, position_y=150,
                                                 camera_path=self.paths[camera_view])
            if self.window is None:
                raise RuntimeError("Cannot create the native Isaac viewport")
            self.api = self.window.viewport_api
            await asyncio.wait_for(self.api.wait_for_rendered_frames(3), timeout=90.)
        if self.api and self.api.camera_path != self.paths[camera_view]:
            self.api.camera_path = self.paths[camera_view]
        speed = float(np.linalg.norm(frame.state["velocity"][:2]))
        latest = next((event["event"] for event in reversed(frame.events)
                       if event["event"] in ("obstacle_activated", "first_detection", "replan_ready", "resumed_forward_drive")), "")
        if self.status is not None:
            self.status.text = f"{frame.t_s:05.2f} s   {speed:.3f} m/s   {frame.phase}   {latest}"
        self.camera_rows.append({"tick": frame.tick, "t_s": frame.t_s, "view": camera_view,
                                 "camera_prim": str(self.paths[camera_view]),
                                 "solver_base_xyz_m": frame.state["pose"][:3].tolist()})
        if not CPU_CHECK:
            if self.start_clock is None:
                self.start_clock = time.monotonic()
            until = self.start_clock+frame.t_s-time.monotonic()
            if until > 0.:
                await asyncio.sleep(until)
            await self.app.next_update_async()
            if GUI_SMOKE and self.smoke_image is None and frame.tick >= 240:
                self.smoke_image = await self.capture_smoke(frame)

    async def capture_smoke(self, frame):
        from omni.kit.viewport.utility import capture_viewport_to_file
        from PIL import Image
        from patrol import sha

        await asyncio.wait_for(self.api.wait_for_rendered_frames(6), timeout=45.)
        path = self.output / "native_viewport_smoke.png"
        capture = capture_viewport_to_file(self.api, str(path))
        await asyncio.wait_for(capture.wait_for_result(), timeout=50.)
        deadline = time.monotonic()+15.
        while time.monotonic() < deadline:
            try:
                with Image.open(path) as image:
                    pixels = np.asarray(image.convert("RGB"))
                    break
            except OSError:
                await self.app.next_update_async()
        else:
            raise RuntimeError(f"Native smoke screenshot was not written to {path}")
        if pixels.std() < 8.:
            raise RuntimeError("Native viewport screenshot is blank")
        return {"file": path.name, "sha256": sha(path), "tick": frame.tick, "camera": str(self.api.camera_path),
                "shape_hw": list(pixels.shape[:2]), "rgb_standard_deviation": float(pixels.std())}

    def close(self):
        if self.window is not None:
            self.window.destroy()
            self.window = None
            self.api = None


class LiveApp:
    def __init__(self):
        self.app = omni.kit.app.get_app()
        self.active = None
        self.view = os.environ["PHASE7_LIVE_VIEW"]
        self.run_number = 0
        self.status = None
        self.task = None
        if not CPU_CHECK:
            import omni.ui as ui
            self.controls = ui.Window("S20 patrol controls", width=580, height=138)
            with self.controls.frame:
                with ui.VStack(spacing=6):
                    ui.Label(f"S20 Floor 9   |   {CASE}   |   CPU PhysX")
                    self.status = ui.Label("Opening the frozen S20 Stage…")
                    with ui.HStack(spacing=6, height=29):
                        ui.Button("Follow", clicked_fn=lambda: self.set_view("follow"))
                        ui.Button("Patrol area", clicked_fn=lambda: self.set_view("area"))
                        ui.Button("Run again", clicked_fn=self.start)
                    ui.Label("Teal: current plan   Magenta: real PhysX trace   Amber: virtual Unknown boundary")

    def set_view(self, view):
        self.view = view
        if self.active:
            self.active.view = view

    def start(self):
        if self.task is None or self.task.done():
            self.task = asyncio.ensure_future(self.run())

    async def run(self):
        self.run_number += 1
        output = OUTPUT / f"patrol_{self.run_number:02}"
        self.active = Presentation(self.view, self.status, output)
        try:
            await self.app.next_update_async()
            metrics = await execute(PACKAGE, EXPERIMENT, CASE, output, self.active, frame_stride=6)
            write_json(output / "live_view_receipt.json", {
                "case": CASE, "status": metrics["status"], "mode": os.environ["PHASE7_LIVE_MODE"],
                "display": "Isaac Sim native RTX viewport" if self.active.api else "CPU camera and session validation",
                "frame_stride_at_120_hz": 6, "frames": self.active.camera_rows,
                "runtime_pose_source": "Same PhysX solve and native USD solver writeback as the shared patrol entry point",
                "session_only": True, "input_scene_sha256": metrics["stage_assets_sha256"]["s20_patrol_scene.usdc"],
                "native_viewport_smoke": self.active.smoke_image,
            })
            if CPU_CHECK or GUI_SMOKE:
                self.app.post_quit(0 if metrics["status"] == "PASS" else 1)
            else:
                self.status.text = f"{metrics['status']}   {metrics['native_metrics']['duration_s']:.2f} simulated s   |   Ready to run again"
        except Exception:
            output.mkdir(parents=True, exist_ok=True)
            (output / "live_exception.txt").write_text(traceback.format_exc())
            traceback.print_exc()
            if CPU_CHECK or GUI_SMOKE:
                self.app.post_quit(1)
            else:
                self.status.text = f"Run could not finish. Diagnostic: {output / 'live_exception.txt'}"
        finally:
            self.active.close()
            self.active = None


live_app = LiveApp()
live_app.start()
