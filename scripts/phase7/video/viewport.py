"""Capture live USD/RTX frames and record the physical state belonging to each image."""
import asyncio
import csv
import math
import time

import carb
import numpy as np
from PIL import Image

import omni.kit.app
from omni.kit.viewport.utility import capture_viewport_to_file, create_viewport_window
import omni.physx
from pxr import Gf, Sdf, Usd, UsdGeom, Vt

from robot import BASE, ROBOT
from scene import FLOOR
from scene_common import require, sha256


ROOT = "/World/LivePatrolPresentation"
GUIDES = "/World/NavigationEvidence"
OVERVIEW = "/World/Cameras/Global"


def carb_xyz(values):
    return carb.Float3(*(float(value) for value in values))


def gf_xyz(values):
    return Gf.Vec3d(*(float(value) for value in values))


def line(stage, name, width, color):
    curve = UsdGeom.BasisCurves.Define(stage, f"{ROOT}/{name}")
    curve.CreateTypeAttr(UsdGeom.Tokens.linear)
    curve.CreateWidthsAttr([width])
    curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    curve.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return curve


def set_line(curve, segments):
    if not segments:
        curve.MakeInvisible()
        return
    xyz = np.concatenate(segments).astype(np.float32)
    curve.CreateCurveVertexCountsAttr().Set(Vt.IntArray([len(segment) for segment in segments]))
    curve.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz))
    extent = np.stack((xyz.min(axis=0) - .06, xyz.max(axis=0) + .06))
    curve.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(extent))
    curve.MakeVisible()


def make_camera(stage, mode, width, height):
    camera = UsdGeom.Camera.Define(stage, f"{ROOT}/{mode}_camera")
    camera.CreateHorizontalApertureAttr(36.)
    camera.CreateVerticalApertureAttr(36. * height / width)
    camera.CreateFocalLengthAttr({"follow": 26., "top": 36., "robot": 19.}[mode])
    camera.CreateClippingRangeAttr(Gf.Vec2f(.025, 90.))
    return camera, camera.AddTransformOp()


def set_camera(operation, eye, target, up=(0., 0., 1.)):
    operation.Set(Gf.Matrix4d(1.).SetLookAt(gf_xyz(eye), gf_xyz(target), gf_xyz(up)).GetInverse())


async def capture_file(api, path, width, height, expected_view):
    for attempt in range(4):
        sample = path.with_name(f".{path.name}.pending.png")
        capture = capture_viewport_to_file(api, str(sample))
        await asyncio.wait_for(capture.wait_for_result(), timeout=40.)
        deadline = time.monotonic() + 20.
        while time.monotonic() < deadline:
            try:
                with Image.open(sample) as image:
                    require(image.size == (width, height), f"Viewport dimensions for {path}: {image.size}")
                    image.load()
                    break
            except OSError:
                await omni.kit.app.get_app().next_update_async()
        else:
            raise RuntimeError(f"Kit did not finish writing {path}")
        require(capture.view is not None, f"Hydra did not report the camera matrix for {path}")
        view = np.asarray(capture.view, dtype=float).reshape(4, 4)
        matrix_delta = float(np.max(np.abs(view - expected_view)))
        if matrix_delta <= 1e-5:
            sample.replace(path)
            return capture.frame_number, capture.view, capture.projection, matrix_delta, attempt
        sample.unlink()
        await asyncio.wait_for(api.wait_for_rendered_frames(5), timeout=40.)
    raise RuntimeError(f"Hydra camera is stale for {path}; matrix delta {matrix_delta:.9g}")


class Recorder:
    def __init__(self, output, views, width, height, fps, costmap):
        self.output = output
        self.views = views
        self.width, self.height, self.fps = width, height, fps
        self.stage = None
        self.rows = []
        self.windows = {}
        self.cameras = {}
        self.image_dir = {}
        self.previous_eye = None
        self.actual_xyz = []
        self.previous_plan = None
        self.initial_plan = None
        self.query = omni.physx.get_physx_scene_query_interface()
        self.render_product = {}
        with np.load(costmap) as grid:
            self.grid_origin = grid["grid_origin_m"][:2]
            self.grid_cell = float(grid["resolution_m"])
        self.plotted_occupied = False
        self.scan_tick = None
        self.event_transitions = set()

    def blockers(self, start, end, want_floor=False):
        hits = []
        delta = np.asarray(end) - start
        distance = float(np.linalg.norm(delta))
        if distance < .001:
            return hits

        def read_hit(hit):
            path = str(hit.collision)
            if not path.startswith(ROBOT + "/") and (not want_floor or path == FLOOR):
                hits.append((float(hit.distance), path, tuple(hit.position)))
            return True

        self.query.raycast_all(carb_xyz(start), carb_xyz(delta / distance), distance, read_hit, True)
        return sorted(hits)

    def project_floor(self, xy, height_offset):
        x, y = xy
        hits = self.blockers(np.array([x, y, .25]), np.array([x, y, -.30]), want_floor=True)
        require(hits, f"Visible track has no measured floor under XY {x:.4f}, {y:.4f}")
        return [x, y, hits[0][2][2] + height_offset]

    def update_guides(self, frame):
        plan = np.asarray(frame.planned_xy_m, dtype=float)
        if self.previous_plan is None or not np.array_equal(plan, self.previous_plan):
            projected = []
            for first, second in zip(plan[:-1], plan[1:]):
                count = max(2, math.ceil(np.linalg.norm(second - first) / .065) + 1)
                projected.extend(self.project_floor(xy, .028) for xy in np.linspace(first, second, count))
            set_line(self.planned, [projected] if projected else [])
            if self.initial_plan is None:
                self.initial_plan = projected
            else:
                dashes = [self.initial_plan[index:index + 2] for index in range(0, len(self.initial_plan) - 1, 3)]
                set_line(self.prior_plan, dashes)
            self.previous_plan = plan.copy()

        actual = self.project_floor(frame.state["pose"][:2], .052)
        if not self.actual_xyz or np.linalg.norm(np.asarray(actual) - self.actual_xyz[-1]) > .007:
            self.actual_xyz.append(actual)
            set_line(self.actual, [self.actual_xyz] if len(self.actual_xyz) > 1 else [])

        # Display a subset of actual rays that hit the newly inserted box.
        if frame.rays and frame.rays[0]["tick"] != self.scan_tick:
            self.scan_tick = frame.rays[0]["tick"]
            hits = [ray for ray in frame.rays if ray["collider"].endswith("/unmapped_test_block")]
            segments = [[ray["origin_xyz_m"], [ray[f"world_{axis}_m"] for axis in "xyz"]]
                        for ray in hits[::max(1, len(hits) // 7)]]
            set_line(self.rays, segments)

        if not self.plotted_occupied:
            event = next((event for event in frame.events if event["event"] == "map_updated"), None)
            if event:
                self.plotted_occupied = True
                rims = []
                corners = np.array([[.13, .13], [.87, .13], [.87, .87], [.13, .87], [.13, .13]])
                for cell in event["occupied_cells"]:
                    xy = self.grid_origin + self.grid_cell * (cell + corners)
                    rims.append([self.project_floor(point, .018) for point in xy])
                set_line(self.blocked_cells, rims)

    def update_cameras(self, frame):
        pose = np.asarray(frame.state["pose"])
        point = pose[:3]
        yaw = float(frame.state["yaw"])
        heading = np.array([math.cos(yaw), math.sin(yaw), 0.])
        camera_rows = {}
        if "follow" in self.cameras:
            subject = point + [0., 0., .10]
            if frame.case_id == "narrow_measured":
                # Preflight over the surveyed corridor found this offset clear for
                # its entire route. Keep the same offset during the turn.
                offsets = ([-.68, -.58, 1.28],)
            else:
                preferred = np.array([-.82, -.83, 1.16])
                offsets = (preferred, preferred * [.68, .68, 1.15], [-.38, -.29, 1.22], [-.18, -.15, 1.20])
            saved = self.previous_eye
            for index, offset in enumerate(offsets):
                eye = point + offset
                if saved is not None:
                    eye = saved + .36 * (eye - saved)
                if not self.blockers(subject, eye) and (saved is None or not self.blockers(saved, eye)):
                    break
            else:
                raise RuntimeError(f"Cannot place a clear chase camera at tick {frame.tick}: {point}")
            target = point + .075 * heading + [0., 0., .052]
            _, op = self.cameras["follow"]
            set_camera(op, eye, target)
            self.previous_eye = eye
            camera_rows["follow"] = (eye, target, index)
        if "robot" in self.cameras:
            # The sensor-high eye uses the full solved pose, including pitch and roll.
            facing = Gf.Quatd(float(pose[6]), gf_xyz(pose[3:6])).GetNormalized()
            eye = point + np.asarray(facing.Transform(Gf.Vec3d(.066, 0., .158)))
            target = eye + np.asarray(facing.Transform(Gf.Vec3d(1.0, 0., -.055)))
            up = facing.Transform(Gf.Vec3d(0., 0., 1.))
            _, op = self.cameras["robot"]
            set_camera(op, eye, target, up)
            camera_rows["robot"] = (eye, target, 0)
        if "top" in self.cameras:
            camera_rows["top"] = self.top
        return camera_rows

    async def initialize(self, frame):
        self.stage = frame.stage
        UsdGeom.Xform.Define(self.stage, ROOT)
        for name in ("PlannedPhaseVI", "ActualPhysXPhaseVI", "PhaseVICostmap"):
            UsdGeom.Imageable.Get(self.stage, f"{GUIDES}/{name}").MakeInvisible()
        self.planned = line(self.stage, "CurrentPlannerRoute", .034, (.025, .98, .62))
        self.prior_plan = line(self.stage, "SupersededPlannerRoute", .024, (.48, .51, .58))
        self.actual = line(self.stage, "LivePhysXTrace", .021, (1., .07, .46))
        self.rays = line(self.stage, "SensorHitRays", .009, (1., .28, .09))
        self.blocked_cells = line(self.stage, "OnlineOccupiedCells", .011, (1., .20, .015))
        for mode in self.views:
            if mode != "overview":
                self.cameras[mode] = make_camera(self.stage, mode, self.width, self.height)
                camera, _ = self.cameras[mode]
                path = camera.GetPath()
                self.image_dir[mode] = self.output / mode
                self.image_dir[mode].mkdir()
            else:
                path = Sdf.Path(OVERVIEW)
            window = create_viewport_window(f"Fly2Twin {mode}", width=self.width, height=self.height, camera_path=path)
            require(window is not None, f"Could not create viewport {mode}")
            window.viewport_api.resolution = (self.width, self.height)
            self.windows[mode] = window
        if "top" in self.cameras:
            plan = np.asarray(frame.planned_xy_m)
            center = (plan.min(axis=0) + plan.max(axis=0)) / 2
            # Keep the whole navigable neighborhood and any alternative in frame.
            scale = max(4.5, float(np.ptp(plan, axis=0).max()) * 2.0)
            eye, target = [*center, scale * self.width / self.height], [*center, 0.]
            _, op = self.cameras["top"]
            set_camera(op, eye, target, (0., 1., 0.))
            self.top = eye, target, 0
        print(f"Prepared native cameras {self.views} for live stage {self.stage.GetRootLayer().identifier}", flush=True)

    async def __call__(self, frame):
        first = self.stage is None
        # Hydra also authors ephemeral RenderProducts on the active USD session layer.
        frame.stage.SetEditTarget(frame.stage.GetSessionLayer())
        with Usd.EditContext(frame.stage, frame.stage.GetSessionLayer()):
            if first:
                await self.initialize(frame)
            self.update_guides(frame)
            camera_rows = self.update_cameras(frame)

        base = UsdGeom.Xformable.Get(frame.stage, BASE).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        usd_position = np.array(base.ExtractTranslation())
        position_error = float(np.linalg.norm(usd_position - frame.state["pose"][:3]))
        require(position_error < 5e-5, f"PhysX pose and live USD differ by {position_error} m at tick {frame.tick}")
        active = dict(self.windows)
        key_events = {"obstacle_activated", "first_detection", "map_updated", "replan_ready"}
        event_state = {event["event"] for event in frame.events if event["event"] in key_events}
        overlay_updated = event_state != self.event_transitions
        self.event_transitions = event_state
        render_wait = 16 if overlay_updated else 8 if first else 5
        await asyncio.gather(*(asyncio.wait_for(window.viewport_api.wait_for_rendered_frames(render_wait), timeout=70.)
                               for window in active.values()))
        index = len(self.rows)
        paths = {mode: self.image_dir[mode] / f"{index:06}.png" for mode in active if mode != "overview"}
        if "overview" in active:
            paths["overview"] = self.output / "overview.png"
        expected_views = {}
        for mode in paths:
            prim = active[mode].viewport_api.camera_path
            expected_camera = Sdf.Path(OVERVIEW) if mode == "overview" else self.cameras[mode][0].GetPath()
            require(prim == expected_camera, f"Wrong view at tick {frame.tick}: {mode} = {prim}")
            world = UsdGeom.Camera.Get(frame.stage, prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            expected_views[mode] = np.asarray(world.GetInverse())
        rendered = await asyncio.gather(*(capture_file(active[mode].viewport_api, path, self.width, self.height,
                                                      expected_views[mode]) for mode, path in paths.items()))

        row = {"index": index, "tick": frame.tick, "t_s": float(frame.t_s), "phase": frame.phase,
               **dict(zip(("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"), map(float, frame.state["pose"]))),
               "speed_m_s": float(np.linalg.norm(frame.state["velocity"][:2])),
               "left_wheel_rad_s": float(frame.state["wheel_rate"][0]),
               "right_wheel_rad_s": float(frame.state["wheel_rate"][1]),
               "usd_base_delta_m": position_error,
               "event_count": len(frame.events), "events": [dict(event) for event in frame.events],
               "render": {}}
        for (mode, path), (render_frame, view, projection, delta, retries) in zip(paths.items(), rendered):
            api = active[mode].viewport_api
            self.render_product[mode] = str(api.render_product_path)
            render = {"path": str(path.relative_to(self.output)), "sha256": sha256(path),
                      "camera_prim": str(api.camera_path), "render_product": str(api.render_product_path),
                      "hydra_frame_number": render_frame,
                      "hydra_view_matrix": None if view is None else np.asarray(view, dtype=float).tolist(),
                      "hydra_projection_matrix": None if projection is None else np.asarray(projection, dtype=float).tolist(),
                      "hydra_authored_view_max_abs_delta": delta, "discarded_stale_captures": retries}
            if mode in camera_rows:
                eye, target, offset_index = camera_rows[mode]
                render.update(eye_xyz_m=list(eye), target_xyz_m=list(target), camera_offset_index=offset_index)
            row["render"][mode] = render
        self.rows.append(row)
        if "overview" in active:
            self.windows.pop("overview").destroy()
        if first or index % self.fps == 0:
            print(f"Capture {frame.case_id}: frame {index}, tick {frame.tick}, t={frame.t_s:.3f}, {frame.phase}", flush=True)

    def finish(self):
        for window in self.windows.values():
            window.destroy()
        self.windows.clear()

    def write_ledger(self):
        columns = ["index", "tick", "t_s", "phase", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw",
                   "speed_m_s", "left_wheel_rad_s", "right_wheel_rad_s", "usd_base_delta_m", "event_count"]
        with (self.output / "frames.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.rows)
