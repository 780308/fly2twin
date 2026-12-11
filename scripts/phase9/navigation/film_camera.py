"""Native multi-shot film of the live, solved route."""
import math

import numpy as np
from omni.kit.viewport.utility import create_viewport_window
from pxr import Gf, Sdf, UsdGeom, Vt

from camera import Surface, capture, lights, subject_projection, visibility

CAMERA = "/World/PhaseIXPresentation/PatrolCamera"
ACTUAL = "/World/PhaseIXPresentation/SolvedTrajectory"
PLANNED = "/World/PlannedPatrol"


class LongCamera:
    def __init__(self, stage, config, output, rows):
        self.stage, self.rows = stage, rows
        self.width, self.height = config["capture_size_px"]
        self.output = output / "frames"
        self.output.mkdir()
        stage.SetEditTarget(stage.GetSessionLayer())
        UsdGeom.Xform.Define(stage, "/World/PhaseIXPresentation")
        UsdGeom.Xform.Define(stage, "/World/PhaseVIIIPresentation")
        lights(stage)
        camera = UsdGeom.Camera.Define(stage, CAMERA)
        camera.CreateHorizontalApertureAttr(36.)
        camera.CreateVerticalApertureAttr(36. * self.height / self.width)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.015, 75.))
        self.camera, self.op = camera, camera.AddTransformOp()
        self.viewport = create_viewport_window("Fly2Twin King's Hall", width=self.width, height=self.height,
                                               camera_path=Sdf.Path(CAMERA))
        self.viewport.viewport_api.resolution = (self.width, self.height)
        self.surface = Surface(stage)
        self.route = np.asarray(config["local_lap_xy_m"])
        self.center = .5 * (self.route.min(axis=0) + self.route.max(axis=0))
        self.previous_shot = None
        self.anchor = None
        self.time = None
        self.eyes = None

    def actual_route(self):
        curve = UsdGeom.BasisCurves.Define(self.stage, ACTUAL)
        xyz = np.array([[row["x_m"], row["y_m"], row["z_m"] + .077] for row in self.rows[::18]], dtype="f4")
        curve.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(xyz))
        curve.CreateTypeAttr("linear")
        curve.CreateCurveVertexCountsAttr([len(xyz)])
        curve.CreateWidthsAttr([.035])
        curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        curve.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(.10, .82, .24)])

    async def capture_at(self, frame, index):
        look = frame.state["pose"][:3]
        phase = self.rows[-1]["phase"]
        shot = "overview" if frame.t_s < 5. else "arrival" if phase == "brake" else "follow"
        if shot == "follow" and frame.t_s >= 45.:
            shot = "follow_wide"
        cut = shot != self.previous_shot
        if cut:
            visibility(self.stage, PLANNED, shot == "overview")
            if shot == "arrival":
                self.actual_route()
        if self.anchor is None or cut:
            self.anchor = look.copy()
        else:
            ease = 1. - math.exp(-(frame.t_s - self.time) / .20)
            self.anchor += ease * (look - self.anchor)
        if shot in ("overview", "arrival"):
            eye = np.r_[self.center + [.45, -1.85], 6.15]
            target = np.r_[self.center + [.0, -.15], .05]
            focal = 15.
        elif shot == "follow":
            eye = self.anchor + np.array([.8, -.86, .59])
            target = self.anchor + np.array([.02, .04, .10])
            focal = 28.
        else:
            eye = self.anchor + np.array([.88, -1.04, .92])
            target = self.anchor + np.array([.00, .07, .12])
            focal = 25.
        reframed = cut or (shot in ("follow", "follow_wide") and index % 8 == 0)
        if reframed:
            self.eyes = eye, target
        eye, target = self.eyes
        image = self.output / f"{index:06}.png"
        settle_frames = 6 if cut else 3 if reframed else 1
        row = await capture(self.camera, self.op, self.viewport, image, self.width, self.height,
                            self.eyes, focal, settle_frames)
        hits = self.surface.intersections(eye, look + [0., 0., .095])
        row.update({"shot": shot, "shot_cut": cut, "camera_reframed_this_frame": reframed, "room_mesh_hits_before_robot_center_m": hits,
                    "robot_center_ndc": subject_projection(row, look)})
        self.time, self.previous_shot = frame.t_s, shot
        return row

    def close(self):
        self.viewport.destroy()
