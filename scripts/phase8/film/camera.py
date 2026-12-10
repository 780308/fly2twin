"""Stage-local camera, lighting and native RTX capture for the real-room patrol."""
import asyncio
import math

import numpy as np
from PIL import Image

from omni.kit.viewport.utility import create_viewport_window
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, Vt

from scene_common import require, sha256
from viewport import capture_file, gf_xyz, set_camera

ROOT = "/World/PhaseVIIIPresentation"
CAMERA = f"{ROOT}/FilmCamera"
ROOM = "/World/RealRoom/Surface"
FLOOR = "/World/Collision/Floor"
OBSTACLES = "/World/Collision/MeasuredObstacles"


def visibility(stage, path, visible):
    imageable = UsdGeom.Imageable.Get(stage, path)
    if imageable:
        imageable.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible)


def lights(stage):
    # Neutral broad fill keeps the measured color and creates soft wheel shadows.
    dome = UsdLux.DomeLight.Define(stage, f"{ROOT}/NeutralFill")
    dome.CreateIntensityAttr(375.)
    key = UsdLux.RectLight.Define(stage, f"{ROOT}/SoftKey")
    key.CreateIntensityAttr(6400.)
    key.CreateWidthAttr(2.2)
    key.CreateHeightAttr(1.5)
    set_camera(key.AddTransformOp(), [2.35, -1.65, 2.4], [1.18, -.72, .07])
    fill = UsdLux.RectLight.Define(stage, f"{ROOT}/SoftFill")
    fill.CreateIntensityAttr(3300.)
    fill.CreateWidthAttr(1.1)
    fill.CreateHeightAttr(.8)
    set_camera(fill.AddTransformOp(), [.26, -.36, 1.24], [1.18, -.86, .09])


class Surface:
    """Intersect camera sight lines with captured geometry in measured meters."""

    def __init__(self, stage):
        mesh = UsdGeom.Mesh.Get(stage, ROOM)
        self.triangles = mesh_triangles(mesh)
        self.lo = self.triangles.min(axis=1)
        self.hi = self.triangles.max(axis=1)

    def intersections(self, eye, target):
        delta = target - eye
        lo, hi = np.minimum(eye, target), np.maximum(eye, target)
        tri = self.triangles[np.all(self.hi >= lo, axis=1) & np.all(self.lo <= hi, axis=1)]
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        cross = np.cross(delta, e2)
        det = np.einsum("ij,ij->i", e1, cross)
        with np.errstate(divide="ignore", invalid="ignore"):
            b0 = np.einsum("ij,ij->i", eye - tri[:, 0], cross) / det
            q = np.cross(eye - tri[:, 0], e1)
            b1 = (q @ delta) / det
            t = np.einsum("ij,ij->i", e2, q) / det
        hit = (abs(det) > 1e-11) & (b0 >= 0) & (b1 >= 0) & (b0 + b1 <= 1) & (t > .003) & (t < .998)
        return sorted((t[hit] * np.linalg.norm(delta)).tolist())


def mesh_triangles(mesh):
    require(mesh, "Missing measured triangle mesh")
    faces = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    require(len(faces) and np.all(faces == 3), f"Expected triangles at {mesh.GetPath()}")
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    world = np.asarray(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    points_world = points @ world[:3, :3] + world[3, :3]
    return points_world[np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]


def collision_overlay(stage):
    """Use measured mesh edges to illustrate the floor/obstacle collision geometry."""
    UsdGeom.Xform.Define(stage, f"{ROOT}/Overlay")
    for path, name, color in ((FLOOR, "MeasuredFloor", (.10, .87, .88)),
                              (OBSTACLES, "MeasuredObstacles", (1., .43, .05))):
        triangles = mesh_triangles(UsdGeom.Mesh.Get(stage, path))
        center = triangles.mean(axis=1)
        local = ((center[:, 0] > .28) & (center[:, 0] < 2.08) & (center[:, 1] > -1.63) &
                 (center[:, 1] < .07) & (center[:, 2] < .81) & (center[:, 2] >= -.004))
        triangles = triangles[local]
        segments = triangles[:, [0, 1, 1, 2, 2, 0], :].reshape(-1, 2, 3)
        swap = np.lexsort((segments[:, :, 2], segments[:, :, 1], segments[:, :, 0]), axis=1)
        segments = np.unique(np.take_along_axis(segments, swap[:, :, None], axis=1), axis=0)
        # Visual-only lift keeps coplanar portions of the overlay legible.
        segments[:, :, 2] += .012
        curve = UsdGeom.BasisCurves.Define(stage, f"{ROOT}/Overlay/{name}")
        curve.CreateTypeAttr(UsdGeom.Tokens.linear)
        curve.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(segments.reshape(-1, 3).astype(np.float32)))
        curve.CreateCurveVertexCountsAttr([2] * len(segments))
        curve.CreateWidthsAttr([.0018])
        curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        curve.CreateDisplayColorAttr([Gf.Vec3f(*color)])


def rig(stage, width, height):
    stage.SetEditTarget(stage.GetSessionLayer())
    UsdGeom.Xform.Define(stage, ROOT)
    lights(stage)
    camera = UsdGeom.Camera.Define(stage, CAMERA)
    camera.CreateHorizontalApertureAttr(36.)
    camera.CreateVerticalApertureAttr(36. * height / width)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.015, 30.))
    op = camera.AddTransformOp()
    viewport = create_viewport_window("TUM Freiburg1 Room", width=width, height=height, camera_path=Sdf.Path(CAMERA))
    require(viewport, "Could not create the native Isaac viewport")
    viewport.viewport_api.resolution = (width, height)
    return camera, op, viewport


def framing(shot, anchor, t_s=0., segment_end_s=None):
    if "eye_xyz_m" in shot:
        eye = np.array(shot["eye_xyz_m"])
        target = np.array(shot["target_xyz_m"])
        if segment_end_s is not None and "eye_motion_m" in shot:
            fraction = np.clip((t_s - shot["start_s"]) / (segment_end_s - shot["start_s"]), 0., 1.)
            ease = fraction * fraction * (3. - 2. * fraction)
            eye = eye + ease * np.array(shot["eye_motion_m"])
        return eye, target
    return anchor + shot["eye_offset_m"], anchor + shot["target_offset_m"]


def subject_projection(render, look):
    robot_center = np.r_[look + [0., 0., .095], 1.]
    clip = robot_center @ np.asarray(render["hydra_view_matrix"]) @ np.asarray(render["hydra_projection_matrix"])
    require(clip[3] > 0., "The robot is behind the camera")
    return (clip[:2] / clip[3]).tolist()


async def capture(camera, op, viewport, path, width, height, eyes, focal, settle_frames, up=(0., 0., 1.)):
    eye, target = eyes
    camera.GetFocalLengthAttr().Set(focal)
    set_camera(op, eye, target, up)
    expected = np.asarray(camera.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse())
    api = viewport.viewport_api
    require(api.camera_path == camera.GetPath(), f"Wrong active camera {api.camera_path}")
    await asyncio.wait_for(api.wait_for_rendered_frames(settle_frames), timeout=85.)
    render_frame, view, projection, delta, retries = await capture_file(api, path, width, height, expected)
    return {
        "file": str(path.relative_to(path.parents[1])) if path.parent.name == "frames" else path.name,
        "sha256": sha256(path),
        "camera_prim": str(api.camera_path),
        "render_product": str(api.render_product_path),
        "hydra_frame_number": render_frame,
        "hydra_view_matrix": np.asarray(view).reshape(4, 4).tolist(),
        "hydra_projection_matrix": np.asarray(projection).reshape(4, 4).tolist(),
        "view_matrix_max_abs_delta": delta,
        "discarded_stale_captures": retries,
        "eye_xyz_m": eye.tolist(),
        "target_xyz_m": target.tolist(),
        "focal_mm": focal,
    }


async def previews(stage, config, output):
    width, height = config["capture_size_px"]
    camera, op, viewport = rig(stage, width, height)
    surface = Surface(stage)
    collision_overlay(stage)
    shots = {shot["name"]: shot for shot in config["shots"]}
    anchor = np.array([*config["local_lap_xy_m"][0], .013])
    receipts = []
    underside_fill = None
    try:
        for preview in config["previews"]:
            isolated = preview.get("isolate_robot", False)
            visibility(stage, ROOM, not isolated)
            if isolated and underside_fill is None:
                underside_fill = UsdLux.RectLight.Define(stage, f"{ROOT}/UndersideFill")
                underside_fill.CreateWidthAttr(.40)
                underside_fill.CreateHeightAttr(.36)
                set_camera(underside_fill.AddTransformOp(), [.90, -.83, -.31], [1.08, -.92, .01])
            if underside_fill:
                underside_fill.CreateIntensityAttr(340. if isolated else 0.)
            visibility(stage, f"{ROOT}/Overlay", preview.get("overlay", False))
            shot = shots[preview["shot"]] if "shot" in preview else preview
            eyes = framing(shot, anchor)
            path = output / f"{preview['name']}.png"
            row = await capture(camera, op, viewport, path, width, height, eyes, shot["focal_mm"], 9,
                                preview.get("up_xyz", (0., 0., 1.)))
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
            require(rgb.std() > 8, f"Blank or invalid screenshot {path}")
            row["rgb_std"] = float(rgb.std())
            row["room_mesh_visible"] = not isolated
            if not isolated:
                row["mesh_hits_before_robot_center_m"] = surface.intersections(eyes[0], anchor + [0., 0., .10])
            receipts.append(row)
            print(f"Captured static {path.name}, RGB std {rgb.std():.2f}, obstruction "
                  f"{row.get('mesh_hits_before_robot_center_m', 'room visually isolated')}", flush=True)
    finally:
        viewport.destroy()
    return receipts


class FilmCamera:
    def __init__(self, stage, config, output):
        self.width, self.height = config["capture_size_px"]
        self.camera, self.op, self.viewport = rig(stage, self.width, self.height)
        self.surface = Surface(stage)
        self.shots = config["shots"]
        self.home = np.array([*config["local_lap_xy_m"][0], .01])
        self.output = output / "frames"
        self.output.mkdir()
        self.previous_shot = None
        self.anchor = None
        self.previous_scene_time = None

    async def capture_at(self, frame, index):
        look = frame.state["pose"][:3]
        t_s = frame.t_s
        shot_index = max(i for i, shot in enumerate(self.shots) if t_s >= shot["start_s"])
        shot = self.shots[shot_index]
        cut = shot_index != self.previous_shot
        follow = self.home + shot.get("follow_weight", 1.) * (look - self.home)
        if cut:
            self.anchor = follow
        else:
            fraction = 1. - math.exp(-(t_s - self.previous_scene_time) / .16)
            self.anchor += fraction * (follow - self.anchor)
        end_s = self.shots[shot_index + 1]["start_s"] if shot_index + 1 < len(self.shots) else None
        eyes = framing(shot, self.anchor, t_s, end_s)
        hits = self.surface.intersections(eyes[0], look + [0., 0., .095])
        row = await capture(self.camera, self.op, self.viewport, self.output / f"{index:06}.png",
                            self.width, self.height, eyes, shot["focal_mm"], 10 if cut else 2)
        self.previous_shot, self.previous_scene_time = shot_index, t_s
        screen_xy = subject_projection(row, look)
        row.update({"shot": shot["name"], "shot_cut": cut, "room_mesh_hits_before_robot_center_m": hits,
                    "robot_center_ndc": screen_xy})
        return row

    def close(self):
        self.viewport.destroy()
