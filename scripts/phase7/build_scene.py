"""Compose a local meter/Z-up S20 project around the immutable Phase VI scene."""
import math
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, Vt

sys.path.insert(0, str(Path(__file__).parent))
from scene_common import ROOT, OUTPUT, get_json, put_json, require, run_kit_task

VISUAL = "/World/Visual"
GUIDES = "/World/NavigationEvidence"
COLLISION = "/World/Collision"
PATROL_EYE = (8.2, -10.6, 4.7)
PATROL_TARGET = (5.3, -7.50, .02)


def tag(obj, role):
    obj.GetPrim().CreateAttribute("fly2twin:role", Sdf.ValueTypeNames.String).Set(role)
    return obj


def make_extent(obj, points):
    obj.CreateExtentAttr([Gf.Vec3f(*points.min(axis=0).tolist()), Gf.Vec3f(*points.max(axis=0).tolist())])


def surface(stage, path, points, triangles, color):
    obj = UsdGeom.Mesh.Define(stage, path)
    obj.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    obj.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles), 3, dtype=np.int32)))
    obj.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(triangles.astype(np.int32).ravel()))
    obj.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    obj.CreateDoubleSidedAttr(True)
    if np.ndim(color) == 1:
        obj.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    else:
        primvar = obj.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform)
        primvar.Set(Vt.Vec3fArray.FromNumpy(color.astype(np.float32)))
    make_extent(obj, points[triangles.ravel()])
    return obj


def points(stage, path, xyz, width, color, note):
    obj = UsdGeom.Points.Define(stage, path)
    obj.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(xyz.astype(np.float32)))
    obj.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.full(len(xyz), width, dtype=np.float32)))
    obj.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    make_extent(obj, xyz)
    return tag(obj, note)


def curves(stage, path, parts, width, color, note):
    if isinstance(parts, np.ndarray):
        xyz = parts.reshape(-1, 3).astype(np.float32)
        counts = np.full(len(parts), parts.shape[1], dtype=np.int32)
    else:
        xyz = np.concatenate(parts).astype(np.float32)
        counts = np.array([len(part) for part in parts], dtype=np.int32)
    obj = UsdGeom.BasisCurves.Define(stage, path)
    obj.CreateTypeAttr(UsdGeom.Tokens.linear)
    obj.CreateCurveVertexCountsAttr(Vt.IntArray.FromNumpy(counts))
    obj.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(xyz))
    obj.CreateWidthsAttr([width])
    obj.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    obj.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    make_extent(obj, xyz)
    return tag(obj, note)


def camera(stage, name, origin, target, focal=40.):
    cam = UsdGeom.Camera.Define(stage, f"/World/Cameras/{name}")
    transform = Gf.Matrix4d(1.).SetLookAt(Gf.Vec3d(*origin), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
    cam.AddTransformOp().Set(transform)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(36.)
    cam.CreateVerticalApertureAttr(22.5)
    cam.CreateClippingRangeAttr(Gf.Vec2f(.03, 90.))
    return str(cam.GetPath())


def author_obstacles(stage, data, ceiling_cut):
    vertices = data["obstacle_v"]
    faces = data["obstacle_f"]
    height = vertices[faces, 2].mean(axis=1)
    # Partition the existing triangles for a cutaway; no triangle is moved or generated.
    upper = vertices[faces, 2].min(axis=1) >= ceiling_cut
    palette = np.clip((height+0.06)/1.25, 0, 1)
    colors = np.array([.26, .33, .40]) + palette[:, None]*np.array([.23, .20, .16])
    lower = surface(stage, f"{VISUAL}/MeasuredObstacleCutaway", vertices, faces[~upper], colors[~upper])
    high = surface(stage, f"{VISUAL}/MeasuredObstacleOverhead", vertices, faces[upper], colors[upper])
    tag(lower, "Measured LiDAR obstacle voxel boundary, lower presentation subset")
    tag(high, "Measured LiDAR obstacle voxel boundary, retained overhead subset")
    high.MakeInvisible()
    return dict(lower_triangles_n=int((~upper).sum()), upper_triangles_n=int(upper.sum()))


def author_diagnostics(stage, data):
    for name, color in (("Free", (.15, .66, .36)), ("Occupied", (.83, .12, .13)), ("Unknown", (.28, .38, .57))):
        part = points(stage, f"{GUIDES}/PhaseVICostmap/{name}", data[f"map_{name}"] + [0., 0., .018],
                      .042, color, f"{name} diagnostic markers on the 10 cm Phase VI costmap")
        part.GetPrim().CreateAttribute("fly2twin:visualizationDatum", Sdf.ValueTypeNames.String).Set(
            "Exact support collision height where present; archival floor plane as graphic datum elsewhere")
    UsdGeom.Xform.Get(stage, f"{GUIDES}/PhaseVICostmap").MakeInvisible()
    guards = data["unknown_guard"]
    # Shorter border dashes are rendered separately from all measured meshes.
    dash = guards[:, 0:1] + (guards - guards[:, 0:1])*np.array([.18, .82])[None, :, None]
    guard = curves(stage, f"{GUIDES}/virtual_unknown_guard", dash + [0., 0., .034], .023,
                   (1., .45, .045), "Virtual Unknown guard along Free–Unknown edges, display guide")
    guard.GetPrim().CreateAttribute("fly2twin:virtualUnknownGuard", Sdf.ValueTypeNames.Bool).Set(True)
    guard.GetPrim().CreateAttribute("fly2twin:policy", Sdf.ValueTypeNames.String).Set(
        "Phase VI MapGuard rejects Unknown using costmap.npz; geometry here is visual only")

    for name in ("closed_loop", "straight", "turn", "narrow"):
        planned = data[f"route_{name}"]
        route = curves(stage, f"{GUIDES}/PlannedPhaseVI/{name}", [planned + [0., 0., .025]],
                       .021, (.08, .9, .72), "Historical Phase VI planned XY projected onto the measured collision surface")
        if name != "closed_loop":
            route.MakeInvisible()
    actual = curves(stage, f"{GUIDES}/ActualPhysXPhaseVI/closed_loop_ground_projection",
                    [data["history_closed_loop_ground"] + [0., 0., .047]], .016, (.97, .27, .60),
                    "Historical Phase VI PhysX readback XY projected onto the S20 collision top")
    actual.GetPrim().CreateAttribute("fly2twin:sourcePhase", Sdf.ValueTypeNames.String).Set("VI")
    raw = curves(stage, f"{GUIDES}/ActualPhysXPhaseVI/closed_loop_exact_base_link",
                 [data["history_closed_loop_base"]], .012, (.97, .27, .60),
                 "Historical Phase VI recorded three-dimensional positions of robot base link")
    raw.MakeInvisible()


def run():
    stage = Usd.Stage.CreateNew(str(ROOT))
    stage.GetRootLayer().subLayerPaths = ["phase6_measured_scene.usdc"]
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    require(UsdGeom.Imageable.Get(stage, f"{COLLISION}/Floor"), "Missing measured floor")
    # Guide purpose controls rendering only. Both original collider schemas stay enabled.
    UsdGeom.Imageable.Get(stage, COLLISION).CreatePurposeAttr(UsdGeom.Tokens.guide)
    coord = get_json(OUTPUT / "coordinates.json")
    world = stage.GetDefaultPrim()
    transform = np.asarray(coord["T_map_from_fastlio_camera_init"])
    world.CreateAttribute("fly2twin:TWorldFromFASTLIO", Sdf.ValueTypeNames.Matrix4d).Set(
        Gf.Matrix4d(*transform.T.ravel().tolist()))
    world.CreateAttribute("fly2twin:worldFrame", Sdf.ValueTypeNames.String).Set(
        "S20 Floor 9 Phase V/VI map, Livox MID-360 and FAST-LIO meters, IMU gravity")
    world.CreateAttribute("fly2twin:measuredGravityWorldMps2", Sdf.ValueTypeNames.Double3).Set(
        Gf.Vec3d(*coord["gravity_map_m_s2"]))
    UsdGeom.Xform.Define(stage, GUIDES)
    UsdGeom.Xform.Define(stage, f"{GUIDES}/PhaseVICostmap")
    UsdGeom.Xform.Define(stage, f"{GUIDES}/PlannedPhaseVI")
    UsdGeom.Xform.Define(stage, f"{GUIDES}/ActualPhysXPhaseVI")
    preflight = get_json(OUTPUT / "scene_preflight.json")
    model = get_json(OUTPUT / "model.json")
    closed_loop = get_json(OUTPUT / "replay.json")["cases"][0]
    xy_and_floor = preflight["routes"]["closed_loop"]["waypoints_xyz_m"][0]
    spawn = [xy_and_floor[0], xy_and_floor[1], xy_and_floor[2] + model["base_height_m"] + .003]
    yaw = closed_loop["start_yaw_rad"]
    translate, orient = UsdGeom.Xformable.Get(stage, "/World/DynamicRobot").GetOrderedXformOps()
    translate.Set(Gf.Vec3d(*spawn))
    orient.Set(Gf.Quatf(math.cos(yaw/2), Gf.Vec3f(0., 0., math.sin(yaw/2))))
    with np.load(OUTPUT / "assembly_inputs.npz") as data:
        tag(surface(stage, f"{VISUAL}/MeasuredFloor", data["floor_v"], data["floor_f"], (.32, .39, .42)),
            "Presentation copy of repeat-supported S20 collision floor")
        partition = author_obstacles(stage, data, preflight["visual_cut_world_z_m"])
        original = UsdGeom.Points.Get(stage, f"{VISUAL}/SurveyPoints")
        require(np.array_equal(np.asarray(original.GetPointsAttr().Get()), data["lidar"]),
                "Inherited SurveyPoints differ from audited LiDAR returns")
        original.MakeInvisible()
        tag(original, "Registered metric LiDAR survey returns in S20 Map coordinates; RGB registration is unavailable")
        author_diagnostics(stage, data)
    paths = {
        "global": camera(stage, "Global", (24., -23., 23.), (6.4, -5.0, .4), 33.),
        "patrol": camera(stage, "Patrol", PATROL_EYE, PATROL_TARGET, 51.),
        "robot": camera(stage, "RobotAndFloor", (4.25, -7.82, .55), (4.98, -7.47, .055), 35.),
        "map": camera(stage, "NearGroundMap", (5.53, -8.43, 6.10), (5.53, -7.53, -.05), 50.),
        "lidar": camera(stage, "Lidar", (23., -23., 22.), (6., -4., .80), 36.),
    }
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    dome.CreateIntensityAttr(375.)
    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Key")
    sun.CreateIntensityAttr(2200.)
    sun.CreateAngleAttr(7.)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(31., -33., -18.))
    stage.GetRootLayer().customLayerData = {
        "cameraSettings": {"boundCamera": paths["patrol"],
                           "Perspective": {"position": Gf.Vec3d(*PATROL_EYE),
                                           "target": Gf.Vec3d(*PATROL_TARGET)}}
    }
    stage.GetRootLayer().Save()
    put_json(OUTPUT / "composition.json", {
        "stage": ROOT.name, "base_sublayer": "phase6_measured_scene.usdc", "robot_sublayer": "burger_dynamics.usda",
        "collision_visibility_purpose": "guide; original mesh collision schemas retained",
        "visual_obstacle_triangle_partition": partition, "cameras": paths,
        "authored_initial_base_xyz_m": spawn, "authored_initial_yaw_rad": yaw,
        "visualization": {"planned": "green", "historical_PhysX": "magenta", "virtual_unknown_guard": "amber dashes",
                          "PhaseVICostmap": {"Free": "green", "Occupied": "red", "Unknown": "slate blue"}}
    })


run_kit_task(run, "assembly")
