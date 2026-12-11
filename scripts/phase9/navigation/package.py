"""Compose new measured collision layers with the archived Phase VIII Burger USD."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/phase8/scene"))
from build_room import open_tsdf


def text(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stage_at(path):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    return stage


def mesh_at(stage, path, points, faces):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype("f4")))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype="i4")))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype("i4").ravel()))
    mesh.CreateExtentAttr([Gf.Vec3f(*points.min(0).tolist()), Gf.Vec3f(*points.max(0).tolist())])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    return mesh


def compact(points, faces):
    vertices, remap = np.unique(faces, return_inverse=True)
    return points[vertices], remap.reshape(-1, 3)


def write_scan(path, points, faces, uv):
    stage = stage_at(path)
    UsdGeom.Xform.Define(stage, "/World/RealRoom")
    mesh = mesh_at(stage, "/World/RealRoom/Surface", points, faces)
    mesh.CreateDoubleSidedAttr(True)
    # The source GLB uses a top-left image origin; USD st uses bottom-left.
    uv = uv.copy()
    uv[:, 1] = 1. - uv[:, 1]
    coords = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    coords.Set(Vt.Vec2fArray.FromNumpy(uv))
    mat = UsdShade.Material.Define(stage, "/World/RealRoom/ScanMaterial")
    shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Preview"))
    shader.CreateIdAttr("UsdPreviewSurface")
    texture = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Texture"))
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./scan_texture.jpg"))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    uv_reader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("UV"))
    uv_reader.CreateIdAttr("UsdPrimvarReader_float2")
    uv_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        uv_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
    color = texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.06))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.9)
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()


def write_collision(path, floor_points, floor_faces, obstruction_points, obstruction_faces):
    stage = stage_at(path)
    UsdGeom.Xform.Define(stage, "/World/Collision").MakeInvisible()
    paths = (("/World/Collision/Floor", floor_points, floor_faces),
             ("/World/Collision/MeasuredObstacles", obstruction_points, obstruction_faces))
    for prim_path, points, faces in paths:
        mesh = mesh_at(stage, prim_path, points, faces)
        mesh.CreateDoubleSidedAttr(True)
    stage.GetRootLayer().Save()


def tum_collision(source, observed):
    xyz, normal, colors, faces = open_tsdf(source)
    tri = xyz[faces]
    z = tri[..., 2]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    up = cross[:, 2] >= np.cos(np.deg2rad(15.)) * lengths
    near_floor = (abs(z) <= .05).all(axis=1) & up & (lengths > 1e-10)
    obstacle = ~near_floor & (z.max(axis=1) > .025) & (z.min(axis=1) <= .25) & (lengths > 1e-10)
    # A continuous wheel surface follows the frozen z=0 plane only where
    # horizontal floor return evidence repeats. Preserve TSDF obstacles separately.
    origin, cell = observed["grid_origin_m"][:2], float(observed["resolution_m"])
    cells = np.argwhere(observed["floor_evidence_frames"] >= 3)
    corner_offsets = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    xy = (cells[:, None] + corner_offsets) * cell + origin
    vertices, inverse = np.unique(xy.reshape(-1, 2), axis=0, return_inverse=True)
    floor_points = np.column_stack((vertices, np.zeros(len(vertices))))
    floor_faces = inverse.reshape(-1, 4)[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    obs_points, obs_faces = compact(xyz, faces[obstacle])
    return floor_points, floor_faces, obs_points, obs_faces


def route_overlay(path, points):
    stage = stage_at(path)
    geometry = UsdGeom.BasisCurves.Define(stage, "/World/PlannedPatrol")
    xyz = np.column_stack((points, np.full(len(points), .09)))
    geometry.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(xyz.astype("f4")))
    geometry.CreateTypeAttr("linear")
    geometry.CreateCurveVertexCountsAttr([len(points)])
    geometry.CreateWidthsAttr([.025])
    geometry.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    geometry.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(.04, .55, .75)])
    geometry.MakeInvisible()
    stage.GetRootLayer().Save()


def run(args):
    out = args.output
    out.mkdir()
    archived = args.phase8_package
    for name in ("robot_visual.usdc", "burger_dynamics.usda", "dynamic_scene.usdc", "model.json", "robot_geometry.json"):
        shutil.copy2(archived / name, out / name)
    shutil.copy2(args.map / "conservative_navigation_map.npz", out / "costmap.npz")
    route_record = json.loads(args.route.read_text())
    points = np.asarray(route_record["waypoints_xy_m"])
    shutil.copy2(args.route, out / "route.json")
    replay = json.loads((archived / "replay.json").read_text())
    replay.update({"name": args.scene, "scene": args.scene, "source_layers": ["measured_collision.usdc"], "cases": []})
    if args.scene == "castle":
        with np.load(args.map / "scan_geometry.npz") as scan:
            vertices = scan["vertices"]
            write_scan(out / "survey_visual.usdc", vertices, scan["faces"], scan["uv"])
            fp, ff = compact(vertices, scan["physical_floor_faces"])
            op, of = compact(vertices, scan["physical_obstacle_faces"])
        shutil.copy2(args.map / "scan_texture.jpg", out / "scan_texture.jpg")
        with np.load(args.map / "observed_scan_map.npz") as observed:
            grid, cell, origin = observed["floor_z_m"], float(observed["resolution_m"]), observed["grid_origin_m"]
            ij = np.floor((points[0] - origin) / cell).astype(int)
            start_height = float(grid[tuple(ij)])
        if not np.isfinite(start_height):
            raise ValueError("Start lacks a measured floor height")
        replay["gravity_m_s2"] = [0., 0., -9.81]
        replay["floor_plane_z"] = [0., 0., start_height]
    else:
        shutil.copy2(archived / "tsdf_visual.usdc", out / "survey_visual.usdc")
        with np.load(args.map / "observed_free_map.npz") as observed:
            fp, ff, op, of = tum_collision(args.tsdf, observed)
    write_collision(out / "measured_collision.usdc", fp, ff, op, of)
    route_overlay(out / "route_overlay.usdc", points)
    stage = stage_at(out / f"{args.scene}_patrol.usda")
    stage.GetRootLayer().subLayerPaths = ["robot_visual.usdc", "route_overlay.usdc", "survey_visual.usdc",
                                          "measured_collision.usdc", "dynamic_scene.usdc"]
    old_survey = UsdGeom.Imageable(stage.GetPrimAtPath("/World/Visual/SurveyPoints"))
    if old_survey:
        old_survey.MakeInvisible()
    if args.scene == "castle":
        scene = stage.GetPrimAtPath("/World/PhaseVIPhysics")
        if not scene:
            raise ValueError("Frozen Phase VIII PhysX scene was not found")
        scene.GetAttribute("physics:gravityDirection").Set(Gf.Vec3f(0., 0., -1.))
        scene.GetAttribute("physics:gravityMagnitude").Set(9.81)
    stage.GetRootLayer().Save()
    text(out / "replay.json", replay)
    text(out / "package_receipt.json", {"scene": args.scene, "stage": stage.GetRootLayer().identifier,
                                       "floor_triangles": len(ff), "obstacles_triangles": len(of),
                                       "phase8_robot_package": str(archived), "waypoints": len(points),
                                       "map_summary_sha256": sha(args.map / "map_summary.json"),
                                       "sha256": {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}})
    for path in ("/World/Collision/Floor", "/World/Collision/MeasuredObstacles", "/World/DynamicRobot"):
        if not stage.GetPrimAtPath(path):
            raise ValueError(f"Stage composition missing {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["tum", "castle"])
    for name in ("phase8_package", "map", "route", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--tsdf", type=Path)
    run(parser.parse_args())
