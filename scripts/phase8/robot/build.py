"""Compose a portable visual Burger on the frozen dynamic links of the measured room."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from assets import BASE, FILES, REVISION, verify_assets


ROOT = "/World/DynamicRobot"
HIDE = ("Base/Chassis", "Base/SensorHousing", "LeftWheel/Tire", "RightWheel/Tire", "Support0/Contact")
# Linear-light preview finishes for the CAD, not measured factory photometry.
FINISHES = {
    "graphite": ((.054, .064, .074), .52, .12),
    "rubber": ((.021, .025, .027), .84, .0),
    "metal": ((.46, .52, .54), .34, .64),
    "board": ((.026, .15, .108), .50, .16),
    "amber": ((.70, .32, .045), .39, .22),
    "enamel": ((.78, .77, .65), .42, .14),
}


def read_stl(path):
    """Weld coincident STL vertices for adjacency; keep the original face coordinates."""
    data = path.read_bytes()
    count = int.from_bytes(data[80:84], "little")
    if len(data) != 84 + 50*count:
        raise ValueError(f"Invalid binary STL: {path}")
    raw = np.frombuffer(data, dtype=[("normal", "<f4", 3), ("points", "<f4", (3,3)), ("attribute", "<u2")], offset=84)
    _, first, ix = np.unique(raw["points"].reshape(-1, 3).round(4), axis=0,
                                 return_index=True, return_inverse=True)
    points = raw["points"].reshape(-1, 3)[first].astype(float)
    faces = ix.reshape(-1, 3)
    tri = points[faces]
    normals = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
    lengths = np.linalg.norm(normals, axis=1)
    good = lengths > 1e-10
    faces, normals = faces[good], normals[good] / lengths[good, None]
    i, j = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    graph = coo_matrix((np.ones(len(i), np.int8), (i,j)), shape=(len(points), len(points)))
    _, components = connected_components(graph, directed=False)
    return points, faces, normals, components


def color_groups(name, points, faces, components):
    groups = np.full(len(faces), "graphite", dtype="<U10")
    center = points[faces].mean(axis=1)
    for part in np.unique(components):
        vertices = points[components == part]
        lo, hi = vertices.min(0), vertices.max(0)
        mask = components[faces[:,0]] == part
        if "tire" in name:
            # The rim and outer tyre are separate watertight CAD shells.
            outer = hi[2] > 32.
            groups[mask] = "rubber" if outer else "metal"
            if not outer:
                marker = (center[:,2] > 7) & (abs(center[:,0]) < .28 * center[:,2])
                groups[mask & marker] = "amber"
        elif name == "burger_base.stl":
            if hi[0] - lo[0] > 128:
                groups[mask] = "amber" if lo[2] > 125 else "graphite"
            elif hi[2]-lo[2] > 22 and hi[0]-lo[0] < 9:
                groups[mask] = "metal"
            elif lo[2] > 48 and hi[2]-lo[2] < 4 and hi[0]-lo[0] > 30:
                groups[mask] = "board"
            elif hi[0]-lo[0] < 7 and hi[2]-lo[2] > 3:
                groups[mask] = "metal"
        elif name == "lds.stl":
            groups[mask & (center[:,2] > 6)] = "graphite"
            groups[mask & (center[:,2] > -5) & (center[:,2] < -1)] = "amber"
    return groups


def materials(stage):
    result = {}
    for name, (rgb, rough, metal) in FINISHES.items():
        path = "/World/BurgerAppearanceMaterials/" + name
        mat = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Preview")
        shader.CreateIdAttr("UsdPreviewSurface")
        for key, type_, value in (("diffuseColor", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*rgb)),
                                  ("roughness", Sdf.ValueTypeNames.Float, rough),
                                  ("metallic", Sdf.ValueTypeNames.Float, metal)):
            shader.CreateInput(key, type_).Set(value)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        result[name] = mat
    return result


def vector(element, attr):
    return np.array([float(v) for v in element.get(attr, "0 0 0").split()])


def build(scene, sources, package, description):
    verify_assets(sources)
    package.mkdir()
    # Preserve the complete set of relative USD dependencies and immutable replay inputs.
    for name in ("real_room.usda", "tsdf_visual.usdc", "dynamic_scene.usdc", "model.json", "burger_dynamics.usda",
                 "costmap.npz", "replay.json"):
        shutil.copy2(scene/name, package/name)
    cad = package/"robot_cad"
    shutil.copytree(sources, cad)
    for name in ("LICENSE-TurtleBot3", "turtlebot3_burger.urdf"):
        shutil.copy2(description/name, cad/name)
    cfg = json.loads((package/"model.json").read_text())
    urdf = ElementTree.parse(cad/"turtlebot3_burger.urdf")
    parts = (("base_link", "Base/Appearance/Chassis", None), ("base_scan", "Base/Appearance/Lidar", "scan_joint"),
             ("wheel_left_link", "LeftWheel/Appearance/Tire", "wheel_left_joint"),
             ("wheel_right_link", "RightWheel/Appearance/Tire", "wheel_right_joint"))
    base = Usd.Stage.Open(str(package/"real_room.usda"))
    stage = Usd.Stage.CreateNew(str(package/"robot_visual.usdc"))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    mats = materials(stage)
    for rel in HIDE:
        if not base.GetPrimAtPath(f"{ROOT}/{rel}").HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError(f"Physical link missing {rel}")
        UsdGeom.Imageable(stage.OverridePrim(f"{ROOT}/{rel}")).MakeInvisible()
    audit, all_points = {}, []
    for link, rel, joint_name in parts:
        visual = urdf.find(f"link[@name='${{namespace}}{link}']/visual")
        mesh_info = visual.find("geometry/mesh")
        fname = Path(mesh_info.attrib["filename"]).name
        points, faces, normals, components = read_stl(cad/fname)
        groups = color_groups(fname, points, faces, components)
        points *= vector(mesh_info, "scale")
        offset = vector(visual.find("origin"), "xyz")
        visual_rpy = vector(visual.find("origin"), "rpy")
        body_offset = np.zeros(3)
        if joint_name:
            joint = urdf.find(f"joint[@name='${{namespace}}{joint_name}']/origin")
            visual_rpy += vector(joint, "rpy")
            if link == "base_scan":
                offset += vector(joint, "xyz")
            else:
                body_offset = vector(joint, "xyz")
        if np.linalg.norm(visual_rpy) > 1e-9:
            raise ValueError(f"Re-evaluate CAD-to-physical link orientation for {link}")
        points += offset
        parent = rel.split("/")[0]
        stage.OverridePrim(ROOT + "/" + parent)
        UsdGeom.Xform.Define(stage, f"{ROOT}/{parent}/Appearance")
        mesh = UsdGeom.Mesh.Define(stage, f"{ROOT}/{rel}")
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype("f")))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype(np.int32)))
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype("f")))
        mesh.SetNormalsInterpolation("uniform")
        mesh.CreateExtentAttr([Gf.Vec3f(*points.min(0)), Gf.Vec3f(*points.max(0))])
        binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
        binding.Bind(mats["graphite"])
        for finish in np.unique(groups):
            indices = np.flatnonzero(groups == finish).astype(np.int32)
            subset = binding.CreateMaterialBindSubset(finish, Vt.IntArray.FromNumpy(indices))
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(mats[finish])
        binding.SetMaterialBindSubsetsFamilyType("partition")
        all_points.append(points+body_offset)
        audit[rel] = {"source": fname, "faces": len(faces), "local_bounds_m": [points.min(0).tolist(),points.max(0).tolist()],
                      "rigid_parent": f"{ROOT}/{parent}"}
    # The upstream URDF gives the rear support no visual. Shade the matching
    # passive 6-mm spherical support on its own solved link; its CAD bracket stays on Base.
    stage.OverridePrim(ROOT + "/Support0")
    UsdGeom.Xform.Define(stage, ROOT + "/Support0/Appearance")
    ball = UsdGeom.Sphere.Define(stage, ROOT+"/Support0/Appearance/Ball")
    ball.CreateRadiusAttr(cfg["supports"][0]["radius_m"])
    UsdShade.MaterialBindingAPI.Apply(ball.GetPrim()).Bind(mats["metal"])
    stage.GetRootLayer().Save()
    world = Usd.Stage.CreateNew(str(package/"robot_patrol_real_scene.usda"))
    world.GetRootLayer().subLayerPaths = ["robot_visual.usdc","real_room.usda"]
    world.SetDefaultPrim(world.GetPrimAtPath("/World"))
    UsdGeom.SetStageUpAxis(world, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(world, 1.)
    world.GetRootLayer().Save()
    combined = np.concatenate(all_points)
    info = {"revision": REVISION, "url": BASE, "source_sha256": FILES, "sources": audit,
            "visual_max_upright_xy_radius_m": float(np.linalg.norm(combined[:,:2],axis=1).max()),
            "visual_bounds_in_base_m": [combined.min(0).tolist(), combined.max(0).tolist()],
            "collider_upright_radius_m":cfg["envelope_radius_m"],"visual_support_radius_m":ball.GetRadiusAttr().Get()}
    (package/"robot_geometry.json").write_text(json.dumps(info,indent=2)+"\n")
    lines = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  ./{path.relative_to(package)}\n"
             for path in sorted(package.rglob("*")) if path.is_file()]
    (package/"inputs.sha256").write_text("".join(lines))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for argument in ("scene","sources","package"):
        p.add_argument(argument,type=Path)
    args=p.parse_args()
    desc=Path(__file__).resolve().parents[3]/"study/phase6/2026-12-08/P0_robot_model/robot_description"
    build(args.scene.resolve(),args.sources.resolve(),args.package.resolve(),desc)
