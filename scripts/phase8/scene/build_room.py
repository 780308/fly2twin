"""Build the measured TUM room visual layer and a portable Phase VI stage."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def open_tsdf(path):
    # The archived Open3D RGB8/Float64 surface has packed triangular faces.
    with path.open("rb") as stream:
        header = []
        for i in range(100):
            line = stream.readline().decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break
        properties = [s for s in header if s.startswith("property ")]
        axes = ("x", "y", "z", "nx", "ny", "nz")
        channels = ("red", "green", "blue")
        expected = (["property double " + a for a in axes] + ["property uchar " + c for c in channels]
                    + ["property list uchar uint vertex_indices"])
        if header[:2] != ["ply", "format binary_little_endian 1.0"] or properties != expected:
            raise ValueError(f"Unexpected Open3D RGB8 PLY schema: {path}")
        nv, nf = (int(s.split()[-1]) for s in header if s.startswith("element "))
        v = np.fromfile(stream, dtype=[(a, "<f8") for a in axes] + [(c, "u1") for c in channels], count=nv)
        f = np.fromfile(stream, dtype=[("count", "u1"), ("vertices", "<u4", (3,))], count=nf)
        if len(v) != nv or len(f) != nf or stream.read(1) or np.any(f["count"] != 3) or f["vertices"].max() >= nv:
            raise ValueError(f"Corrupt triangular TSDF: {path}")
    xyz = np.column_stack([v[a] for a in axes[:3]]).astype("f4")
    normal = np.column_stack([v[a] for a in axes[3:]]).astype("f4")
    rgb = np.column_stack([v[c] for c in channels])
    return xyz, normal, rgb, np.array(f["vertices"], dtype="i4")


def write_surface(path, xyz, normal, rgb, tris):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.Xform.Define(stage, "/World/RealRoom")
    mesh = UsdGeom.Mesh.Define(stage, "/World/RealRoom/Surface")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(xyz))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tris), 3, dtype="i4")))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(tris.ravel()))
    mesh.CreateExtentAttr([Gf.Vec3f(*xyz.min(0).tolist()), Gf.Vec3f(*xyz.max(0).tolist())])
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normal))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    gamma = rgb.astype("f4") / 255.
    linear = np.where(gamma <= .04045, gamma / 12.92, ((gamma + .055) / 1.055) ** 2.4).astype("f4")
    mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(linear))
    mat = UsdShade.Material.Define(stage, "/World/RealRoom/SurveyColor")
    shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Diffuse"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.94)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.)
    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.025))
    color = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("VertexColor"))
    color.CreateIdAttr("UsdPrimvarReader_float3")
    color.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
    color_output = color.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_output)
    surface = shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surface)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()


def build(work, out):
    out.mkdir(parents=True, exist_ok=False)
    capture = work / "phase2_20261201/m6_public_rgbd_01"
    package = work / "phase6_20261208/p2_exec_01"
    source = capture / "survey/registered_rgbd_tsdf.ply"
    xyz, normal, rgb, faces = open_tsdf(source)
    for name in ("burger_dynamics.usda", "dynamic_scene.usdc", "model.json", "costmap.npz", "replay.json"):
        shutil.copyfile(package / name, out / name)
    write_surface(out / "tsdf_visual.usdc", xyz, normal, rgb, faces)
    stage = Usd.Stage.CreateNew(str(out / "real_room.usda"))
    stage.GetRootLayer().subLayerPaths = ["tsdf_visual.usdc", "dynamic_scene.usdc"]
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    for path in ("/World/Collision", "/World/Visual/SurveyPoints"):
        geom = UsdGeom.Imageable(stage.GetPrimAtPath(path))
        if not geom:
            raise ValueError(f"Missing source geometry {path}")
        geom.MakeInvisible()
    stage.GetRootLayer().Save()
    report = {"source": str(source.resolve()), "source_sha256": digest(source), "vertices": len(xyz),
              "triangles": len(faces), "bounds_m": [xyz.min(0).tolist(), xyz.max(0).tolist()],
              "rgb_percentiles_1_50_99": np.percentile(rgb, [1,50,99],axis=0).tolist(),
              "input_physics_package": str(package.resolve()),
              "files": {p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file()}}
    (out / "scene_build.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("work", type=Path)
    args.add_argument("new_output", type=Path)
    a = args.parse_args()
    build(a.work.resolve(), a.new_output.resolve())
