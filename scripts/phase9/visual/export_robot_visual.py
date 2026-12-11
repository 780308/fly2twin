"""Export the authored CAD and per-face colors in rigid-body coordinates for compositing."""

import argparse
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdShade


ROOT = "/World/DynamicRobot"
LINKS = ("Base", "LeftWheel", "RightWheel", "Support0")


def color(prim):
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    shader = UsdShade.Shader.Get(prim.GetStage(), material.GetPath().AppendChild("Preview"))
    rgb = shader.GetInput("diffuseColor").Get()
    if rgb is None:
        raise ValueError(f"Missing painted CAD material on {prim.GetPath()}")
    return np.asarray(rgb, dtype=np.float32)


def extract(stage_path, output):
    stage = Usd.Stage.Open(str(stage_path))
    cache = UsdGeom.XformCache()
    arrays = {}
    for link in LINKS:
        rigid = stage.GetPrimAtPath(f"{ROOT}/{link}")
        group = stage.GetPrimAtPath(f"{ROOT}/{link}/Appearance")
        body_to_world = cache.GetLocalToWorldTransform(rigid)
        for prim in group.GetChildren():
            part = prim.GetName()
            transform = np.asarray(cache.GetLocalToWorldTransform(prim) * body_to_world.GetInverse())
            if prim.IsA(UsdGeom.Sphere):
                sphere = UsdGeom.Sphere(prim)
                if not np.array_equal(transform[:3, :3], np.eye(3)):
                    raise ValueError("The supported ball must have an unscaled transform")
                arrays[f"{link}_{part}_ball"] = np.r_[transform[3, :3], sphere.GetRadiusAttr().Get()]
                arrays[f"{link}_{part}_color"] = color(prim)[None]
            else:
                mesh = UsdGeom.Mesh(prim)
                points = np.asarray(mesh.GetPointsAttr().Get())
                faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
                if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
                    raise ValueError("CAD part contains non-triangles")
                arrays[f"{link}_{part}_points"] = (points @ transform[:3, :3] + transform[3, :3]).astype("f4")
                arrays[f"{link}_{part}_faces"] = faces.astype("i4")
                rgb = np.repeat(color(prim)[None], len(faces), axis=0)
                for subset in UsdGeom.Subset.GetGeomSubsets(mesh, UsdGeom.Tokens.face, "materialBind"):
                    rgb[np.asarray(subset.GetIndicesAttr().Get())] = color(subset.GetPrim())
                arrays[f"{link}_{part}_color"] = rgb
    output.mkdir()
    np.savez(output / "cad_parts.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.stage, args.output)
