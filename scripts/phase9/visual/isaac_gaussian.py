"""Compose the T2 Gaussian visual layer over the frozen TUM robot and collision USD."""

import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
from usd_convert_gsplat import read_ply, write_gaussian_splat_usd

sys.path.insert(0, "/scripts/phase7")
from scene_common import OUTPUT, put_json, require, run_kit_task, sha256


BASE = Path("/baseline")
EXPORT = Path("/export")
GAUSSIAN = "/World/Visual/PhaseIXGaussian"
ROOM = "/World/RealRoom/Surface"


def physics_prims(stage):
    records = {}
    seconds = Usd.TimeCode.Default()
    for prim in stage.Traverse():
        apis = prim.GetAppliedSchemas()
        api = any(name.startswith(("Physics", "Physx")) for name in apis)
        if api or prim.IsA(UsdPhysics.Joint) or prim.IsA(UsdPhysics.Scene):
            records[str(prim.GetPath())] = {
                "schemas": apis,
                "type": prim.GetTypeName(),
                "world": np.array(UsdGeom.XformCache(seconds).GetLocalToWorldTransform(prim)).tolist(),
            }
    return records


def assemble():
    identity = json.loads((EXPORT / "scene.json").read_text())
    source = EXPORT / identity["preferred_model"]["path"]
    require(identity["world_from_normalized"] == {"center": [0., 0., 0.], "meters_per_unit": 1.}, "T2 not in source survey metres")
    require(identity["world_up"] == [0., 0., 1.] and identity["preferred_model"]["sh_degree"] == 3, "T2 wrong up or degree")
    scan = read_ply(str(source))
    require(scan.f_rest.shape[1] == 45 and len(scan.positions) == identity["gaussian_count"], "Incomplete T2 PLY")
    output = OUTPUT / "package"
    output.mkdir()
    baseline = json.loads((BASE / "package_receipt.json").read_text())
    for name, sha in baseline["sha256"].items():
        require(sha256(BASE / name) == sha, f"Baseline hash changed for {name}")
        shutil.copy2(BASE / name, output / name)
    layer = output / "gaussian_visual.usdc"
    write_gaussian_splat_usd(scan, str(layer), source_file=str(source), prim_name="PhaseIXGaussian", up_axis="Z")
    root = output / "tum_gaussian_patrol.usda"
    shutil.copy2(output / "tum_patrol.usda", root)
    original = Usd.Stage.Open(str(output / "tum_patrol.usda"))
    stage = Usd.Stage.Open(str(root))
    UsdGeom.Imageable.Get(stage, ROOM).MakeInvisible()
    prim = stage.DefinePrim(GAUSSIAN)
    prim.GetReferences().AddReference(f"./{layer.name}", "/PhaseIXGaussian")
    prim.CreateAttribute("fly2twin:sourcePlySha256", Sdf.ValueTypeNames.String, custom=True).Set(sha256(source))
    stage.GetRootLayer().Save()
    del prim, stage
    stage = Usd.Stage.Open(str(root))
    gaussian = stage.GetPrimAtPath(GAUSSIAN)
    require(gaussian.GetTypeName() == "ParticleField3DGaussianSplat", "Packed data did not reopen as native Gaussian")
    require(gaussian.GetAttribute("radiance:sphericalHarmonicsDegree").Get() == 3, "Native Gaussian lost SH3")
    require(UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1., "Wrong stage axes or scale")
    require(UsdGeom.XformCache().GetLocalToWorldTransform(gaussian) == Gf.Matrix4d(1.), "Unexpected Gaussian transform")
    loaded = np.asarray(gaussian.GetAttribute("positions").Get())
    require(np.array_equal(loaded, scan.positions), "PLY to USD changed Gaussian positions")
    previous_physics = physics_prims(original)
    require(physics_prims(stage) == previous_physics, "Composed collision or robot prim state changed")
    require(UsdGeom.Imageable.Get(stage, ROOM).ComputeVisibility() == UsdGeom.Tokens.invisible, "TSDF still enabled in view")
    require(UsdGeom.Imageable(gaussian).ComputeVisibility() == UsdGeom.Tokens.inherited, "Gaussian hidden")
    files = {path.name: sha256(path) for path in sorted(output.iterdir())}
    put_json(output / "package_receipt.json", dict(baseline, stage=root.name, gaussian_visual_prim=GAUSSIAN,
                                                  gaussian_visual_layer=layer.name, sha256=files))
    put_json(OUTPUT / "composition_receipt.json", {
        "engine": "Isaac Sim 6.0.0 native ParticleField3DGaussianSplat USD converter",
        "gaussian_prim": GAUSSIAN, "gaussians": len(loaded), "sh_degree": 3,
        "positions_max_error_m": float(np.max(abs(loaded - scan.positions))),
        "gaussian_world_transform": np.array(UsdGeom.XformCache().GetLocalToWorldTransform(gaussian)).tolist(),
        "gaussian_extents_m": [loaded.min(axis=0).tolist(), loaded.max(axis=0).tolist()],
        "input_gaussians_sha256": sha256(source), "new_usd_gaussian_sha256": files[layer.name],
        "same_physics_authored_bytes": {name: files[name] for name in ("dynamic_scene.usdc", "measured_collision.usdc",
            "burger_dynamics.usda", "model.json", "replay.json", "route.json", "costmap.npz")},
        "physics_prim_count": len(previous_physics), "same_composed_physics_prim_schema_and_world_transform": True,
        "tsdf_visual_hidden": True, "source_mesh_retained_for_camera_ray_queries": True,
        "stage_file": str(root.relative_to(OUTPUT)),
        "source_directory_names": [os.environ["PHASE9_BASE_NAME"], os.environ["PHASE9_EXPORT_NAME"]],
    })


run_kit_task(assemble, "compose_gaussian")
