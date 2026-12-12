"""Read complete PLY exports and compare composed USD geometry and dependencies."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.phase9.review_completion.audit_assets import ply, stage_physics
from .recompute_views import sha256


def rooted(path, asset):
    resolved = (path / asset).resolve()
    if not resolved.is_relative_to(path.resolve()) or not resolved.is_file():
        raise ValueError(f"Package asset is missing or not self-contained: {asset}")
    return resolved


def scene_manifest(path, frozen_survey, initial):
    doc = json.loads(path.read_text())
    root = path.parent
    expected = {"center": [0., 0., 0.], "meters_per_unit": 1.}
    if doc["world_from_normalized"] != expected or doc["units"] != "meters" or doc["world_up"] != [0, 0, 1]:
        raise ValueError("Scene coordinates no longer match the frozen metric scene")
    model = rooted(root, doc["preferred_model"]["path"])
    points = rooted(root, doc["cloud"])
    cloud, cloud_info = ply(points)
    splats, full_info = ply(model)
    emitted = {"x", "y", "z", "opacity", *(f"scale_{i}" for i in range(3)), *(f"rot_{i}" for i in range(4)),
               *(f"f_dc_{i}" for i in range(3)), *(f"f_rest_{i}" for i in range(45))}
    emitted_ok = all(np.isfinite(splats[key]).all() for key in emitted)
    if (full_info["n"] != doc["gaussian_count"] or not doc["preferred_model"]["full_sh"]
            or doc["preferred_model"]["sh_degree"] != 3 or not emitted_ok or full_info["trailing_bytes"]
            or cloud_info["trailing_bytes"] or not cloud_info["has_all_finite_positions"]):
        raise ValueError("Incomplete or invalid PLY data")
    for name in ("red", "green", "blue"):
        if cloud[name].dtype != np.uint8:
            raise ValueError("Point cloud requires uint8 RGB")
    with np.load(rooted(root, doc["cameras"]), allow_pickle=False) as cameras:
        with np.load(frozen_survey, allow_pickle=False) as surveyed:
            K = surveyed["K"]
            c2w = surveyed["rgb_c2w"].astype(np.float32)
            np.testing.assert_array_equal(cameras["frame_ids"], np.arange(len(c2w)))
            np.testing.assert_array_equal(cameras["c2w"], c2w)
            np.testing.assert_array_equal(cameras["K"], np.broadcast_to(K, (len(c2w), 3, 3)))
            np.testing.assert_array_equal(cameras["resolution"], [640, 480])
            np.testing.assert_array_equal(doc["capture_corridor"]["training_frame_ids"], surveyed["train"])
            training_ids = set(surveyed["train"].tolist())
    source_type = "unassigned" if initial is None else "initialization"
    separate_seed_path = root / "training_seed_points.ply"
    seed_info = None
    seed_cloud = cloud
    if separate_seed_path.exists():
        seed_cloud, seed_info = ply(rooted(root, separate_seed_path.name))
    surface_report = None
    if (root / "surface_cloud.json").exists():
        surface_report = json.loads((root / "surface_cloud.json").read_text())
        registered = set(surface_report["train_frames"])
        if (len(registered) != len(surface_report["train_frames"]) or not registered <= training_ids
                or surface_report["source_ply_sha256"] != full_info["SHA256"]
                or surface_report["output_sha256"] != cloud_info["SHA256"]
                or surface_report["fused_points"] != len(cloud)
                or surface_report["raw_points"] < len(cloud)):
            raise ValueError("Learned-surface cloud provenance differs from the complete delivered scene.")
        observed_cloud = np.column_stack([cloud[channel] for channel in "xyz"])
        np.testing.assert_allclose([observed_cloud.min(0), observed_cloud.max(0)], surface_report["bounds_m"],
                                   rtol=0, atol=1e-6)
        if seed_info is None or seed_info["SHA256"] == cloud_info["SHA256"]:
            raise ValueError("Learned-surface cloud requires the distinct archived initialization PLY.")
        source_type = "current model SH3 expected optical-z at frozen training cameras"
    if initial is not None:
        with np.load(initial, allow_pickle=False) as seed:
            np.testing.assert_array_equal(np.column_stack([seed_cloud[channel] for channel in "xyz"]), seed["points"])
            np.testing.assert_array_equal(np.column_stack([seed_cloud[c] for c in ("red", "green", "blue")]),
                                          np.rint(np.clip(seed["colors"], 0, 1) * 255).astype(np.uint8))
    maximum_quat_norm_error = 0.
    for begin in range(0, len(splats), 100_000):
        selected = splats[begin:begin+100_000]
        q = np.column_stack(tuple(selected[f"rot_{i}"] for i in range(4)))
        maximum_quat_norm_error = max(maximum_quat_norm_error, float(np.max(np.abs(np.linalg.norm(q, axis=1) - 1))))
    return dict(path=str(path), scene_sha256=sha256(path), full_gaussian=full_info, point_cloud=cloud_info,
                cloud_source=source_type, surface_provenance=surface_report, separate_initialization=seed_info,
                cameras=len(c2w), camera_grid=[640, 480], K=K.tolist(),
                camera_max_abs_error=0., max_abs_quaternion_norm_error=maximum_quat_norm_error)


def texture_values(stage, mesh, output):
    from pxr import UsdGeom, UsdShade

    binding = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()[0]
    if not binding:
        return None
    shader = UsdShade.Shader.Get(stage, binding.GetPath().AppendChild("Surface"))
    connection = shader.GetInput("emissiveColor").GetConnectedSource()
    if not connection:
        raise ValueError("Texture is not connected to the visible surface shader")
    texture_source = UsdShade.Shader(connection[0].GetPrim())
    texture = texture_source.GetInput("file").Get()
    texture_file = Path(texture.resolvedPath).resolve()
    if not texture_file.is_relative_to(output) or not texture_file.is_file():
        raise ValueError("Texture failed to resolve as a movable package dependency")
    uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
    if str(uv.GetInterpolation()) != "faceVarying" or uv.IsIndexed():
        raise ValueError("Invalid authored face-varying UV layout")
    colors = cv2.imread(str(texture_file), cv2.IMREAD_COLOR)
    if colors is None or colors.shape != (4096, 4096, 3):
        raise ValueError("Atlas texture does not reopen at 4096 × 4096")
    return dict(path=str(texture_file), sha256=sha256(texture_file),
                emissive_connection=texture_source.GetPath().pathString,
                node=texture_source.GetIdAttr().Get(), colorspace=texture_source.GetInput("sourceColorSpace").Get(),
                texture=dict(width=colors.shape[1], height=colors.shape[0], channels=colors.shape[2]),
                uv=np.asarray(uv.Get()))


def usd_stage(path):
    from pxr import Sdf, Usd, UsdGeom, UsdUtils

    root = path.parent.resolve()
    stage = Usd.Stage.Open(str(path))
    if not stage or UsdGeom.GetStageMetersPerUnit(stage) != 1. or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError(f"Invalid metric USD stage: {path}")
    layers, textures, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(path)))
    if unresolved:
        raise ValueError(f"Unresolved USD dependencies: {unresolved}")
    deps = [Path(layer.realPath).resolve() for layer in layers] + [Path(texture).resolve() for texture in textures]
    if any(not item.is_relative_to(root) or not item.is_file() for item in deps):
        raise ValueError(f"USD depends on files outside of its movable package: {deps}")
    mesh = UsdGeom.Mesh.Get(stage, "/World/RealRoom/Surface")
    if not mesh or str(mesh.ComputeVisibility()) != "inherited":
        raise ValueError("Expected visible TSDF mesh layer in stage")
    tex = texture_values(stage, mesh, root)
    positions = np.asarray(mesh.GetPointsAttr().Get())
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    np.testing.assert_array_equal(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()), np.eye(4))
    return stage, mesh, positions, faces, tex, {str(dep.relative_to(root)): sha256(dep) for dep in deps}


def compare_usd(stages, layout, mesh_file, output):
    import open3d as o3d
    from pxr import UsdPhysics

    mesh = o3d.io.read_triangle_mesh(str(mesh_file))
    reference_positions, reference_faces = np.asarray(mesh.vertices).astype(np.float32), np.asarray(mesh.triangles)
    with np.load(layout, allow_pickle=False) as archive:
        canonical_uv = archive["uv"].reshape(-1, 2)
        np.testing.assert_array_equal(archive["faces"], reference_faces)
    physics_base = None
    evidence = {}
    for path in stages:
        stage, surface, position, faces, texture, deps = usd_stage(path)
        current = stage_physics(stage)
        if physics_base is None:
            physics_base = current
        if physics_base != current:
            raise ValueError("Composed rigid-body/collision/constraint attributes changed between visual arms")
        if surface.GetPrim().HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError("Visualization surface has acquired a collision collider")
        np.testing.assert_array_equal(position, reference_positions)
        np.testing.assert_array_equal(faces, reference_faces)
        if texture is not None:
            np.testing.assert_array_equal(texture.pop("uv"), canonical_uv)
        evidence[str(path)] = dict(measured_geometry_identical=True, vertices=len(position), triangles=len(faces),
                                   relative_assets=deps, texture=texture, physics_prims=len(current))
    with output.open("x") as handle:
        json.dump(dict(geometry_ply=str(mesh_file), geometry_sha256=sha256(mesh_file), layout_sha256=sha256(layout),
                       stages=evidence, compared_physics_prim_paths=sorted(physics_base)), handle, indent=2)
        handle.write("\n")


def main(args):
    if args.command == "usd":
        compare_usd(args.stages, args.layout, args.mesh, args.output)
    else:
        report = scene_manifest(args.scene, args.survey, args.initialization)
        with args.output.open("x") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    usd = commands.add_parser("usd")
    for name in ("layout", "mesh", "output"):
        usd.add_argument(name, type=Path)
    usd.add_argument("stages", type=Path, nargs="+")
    ply_args = commands.add_parser("ply")
    for name in ("scene", "survey", "output"):
        ply_args.add_argument(name, type=Path)
    ply_args.add_argument("--initialization", type=Path)
    main(parser.parse_args())
