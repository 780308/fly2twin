"""Independently inspect the composed room and robot against the archived data."""
import argparse
import csv
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from source import open_ply, require, sha


ROBOT = "/World/DynamicRobot"
ROOM = "/World/RealRoom/Surface"
PARTS = {
    "Base/Appearance/Chassis": ("base_link", None),
    "Base/Appearance/Lidar": ("base_scan", "scan_joint"),
    "LeftWheel/Appearance/Tire": ("wheel_left_link", "wheel_left_joint"),
    "RightWheel/Appearance/Tire": ("wheel_right_link", "wheel_right_joint"),
}


def material_shader(prim):
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    require(material, f"Missing material on {prim.GetPath()}")
    shader, _, _ = material.ComputeSurfaceSource()
    require(shader and shader.GetIdAttr().Get() == "UsdPreviewSurface", f"Invalid surface on {prim.GetPath()}")
    return shader


def inspect_room(stage, scan):
    mesh = UsdGeom.Mesh.Get(stage, ROOM)
    points, normals, rgb, faces = open_ply(scan / "survey/registered_rgbd_tsdf.ply")
    transform = np.asarray(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    require(np.array_equal(transform, np.eye(4)), "TSDF has an unexpected rig or unit transform")
    require(np.array_equal(mesh.GetPointsAttr().Get(), points.astype("f4")), "USD points differ from archived TSDF")
    require(np.array_equal(mesh.GetNormalsAttr().Get(), normals.astype("f4")), "USD normals differ from archived TSDF")
    require(np.array_equal(mesh.GetFaceVertexIndicesAttr().Get(), faces.ravel()), "USD triangles differ from TSDF")
    require(np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3), "Nontriangular TSDF faces")
    colors = mesh.GetDisplayColorPrimvar()
    linear = np.asarray(colors.Get(), dtype=float)
    srgb = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)
    require(colors.GetInterpolation() == "vertex" and np.array_equal(np.rint(255 * srgb), rgb),
            "USD color channels do not reproduce source RGB8")
    shader = material_shader(mesh.GetPrim())
    reader, output, _ = shader.GetInput("diffuseColor").GetConnectedSource()
    reader = UsdShade.Shader(reader.GetPrim())
    require(reader.GetIdAttr().Get() == "UsdPrimvarReader_float3" and output == "result"
            and reader.GetInput("varname").Get() == "displayColor", "USD material does not sample recorded colors")
    require(mesh.ComputeVisibility() == "inherited" and not mesh.GetPrim().HasAPI(UsdPhysics.CollisionAPI),
            "Room mesh has incorrect visual/physical roles")
    with (scan / "survey/frames.csv").open() as stream:
        frames = list(csv.DictReader(stream))
    dataset = scan / "input/rgbd_dataset_freiburg1_room"
    require(all((dataset / row[k]).is_file() for row in frames for k in ("rgb", "depth")), "Missing RGB-D frame")
    with np.load(scan / "survey/survey.npz") as survey, np.load(scan / "recording/rays.npz") as rays, \
         np.load(scan / "occupancy_retry/occupancy.npz") as occupancy:
        transform = survey["T_world_from_mocap"]
        stage_transform = np.asarray(stage.GetPrimAtPath("/World").GetAttribute("fly2twin:TWorldFromMocap").Get()).T
        require(np.array_equal(transform, rays["T_world_from_mocap"])
                and np.array_equal(transform, occupancy["T_world_from_lio"])
                and np.allclose(transform, stage_transform, atol=1e-10, rtol=0.), "Different meter-frame transforms")
        state, count = np.unique(occupancy["state"], return_counts=True)
    return {"vertices": len(points), "faces": len(faces), "visual_world_from_ply": "identity",
            "tsdf_sha256": sha(scan / "survey/registered_rgbd_tsdf.ply"), "rgb_frames": len(frames),
            "train_rgbd_frames": sum(row["training"] == "True" for row in frames),
            "unique_rgb8_triplets": len(np.unique(rgb, axis=0)), "max_rgb8_round_trip_error": 0,
            "material_shader_id": shader.GetIdAttr().Get(), "mocap_to_world": transform.tolist(),
            "occupancy_voxels_by_code": {str(s): int(n) for s, n in zip(state, count)}}


def physical_prims(stage):
    return {str(prim.GetPath()): prim for prim in stage.Traverse()
            if (prim.IsA(UsdPhysics.Joint) or prim.IsA(UsdPhysics.Scene)
                or any(schema.startswith(("Physics", "Physx")) for schema in prim.GetAppliedSchemas()))}


def inspect_physics(stage, package, original, scan):
    for asset in ("dynamic_scene.usdc", "burger_dynamics.usda", "costmap.npz", "model.json", "replay.json"):
        require(sha(package / asset) == sha(original / asset), f"Changed archived physics file {asset}")
    archived_stage = Usd.Stage.Open(str(original / "dynamic_scene.usdc"))
    before, after = physical_prims(archived_stage), physical_prims(stage)
    require(set(before) == set(after), f"Changed physical prim paths: {sorted(set(before) ^ set(after))}")
    cache = UsdGeom.XformCache()
    hide = []
    for path, old in before.items():
        new = after[path]
        require(old.GetTypeName() == new.GetTypeName() and old.GetAppliedSchemas() == new.GetAppliedSchemas(), path)
        prefixes = ("physics:", "physx", "drive:", "material:binding:physics", "xformOp")
        require([p.GetName() for p in old.GetProperties() if p.GetName().startswith(prefixes)]
                == [p.GetName() for p in new.GetProperties() if p.GetName().startswith(prefixes)], path)
        for prop in old.GetProperties():
            if prop.GetName().startswith(prefixes):
                other = new.GetProperty(prop.GetName())
                if isinstance(prop, Usd.Attribute):
                    require(prop.Get() == other.Get() and prop.GetTimeSamples() == other.GetTimeSamples(),
                            f"Changed property {prop.GetPath()}")
                else:
                    require(prop.GetTargets() == other.GetTargets(), f"Changed targets {prop.GetPath()}")
        for path_attribute in new.GetAttributes():
            require(not path_attribute.GetTimeSamples(), f"Time samples on physics prim {path_attribute.GetPath()}")
        if old.HasAPI(UsdPhysics.CollisionAPI):
            require(cache.GetLocalToWorldTransform(old) == cache.GetLocalToWorldTransform(new), path)
            for name in ("size", "radius", "height", "axis"):
                if old.HasAttribute(name):
                    require(old.GetAttribute(name).Get() == new.GetAttribute(name).Get(),
                            f"Changed collider extent {path}.{name}")
            require(UsdPhysics.CollisionAPI(new).GetCollisionEnabledAttr().Get() is True, f"Disabled {path}")
            require(UsdGeom.Imageable(new).ComputeVisibility() == "invisible", f"Visible debug collision {path}")
            hide.append(path)
    with np.load(scan / "occupancy_retry/collision.npz") as survey:
        meshes = {}
        for key, label in (("floor", "Floor"), ("obstacle", "MeasuredObstacles")):
            mesh = UsdGeom.Mesh.Get(stage, "/World/Collision/" + label)
            vertices = np.asarray(mesh.GetPointsAttr().Get())
            faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            require(np.array_equal(vertices, survey[f"{key}_v"].astype("f4"))
                    and np.array_equal(faces, survey[f"{key}_f"]), f"Collision geometry changed: {label}")
            meshes[label] = [len(vertices), len(faces)]
    scene = UsdPhysics.Scene.Get(stage, "/World/PhaseVIPhysics")
    gravity = np.asarray(scene.GetGravityDirectionAttr().Get()) * scene.GetGravityMagnitudeAttr().Get()
    require(scene.GetPrim().GetAttribute("physxScene:enableGPUDynamics").Get() is False, "GPU physics requested")
    return {"unchanged_physics_prims": len(after), "enabled_hidden_colliders": sorted(hide),
            "measured_vertices_faces": meshes, "gravity_m_s2": gravity.tolist()}


def triplet(node, name):
    return np.fromstring(node.attrib.get(name, "0 0 0"), sep=" ")


def inspect_robot(stage, cad, config):
    description = ElementTree.parse(cad / "turtlebot3_burger.urdf")
    parts = {}
    visual_xy_radii = []
    cache = UsdGeom.XformCache()
    base = stage.GetPrimAtPath(ROBOT + "/Base")
    base_inverse = cache.GetLocalToWorldTransform(base).GetInverse()
    for relative, (name, joint) in PARTS.items():
        visual = description.find(f"link[@name='${{namespace}}{name}']/visual")
        mesh = visual.find("geometry/mesh")
        path = cad / Path(mesh.attrib["filename"]).name
        raw = path.read_bytes()
        facets = int.from_bytes(raw[80:84], "little")
        require(len(raw) == 84 + 50 * facets, f"Broken binary STL {path.name}")
        vectors = np.frombuffer(raw, offset=84, dtype=[("normal", "<f4", 3), ("vertices", "<f4", (3, 3)),
                                                       ("attribute", "<u2")])["vertices"].reshape(-1, 3)
        xyz = triplet(visual.find("origin"), "xyz")
        rotation = triplet(visual.find("origin"), "rpy")
        if joint:
            origin = description.find(f"joint[@name='${{namespace}}{joint}']/origin")
            rotation += triplet(origin, "rpy")
            if name == "base_scan":
                xyz += triplet(origin, "xyz")
            else:
                sign = 1 if name.startswith("wheel_left") else -1
                require(abs(triplet(origin, "xyz")[1] - sign * config["wheel"]["track_m"] / 2) < 1e-8,
                        "URDF and dynamics disagree on track")
        require(np.linalg.norm(rotation) < 1e-8, f"Unexpected CAD rotation for {name}")
        source_points = vectors * triplet(mesh, "scale") + xyz
        geom = UsdGeom.Mesh.Get(stage, ROBOT + "/" + relative)
        link = geom.GetPrim().GetParent().GetParent()
        require(link.HasAPI(UsdPhysics.RigidBodyAPI) and not link.GetAttribute("physics:kinematicEnabled").Get(),
                f"Missing solved rigid parent for {relative}")
        require(not geom.GetPrim().HasAPI(UsdPhysics.CollisionAPI) and geom.ComputeVisibility() == "inherited",
                f"Wrong render role on {relative}")
        require(np.allclose(cache.ComputeRelativeTransform(geom.GetPrim(), link)[0], np.eye(4)), relative)
        points = np.asarray(geom.GetPointsAttr().Get())
        # Every exported vertex must match an STL vertex within coordinate quantization.
        # Search exact float triples after casting the independently mapped CAD to USD float precision.
        dtype = np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4")])
        packed = np.ascontiguousarray(source_points.astype("f4")).view(dtype).ravel()
        actual = np.ascontiguousarray(points).view(dtype).ravel()
        require(np.isin(actual, packed).all(), f"Imported points differ from source STL for {relative}")
        bounds = np.array([points.min(0), points.max(0)])
        require(np.allclose(bounds, [source_points.min(0), source_points.max(0)], atol=2e-7, rtol=0.), relative)
        face_count = len(geom.GetFaceVertexCountsAttr().Get())
        indices = np.asarray(geom.GetFaceVertexIndicesAttr().Get())
        require(facets == face_count and len(indices) == facets * 3 and indices.min() >= 0 and indices.max() < len(points)
                and np.allclose(points[indices], source_points, atol=2e-7, rtol=0.),
                f"USD surface triangles differ from original STL: {path.name}")
        relative_to_base = np.asarray(cache.GetLocalToWorldTransform(geom.GetPrim()) * base_inverse)
        base_points = points @ relative_to_base[:3, :3] + relative_to_base[3, :3]
        visual_xy_radii.append(np.linalg.norm(base_points[:, :2], axis=1).max())
        used = []
        for subset in UsdShade.MaterialBindingAPI(geom.GetPrim()).GetMaterialBindSubsets():
            used.extend(subset.GetIndicesAttr().Get())
            material_shader(subset.GetPrim())
        require(np.array_equal(np.sort(used), np.arange(face_count)), f"Invalid surface material coverage on {relative}")
        parts[relative] = {"source_sha256": sha(path), "source_facets": facets, "usd_faces": face_count,
                           "usd_bounds_in_link_m": bounds.tolist(), "rigid_parent": str(link.GetPath())}
    ball = UsdGeom.Sphere.Get(stage, ROBOT + "/Support0/Appearance/Ball")
    support = ball.GetPrim().GetParent().GetParent()
    require(support.HasAPI(UsdPhysics.RigidBodyAPI) and ball.ComputeVisibility() == "inherited"
            and not ball.GetPrim().HasAPI(UsdPhysics.CollisionAPI), "Missing separate passive support appearance")
    require(ball.GetRadiusAttr().Get() == config["supports"][0]["radius_m"], "Support render radius differs from physics")
    material_shader(ball.GetPrim())
    parts["Support0/Appearance/Ball"] = {"radius_m": ball.GetRadiusAttr().Get(), "rigid_parent": str(support.GetPath())}
    ball_world = cache.GetLocalToWorldTransform(ball.GetPrim())
    ball_center_from_base = np.asarray((ball_world * base_inverse).ExtractTranslation())
    visual_xy_radii.append(np.linalg.norm(ball_center_from_base[:2]) + ball.GetRadiusAttr().Get())
    max_radius = float(max(visual_xy_radii))
    require(max_radius <= config["envelope_radius_m"], "Visual robot extends beyond the guarded robot radius")
    return {"appearance": parts, "max_visual_xy_radius_m": max_radius,
            "model_guard_radius_m": config["envelope_radius_m"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage = Usd.Stage.Open(str(args.stage.resolve()), load=Usd.Stage.LoadAll)
    require(UsdGeom.GetStageMetersPerUnit(stage) == 1 and UsdGeom.GetStageUpAxis(stage) == "Z", "Unexpected scale/axis")
    package = args.stage.parent
    imported = [Path(layer.realPath).resolve() for layer in stage.GetUsedLayers() if layer.realPath]
    require(all(path.is_relative_to(package.resolve()) for path in imported), "External dependency in shipped stage")
    scan = args.work / "phase2_20261201/m6_public_rgbd_01"
    report = {"usd_version": list(Usd.GetVersion()), "stage_sha256": sha(args.stage),
              "composed_layers_sha256": {path.name: sha(path) for path in sorted(imported)},
              "room": inspect_room(stage, scan),
              "physics": inspect_physics(stage, package, args.work / "phase6_20261208/p2_exec_01", scan),
              "robot": inspect_robot(stage, package / "robot_cad", json.loads((package / "model.json").read_text()))}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
