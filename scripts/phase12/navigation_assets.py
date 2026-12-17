"""Author and reopen the current survey meshes with the standalone Burger assets."""

import shutil
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from recon.io.common import dump, load_json
from scripts.phase8.scene.build_room import open_tsdf, write_surface
from scripts.phase9.navigation.package import route_overlay, sha, stage_at, tum_collision, write_collision

FIXED = Path(__file__).resolve().parent / "fixed/robot"
WORLD = "/World"
ROBOT = f"{WORLD}/DynamicRobot"
PHYSICS = f"{WORLD}/PhaseVIPhysics"
MATERIALS = f"{WORLD}/PhaseVIMaterials"
FLOOR = f"{WORLD}/Collision/Floor"
OBSTACLES = f"{WORLD}/Collision/MeasuredObstacles"
ROOM = f"{WORLD}/RealRoom/Surface"
STACK = ("robot_visual.usdc", "route_overlay.usdc", "survey_visual.usdc",
         "measured_collision.usdc", "dynamic_scene.usdc")
WHEELS = (f"{ROBOT}/Joints/LeftWheel", f"{ROBOT}/Joints/RightWheel")
HIDDEN_CALIBRATION = (f"{ROBOT}/Base/Chassis", f"{ROBOT}/Base/SensorHousing", f"{ROBOT}/LeftWheel/Tire",
                      f"{ROBOT}/RightWheel/Tire", f"{ROBOT}/Support0/Contact")


def fixed_robot(binary):
    manifest = load_json(FIXED / "assets.json")
    files = {}
    for name, info in manifest["files"].items():
        parent = binary if info["location"] == "TUM_ROBOT" else FIXED
        asset = parent / name
        if not asset.resolve(strict=True).is_relative_to(parent) or sha(asset) != info["sha256"]:
            raise ValueError(f"Unexpected fixed Burger input: {asset}")
        files[name] = asset
    for name in ("robot_visual.usdc", "burger_dynamics.usda"):
        layer = Sdf.Layer.FindOrOpen(str(files[name]))
        if not layer or layer.GetExternalReferences():
            raise ValueError(f"Robot layer has unexpected dependencies: {files[name]}")
        authored = Usd.Stage.Open(layer)
        for prim in authored.TraverseAll():
            path = prim.GetPath()
            if path != Sdf.Path(WORLD) and not any(path.HasPrefix(Sdf.Path(root)) for root in (
                    ROBOT, f"{WORLD}/BurgerAppearanceMaterials", MATERIALS)):
                raise ValueError(f"Unexpected non-robot prim in {files[name]}: {path}")
    return files


def physx_attr(prim, name, type_, value, *, uniform=False):
    prim.CreateAttribute(name, type_, custom=False,
                         variability=Sdf.VariabilityUniform if uniform else Sdf.VariabilityVarying).Set(value)


def add_collision_properties(path, cfg):
    stage = Usd.Stage.Open(str(path))
    for prim_path in (FLOOR, OBSTACLES):
        prim = stage.GetPrimAtPath(prim_path)
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
    ground = UsdShade.Material.Define(stage, f"{MATERIALS}/ground")
    material = UsdPhysics.MaterialAPI.Apply(ground.GetPrim())
    params = cfg["material"]["ground"]
    material.CreateStaticFrictionAttr(params["static"])
    material.CreateDynamicFrictionAttr(params["dynamic"])
    material.CreateRestitutionAttr(0.)
    ground.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
    physx_attr(ground.GetPrim(), "physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token, params["combine"], uniform=True)
    floor = stage.GetPrimAtPath(FLOOR)
    floor.AddAppliedSchema("PhysxCollisionAPI")
    physx_attr(floor, "physxCollision:contactOffset", Sdf.ValueTypeNames.Float, cfg["physics"]["contact_offset_m"])
    physx_attr(floor, "physxCollision:restOffset", Sdf.ValueTypeNames.Float, cfg["physics"]["rest_offset_m"])
    UsdShade.MaterialBindingAPI.Apply(floor).Bind(ground, materialPurpose="physics")
    stage.GetRootLayer().Save()


def write_dynamics(path, config, model, points, costmap):
    stage = stage_at(path)
    stage.GetRootLayer().subLayerPaths = ["burger_dynamics.usda"]
    world = stage.GetDefaultPrim()
    transform = np.asarray(config["floor"]["mocap_to_z_up_floor"])
    world.CreateAttribute("fly2twin:TWorldFromMocap", Sdf.ValueTypeNames.Matrix4d).Set(Gf.Matrix4d(transform.T.tolist()))
    world.CreateAttribute("fly2twin:occupancySha256", Sdf.ValueTypeNames.String).Set(sha(costmap))
    observation = config["floor"]["gravity_observation"]
    gravity = np.asarray(observation["world_gravity_from_accel_m_s2"])
    if observation["acceptance"] != "PASS" or not np.isfinite(gravity).all() or gravity[2] >= 0:
        raise ValueError("Regenerated survey gravity failed its metric gate")
    scene = UsdPhysics.Scene.Define(stage, PHYSICS)
    norm = float(np.linalg.norm(gravity))
    scene.CreateGravityDirectionAttr(Gf.Vec3f(*(gravity / norm)))
    scene.CreateGravityMagnitudeAttr(norm)
    prim = scene.GetPrim()
    prim.AddAppliedSchema("PhysxSceneAPI")
    params = model["physics"]
    types = Sdf.ValueTypeNames
    for name, kind, value in (
        ("enableGPUDynamics", types.Bool, False), ("enableCCD", types.Bool, True),
        ("broadphaseType", types.Token, "MBP"), ("solverType", types.Token, "TGS"),
        ("enableEnhancedDeterminism", types.Bool, True),
        ("bounceThreshold", types.Float, params["bounce_threshold_m_s"]),
        ("timeStepsPerSecond", types.UInt, round(1 / params["dt_s"])),
    ):
        physx_attr(prim, f"physxScene:{name}", kind, value, uniform=kind == types.Token)
    shift, turn = UsdGeom.Xformable.Get(stage, ROBOT).GetOrderedXformOps()
    delta = points[1] - points[0]
    yaw = np.arctan2(delta[1], delta[0])
    shift.Set(Gf.Vec3d(*points[0], model["base_height_m"] + .003))
    turn.Set(Gf.Quatf(np.cos(yaw / 2), Gf.Vec3f(0., 0., np.sin(yaw / 2))))
    stage.GetRootLayer().Save()
    return gravity


def audit_readback(path, visual, collision, config, costmap):
    stage = Usd.Stage.Open(str(path))
    if not stage or UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("Cannot reopen the composed metric Z-up USD")
    parent = path.parent.resolve()
    loaded = {Path(layer.realPath) for layer in stage.GetUsedLayers() if not layer.anonymous}
    expected = {parent / name for name in (*STACK, "burger_dynamics.usda", path.name)}
    if loaded != expected:
        raise ValueError(f"USD resolved unexpected layers: {sorted(map(str, loaded ^ expected))}")
    for file in sorted(loaded):
        dependencies = Sdf.Layer.FindOrOpen(str(file)).GetExternalReferences()
        if any(Path(name).parts != (name,) or parent / name not in expected for name in dependencies):
            raise ValueError(f"USD layer references undeclared assets: {file}: {dependencies}")
    prims = {str(prim.GetPath()) for prim in stage.TraverseAll()}
    actual_geometry = {str(prim.GetPath()) for prim in stage.TraverseAll() if prim.IsA(UsdGeom.Gprim)
                       and not prim.GetPath().HasPrefix(Sdf.Path(ROBOT))}
    if actual_geometry != {ROOM, FLOOR, OBSTACLES, f"{WORLD}/PlannedPatrol"}:
        raise ValueError(f"USD has extra room geometry: {sorted(actual_geometry)}")
    if f"{WORLD}/Visual/SurveyPoints" in prims:
        raise ValueError("An obsolete survey point prim survived composition")
    source_meshes = {ROOM: visual, FLOOR: collision[:2], OBSTACLES: collision[2:]}
    mesh_report = {}
    for prim_path, (points, faces) in source_meshes.items():
        mesh = UsdGeom.Mesh.Get(stage, prim_path)
        floor_or_obstacle = prim_path != ROOM
        if (mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()) != Gf.Matrix4d(1) or
                not np.array_equal(np.asarray(mesh.GetPointsAttr().Get()), points.astype("f4")) or
                not np.array_equal(np.asarray(mesh.GetFaceVertexIndicesAttr().Get()), faces.ravel()) or
                not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3)):
            raise ValueError(f"Reopened mesh differs from generated world geometry: {prim_path}")
        props = mesh.GetPrim()
        collision_api = props.HasAPI(UsdPhysics.CollisionAPI)
        visibility = str(mesh.ComputeVisibility())
        if collision_api != floor_or_obstacle or visibility != ("invisible" if floor_or_obstacle else "inherited"):
            raise ValueError(f"Incorrect visibility or collision ownership: {prim_path}")
        if collision_api and (not UsdPhysics.CollisionAPI(props).GetCollisionEnabledAttr().Get() or
                              UsdPhysics.MeshCollisionAPI(props).GetApproximationAttr().Get() != "none"):
            raise ValueError(f"Expected enabled triangle-mesh collider: {prim_path}")
        source = props.GetAttribute("points").GetPropertyStack()[0].layer.GetDisplayName()
        expected_source = "measured_collision.usdc" if floor_or_obstacle else "survey_visual.usdc"
        if source != expected_source:
            raise ValueError(f"Unexpected source layer {source} for {prim_path}")
        mesh_report[prim_path] = {"source_layer": source, "points": len(points), "triangles": len(faces),
                                  "visibility": visibility, "collision": collision_api,
                                  "bounds_m": [points.min(0).tolist(), points.max(0).tolist()],
                                  "world_transform_identity": True, "ordered_world_coordinates_match": True}
    world = stage.GetDefaultPrim()
    transform = world.GetAttribute("fly2twin:TWorldFromMocap").Get()
    if (not np.array_equal(np.asarray(transform).T, config["floor"]["mocap_to_z_up_floor"]) or
            world.GetAttribute("fly2twin:occupancySha256").Get() != sha(costmap)):
        raise ValueError("Reopened USD world provenance differs from the regenerated survey/map")
    scene = UsdPhysics.Scene.Get(stage, PHYSICS)
    gravity = np.asarray(scene.GetGravityDirectionAttr().Get()) * scene.GetGravityMagnitudeAttr().Get()
    if (scene.GetPrim().GetAttribute("physxScene:enableGPUDynamics").Get() is not False or
            scene.GetPrim().GetAttribute("physxScene:timeStepsPerSecond").Get() != 120 or
            not np.allclose(gravity, config["floor"]["gravity_observation"]["world_gravity_from_accel_m_s2"], rtol=1e-6, atol=1e-8)):
        raise ValueError("Reopened physics does not use the regenerated gravity and 120 Hz CPU solving")
    if (not stage.GetPrimAtPath(ROBOT).HasAPI(UsdPhysics.ArticulationRootAPI) or
            any(not stage.GetPrimAtPath(name).IsA(UsdPhysics.RevoluteJoint) for name in WHEELS) or
            any(not stage.GetPrimAtPath(name).HasAPI(UsdPhysics.CollisionAPI) or
                UsdGeom.Imageable.Get(stage, name).ComputeVisibility() != "invisible" for name in HIDDEN_CALIBRATION)):
        raise ValueError("Reopened Burger does not preserve the wheel-driven articulation and colliders")
    return {"status": "PASS", "root_stage": f"base/{path.name}", "loaded_layers": sorted(p.name for p in loaded),
            "meshes": mesh_report, "meters_per_unit": 1.0, "up_axis": "Z", "physics_cpu_hz": 120,
            "gravity_m_s2": gravity.tolist(), "other_nonrobot_geometry": [f"{WORLD}/PlannedPatrol"]}


def build_package(out, survey, config, route, robot, model_path):
    base = out / "base"
    base.mkdir()
    for name, source in robot.items():
        if name != "cad_parts.npz":
            shutil.copyfile(source, base / name)
    model = load_json(model_path)
    shutil.copyfile(model_path, base / "model.json")
    map_dir = out / "map"
    costmap = base / "costmap.npz"
    shutil.copyfile(map_dir / "conservative_navigation_map.npz", costmap)
    shutil.copyfile(out / "route.json", base / "route.json")
    source = survey / "registered_rgbd_tsdf.ply"
    xyz, normals, rgb, faces = open_tsdf(source)
    write_surface(base / "survey_visual.usdc", xyz, normals, rgb, faces)
    evidence = map_dir / "observed_free_map.npz"
    with np.load(evidence, allow_pickle=False) as observed:
        collision = tum_collision(source, observed)
    collision_path = base / "measured_collision.usdc"
    write_collision(collision_path, *collision)
    add_collision_properties(collision_path, model)
    route_points = np.asarray(route["waypoints_xy_m"])
    route_overlay(base / "route_overlay.usdc", route_points)
    gravity = write_dynamics(base / "dynamic_scene.usdc", config, model, route_points, costmap)
    source_path = base / "tum_patrol.usda"
    stage = stage_at(source_path)
    stage.GetRootLayer().subLayerPaths = STACK
    stage.GetRootLayer().Save()
    dump(base / "replay.json", {"name": "tum", "scene": "tum", "source_layers": [collision_path.name],
         "costmap": costmap.name, "floor_plane_z": [0., 0., 0.], "gravity_m_s2": gravity.tolist(),
         "cases": [], "exported_scene": "dynamic_scene.usdc", "robot_model": "burger_dynamics.usda",
         "model_config": "model.json"})
    dump(out / "usd_readback.json", audit_readback(source_path, (xyz, faces), collision, config, costmap))
    dump(base / "package_receipt.json", {
        "scene": "tum", "stage": source_path.name, "floor_triangles": len(collision[1]),
        "obstacles_triangles": len(collision[3]), "waypoints": len(route_points),
        "survey_surface_sha256": sha(source), "observed_map_sha256": sha(evidence),
        "map_summary_sha256": sha(map_dir / "map_summary.json"),
        "robot_fixed_inventory_sha256": sha(FIXED / "assets.json"),
        "sha256": {p.name: sha(p) for p in sorted(base.iterdir()) if p.is_file()},
    })
