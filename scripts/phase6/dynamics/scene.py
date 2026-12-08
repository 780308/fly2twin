"""Build a self-contained metric scene while keeping measured collision geometry unchanged."""
import json
import math
from pathlib import Path

import numpy as np
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from controller import heading
from robot import ROBOT, SCENE, box, collision, material, write_model
from telemetry import sha

FLOOR = "/World/Collision/Floor"
FIXTURES = "/World/PhaseVIFixtures"
REMOVED = {
    "/World/PatrolProxy", "/World/RobotFootprint", "/World/ScenarioBarrier",
    "/World/Visual/PatrolRoute",
}


def configure_physics(stage, cfg, experiment):
    physics = UsdPhysics.Scene.Define(stage, SCENE)
    params = cfg["physics"]
    gravity = np.asarray(experiment.get("gravity_m_s2", [0, 0, -params["gravity_m_s2"]]))
    physics.CreateGravityDirectionAttr(Gf.Vec3f(*(gravity / np.linalg.norm(gravity))))
    physics.CreateGravityMagnitudeAttr(float(np.linalg.norm(gravity)))
    px = PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim())
    px.CreateEnableGPUDynamicsAttr(False)
    px.CreateEnableCCDAttr(True)
    px.CreateBroadphaseTypeAttr("MBP")
    px.CreateSolverTypeAttr("TGS")
    px.CreateEnableEnhancedDeterminismAttr(True)
    px.CreateBounceThresholdAttr(params["bounce_threshold_m_s"])
    px.CreateTimeStepsPerSecondAttr(round(1/params["dt_s"]))


def load_case_pose(case, experiment, cfg):
    path = np.array(case["waypoints_xy_m"], dtype=float)
    default_yaw = heading(path[0], path[1]) if len(path) > 1 else 0.
    plane = np.asarray(case.get("floor_plane_z", experiment["floor_plane_z"]))
    z = float(path[0] @ plane[:2] + plane[2])
    extra = case.get("drop_height_m", .003)
    return [*path[0], z + cfg["base_height_m"] + extra], case.get("start_yaw_rad", default_yaw)


def spawn(stage, case, experiment, cfg):
    position, yaw = load_case_pose(case, experiment, cfg)
    shift, turn = UsdGeom.Xformable(stage.GetPrimAtPath(ROBOT)).GetOrderedXformOps()
    shift.Set(Gf.Vec3d(*position))
    turn.Set(Gf.Quatf(math.cos(yaw/2), Gf.Vec3f(0., 0., math.sin(yaw/2))))


def install_fixtures(stage, case, cfg):
    fixture_material = UsdShade.Material.Get(stage, "/World/PhaseVIMaterials/body")
    for fixture in case.get("fixture_boxes", []):
        name = fixture["name"]
        if not Sdf.Path.IsValidIdentifier(name):
            raise ValueError(f"Invalid fixture name {name}")
        color = (.93, .35, .20) if not name.startswith("virtual_unknown_guard") else (.95, .72, .19)
        obj = box(stage, f"{FIXTURES}/{name}", fixture["center"], fixture["size"], color)
        collision(obj, cfg["physics"], fixture_material)
        obj.CreateAttribute("fly2twin:fixture", Sdf.ValueTypeNames.Bool).Set(True)


def build_stage(input_path, experiment, output, cfg):
    layers = experiment["source_layers"]
    name = experiment["name"]
    usd = output / ("flat_ground_scene.usdc" if name == "flat" else "dynamic_scene.usdc")
    metadata = []
    if layers:
        source = Usd.Stage.CreateInMemory()
        source.GetRootLayer().subLayerPaths = [str((input_path.parent / layer).resolve()) for layer in layers]
        for layer in source.GetRootLayer().subLayerPaths:
            stage = Usd.Stage.Open(layer)
            if not stage or UsdGeom.GetStageMetersPerUnit(stage) != 1. or UsdGeom.GetStageUpAxis(stage) != "Z":
                raise ValueError(f"Expected local meter/Z-up stage in {layer}")
            metadata.append({"path": layer, "sha256": sha(Path(layer)), "gravity": [
                {"path": str(prim.GetPath()), "direction": list(UsdPhysics.Scene(prim).GetGravityDirectionAttr().Get()),
                 "magnitude": UsdPhysics.Scene(prim).GetGravityMagnitudeAttr().Get()}
                for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]})
        if not source.Flatten().Export(str(usd)):
            raise ValueError("Source stage could not be exported")
        stage = Usd.Stage.Open(str(usd))
        scene_paths = [str(prim.GetPath()) for prim in stage.Traverse()
                       if prim.IsA(UsdPhysics.Scene) or prim.GetName().startswith("Waypoint_")]
        for path in [*REMOVED, *scene_paths, *experiment.get("remove_prims", [])]:
            stage.RemovePrim(path)
    else:
        stage = Usd.Stage.CreateNew(str(usd))

    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    robot_file = output / "burger_dynamics.usda"
    write_model(robot_file, cfg)
    stage.GetRootLayer().subLayerPaths = [robot_file.name]
    ground_mat = material(stage, "ground", cfg["material"]["ground"])
    floor = experiment.get("floor_prim", FLOOR)
    if not layers:
        obj = box(stage, FLOOR, [0., 0., -.08], [16., 16., .16], (.31, .36, .40))
        collision(obj, cfg["physics"], ground_mat)
    elif not stage.GetPrimAtPath(floor):
        raise ValueError(f"Missing designated floor {floor}")
    else:
        collision(stage.GetPrimAtPath(floor), cfg["physics"], ground_mat)
    configure_physics(stage, cfg, experiment)
    first = next((case for case in experiment["cases"] if case.get("kind", "route") == "route"), experiment["cases"][0])
    spawn(stage, first, experiment, cfg)
    stage.GetRootLayer().Save()
    (output / "source_layers_readback.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return usd
