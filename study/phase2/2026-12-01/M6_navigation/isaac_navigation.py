"""Run the selected metric path cases using CPU PhysX scene queries and gravity."""

import asyncio
import csv
import hashlib
import json
import os
from pathlib import Path
import traceback

import carb
import numpy as np
import omni.kit.app
import omni.physx
import omni.usd
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils, Vt


RUN = Path("/m6")
OUT = Path("/m6_result")
FLOOR = "/World/Collision/Floor"
OBSTACLES = "/World/Collision/MeasuredObstacles"
VISUAL = "/World/Visual/SurveyPoints"
GAUSSIAN = "/World/Visual/SurveyGaussians"
ROBOT = "/World/RobotFootprint"
ORIENTATION = carb.Float4(0, 0, 0, 1)
SCENE = os.environ.get("M6_SCENE", "floor9")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def mesh(stage, path, vertices, faces, color):
    obj = UsdGeom.Mesh.Define(stage, path)
    obj.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
    obj.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype="i4")))
    obj.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1)))
    obj.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    obj.CreateDoubleSidedAttr(True)
    obj.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    obj.CreateExtentAttr([Gf.Vec3f(*vertices.min(axis=0).tolist()), Gf.Vec3f(*vertices.max(axis=0).tolist())])
    UsdPhysics.CollisionAPI.Apply(obj.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(obj.GetPrim()).CreateApproximationAttr("none")
    return obj


def add_robot(stage, dimensions, center, enabled):
    obj = UsdGeom.Cube.Define(stage, ROBOT)
    obj.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(obj)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*center))
    xf.AddScaleOp().Set(Gf.Vec3f(*dimensions))
    obj.CreateDisplayColorAttr([Gf.Vec3f(.1, .8, .65)])
    UsdPhysics.CollisionAPI.Apply(obj.GetPrim()).CreateCollisionEnabledAttr(enabled)
    UsdPhysics.RigidBodyAPI.Apply(obj.GetPrim()).CreateRigidBodyEnabledAttr(enabled)
    UsdPhysics.MassAPI.Apply(obj.GetPrim()).CreateMassAttr(1.0)
    return obj


def stage_scene(manifest, grid, collision, recording):
    file = OUT / f"{SCENE}_metric_navigation.usda"
    stage = Usd.Stage.CreateNew(str(file))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    source_frame = "Mocap" if SCENE.startswith("tum") else "FASTLIO"
    world.GetPrim().CreateAttribute(f"fly2twin:TWorldFrom{source_frame}", Sdf.ValueTypeNames.Matrix4d).Set(
        Gf.Matrix4d(*grid["T_world_from_lio"].T.ravel().tolist()))
    world.GetPrim().CreateAttribute("fly2twin:occupancySha256", Sdf.ValueTypeNames.String).Set(
        digest(RUN / "occupancy_retry/occupancy.npz"))
    UsdGeom.Xform.Define(stage, "/World/Collision")
    floor_mesh = mesh(stage, FLOOR, collision["floor_v"], collision["floor_f"], (.23, .29, .33))
    obstacle_mesh = mesh(stage, OBSTACLES, collision["obstacle_v"], collision["obstacle_f"], (.39, .47, .57))
    phys_scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    gravity = np.asarray(manifest["world_gravity"])
    magnitude = float(np.linalg.norm(gravity))
    phys_scene.CreateGravityDirectionAttr(Gf.Vec3f(*(gravity / magnitude).tolist()))
    phys_scene.CreateGravityMagnitudeAttr(magnitude)
    physx_scene = PhysxSchema.PhysxSceneAPI.Apply(phys_scene.GetPrim())
    physx_scene.CreateEnableGPUDynamicsAttr(False)
    physx_scene.CreateBroadphaseTypeAttr("MBP")
    world_shift = grid["T_world_from_level"][:3, 3]
    points = recording["endpoints"][::20] + world_shift
    inside = np.all((points >= grid["grid_origin_m"]) &
                    (points < grid["grid_origin_m"] + np.array(grid["state"].shape) * grid["resolution_m"]), axis=1)
    points = points[inside].astype("f4")
    if SCENE == "tum":
        from usd_convert_gsplat import read_ply, write_gaussian_splat_usd
        source = RUN / "gaussian_result/export/gaussians.ply"
        gaussian = read_ply(str(source))
        assert gaussian.f_rest.shape[1] == 45
        layer = OUT / "gaussian_visual.usdc"
        write_gaussian_splat_usd(gaussian, str(layer), source_file=str(source), prim_name="SurveyGaussians",
                                 up_axis="Z")
        prim = stage.DefinePrim(GAUSSIAN)
        prim.GetReferences().AddReference(f"./{layer.name}", "/SurveyGaussians")
        prim.CreateAttribute("fly2twin:sourcePlySha256", Sdf.ValueTypeNames.String).Set(digest(source))
        floor_mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
        obstacle_mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
        points = gaussian.positions
    else:
        cloud = UsdGeom.Points.Define(stage, VISUAL)
        cloud.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
        cloud.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.full(len(points), 0.026, dtype="f4")))
        cloud.CreateExtentAttr([Gf.Vec3f(*points.min(axis=0).tolist()), Gf.Vec3f(*points.max(axis=0).tolist())])
        cloud.CreateDisplayColorAttr([Gf.Vec3f(.98, .78, .28)])
        sensor = "RGB-D" if SCENE.startswith("tum") else "LiDAR"
        cloud.GetPrim().CreateAttribute("fly2twin:visualRole", Sdf.ValueTypeNames.String).Set(
            f"{sensor} survey preview in replay world, not a trained Gaussian")
    first = next(route for route in manifest["routes"] if route["path_world_foot_xyz"])
    robot = np.asarray(first["start_goal_xyz"][0])
    robot[2] += manifest["body_bottom_m"] + manifest["footprint_m"][2] / 2
    add_robot(stage, manifest["footprint_m"], robot.tolist(), False)
    stage.GetRootLayer().Save()
    return file, points, robot


def vec(nums):
    return carb.Float3(*(float(val) for val in nums))


def serialize_hit(hit):
    occupied = bool(hit["hit"])
    return {"hit": occupied, "collider": str(hit["collision"]) if occupied else None,
            "hit_distance_m": float(hit["distance"]) if occupied else None}


def do_sweep(query, half, a, b):
    delta = b - a
    travel = float(np.linalg.norm(delta))
    return serialize_hit(query.sweep_box_closest(vec(half), vec(a), ORIENTATION,
                                                 vec(delta / travel), travel, True))


def check_route(query, route, footprint, bottom, plane):
    half = np.asarray(footprint) * .5
    centers = np.array(route["path_world_foot_xyz"], dtype=float).reshape(-1, 3)
    # Ten centimetres remain under the body's swept envelope for floor variation.
    centers[:, 2] += half[2] + bottom
    sweeps = [do_sweep(query, half, a, b) for a, b in zip(centers[:-1], centers[1:])]
    overlaps = [bool(query.overlap_box_any(vec(half), vec(p), ORIENTATION)) for p in centers]
    coords = np.asarray(route["start_goal_xyz"], dtype=float)
    coords[:, 2] += half[2] + bottom
    direct = do_sweep(query, half, coords[0], coords[1])
    # Check measured floor at each four-corner support location in plan space.
    corners = np.asarray([[x, y] for x in (-half[0], half[0]) for y in (-half[1], half[1])])
    probe_rows = []
    for i, center in enumerate(centers):
        support_xy = center[:2] + corners
        for x, y in support_xy:
            expect = plane[0] * x + plane[1] * y + plane[2]
            hit = serialize_hit(query.raycast_closest(carb.Float3(float(x), float(y), float(expect + .09)),
                                                       carb.Float3(0, 0, -1), .20, True))
            error = abs(hit["hit_distance_m"] - .09) if hit["hit"] else None
            probe_rows.append({"waypoint": i, "corner_xy_m": [float(x), float(y)], **hit,
                               "floor_abs_error_m": error})
    floor_support = sum(item["collider"] == FLOOR and item["floor_abs_error_m"] <= .005
                        for item in probe_rows)
    passed = (len(centers) >= 2 and not any(overlaps) and not any(row["hit"] for row in sweeps)
              and floor_support == len(probe_rows))
    blocked_unknown = route["label"] == "unknown_goal_rejected" and not len(centers)
    return {
        "route_id": route["route_id"], "label": route["label"], "planned": bool(len(centers)),
        "verdict": ("PASS" if passed else "REJECTED_UNKNOWN" if blocked_unknown else
                    "REJECTED_OCCUPIED" if route["label"] == "occupied_goal_rejected" and not len(centers) else "FAIL"),
        "sweeps_n": len(sweeps), "sweeps_hit_n": sum(item["hit"] for item in sweeps),
        "overlap_points_n": len(overlaps), "overlap_hit_n": sum(overlaps),
        "floor_probes_n": len(probe_rows), "floor_hits_in_tolerance": floor_support,
        "floor_max_abs_error_m": max((item["floor_abs_error_m"] for item in probe_rows
                                     if item["floor_abs_error_m"] is not None), default=None),
        "direct_grid_occupied": route["direct_occupied_cells"], "direct_grid_unknown": route["direct_unknown_cells"],
        "direct_physx": direct, "segments": sweeps, "waypoint_overlap": overlaps,
        "floor_probes": probe_rows,
    }


async def run():
    app = omni.kit.app.get_app()
    try:
        route_source = RUN / "path_tests/routes.json"
        manifest = json.loads(route_source.read_text())
        grid = np.load(RUN / "occupancy_retry/occupancy.npz")
        collision = np.load(RUN / "occupancy_retry/collision.npz")
        recording = np.load(RUN / "recording/rays.npz")
        path, expected_visual, footprint_start = stage_scene(manifest, grid, collision, recording)
        context = omni.usd.get_context()
        ok, message = await context.open_stage_async(str(path))
        if not ok:
            raise RuntimeError(message)
        stage = context.get_stage()
        if SCENE == "tum":
            visual_info = {"role": "trained SH3 Gaussian, native USD ParticleField3DGaussianSplat",
                           "source_ply_sha256": digest(RUN / "gaussian_result/export/gaussians.ply"),
                           "gaussian_layer_sha256": digest(OUT / "gaussian_visual.usdc")}
            show_prim = stage.GetPrimAtPath(GAUSSIAN)
            assert str(show_prim.GetTypeName()) == "ParticleField3DGaussianSplat"
            assert show_prim.GetAttribute("radiance:sphericalHarmonicsDegree").Get() == 3
            reopened_points = np.asarray(show_prim.GetAttribute("positions").Get())
        else:
            sensor = "RGB-D" if SCENE.startswith("tum") else "LiDAR"
            visual_info = {"role": f"measured {sensor} points, common coordinate transform"}
            show_prim = stage.GetPrimAtPath(VISUAL)
            reopened_points = np.asarray(UsdGeom.Points(show_prim).GetPointsAttr().Get())
        assert UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1
        cache = UsdGeom.XformCache()
        offsets = {}
        for prim, original in ((show_prim, expected_visual), (stage.GetPrimAtPath(FLOOR), collision["floor_v"]),
                               (stage.GetPrimAtPath(OBSTACLES), collision["obstacle_v"])):
            assert cache.GetLocalToWorldTransform(prim) == Gf.Matrix4d(1)
            raw = reopened_points if prim == show_prim else np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            offsets[str(prim.GetPath())] = float(np.max(np.linalg.norm(raw - original, axis=1)))
            assert offsets[str(prim.GetPath())] <= 1e-6
        stage_cache = UsdUtils.StageCache.Get()
        stage_id = stage_cache.Insert(stage).ToLongInt()
        sim = omni.physx.get_physx_simulation_interface()
        sim.attach_stage(stage_id)
        dt, before = 1 / 60, 12
        for k in range(before):
            sim.simulate(dt, k * dt)
            sim.fetch_results()
        query = omni.physx.get_physx_scene_query_interface()
        rows = [check_route(query, route, manifest["footprint_m"], manifest["body_bottom_m"],
                            manifest["floor_plane"]) for route in manifest["routes"]]
        sim.detach_stage()

        # Separate dynamic positive control. Drop the same-sized 1 kg box above
        # a path start and let CPU PhysX settle on the measured floor.
        drop = footprint_start.copy()
        drop[2] += .25
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            robot = stage.GetPrimAtPath(ROBOT)
            UsdGeom.Xformable(robot).GetOrderedXformOps()[0].Set(Gf.Vec3d(*drop.tolist()))
            UsdPhysics.CollisionAPI(robot).GetCollisionEnabledAttr().Set(True)
            UsdPhysics.RigidBodyAPI(robot).GetRigidBodyEnabledAttr().Set(True)
        sim.attach_stage(stage_id)
        for k in range(150):
            sim.simulate(dt, k * dt)
            sim.fetch_results()
        body_state = omni.physx.get_physx_interface().get_rigidbody_transformation(ROBOT)
        if not body_state["ret_val"]:
            raise RuntimeError("PhysX did not find the dynamic footprint actor")
        settled = [float(x) for x in body_state["position"]]
        sim.detach_stage()
        stage_cache.Erase(stage)
        expected_ground = footprint_start[2] - manifest["body_bottom_m"] - manifest["footprint_m"][2] / 2
        resting_error = abs(settled[2] - manifest["footprint_m"][2] / 2 - expected_ground)
        dynamic = {"mass_kg": 1, "steps": 150, "dt_s": dt, "start_world_xyz": drop.tolist(),
                   "settled_world_xyz": settled, "bottom_vs_measured_floor_abs_m": resting_error,
                   "pass": bool(resting_error <= .025 and drop[2] - settled[2] >= .30)}
        passed = sum(row["verdict"] == "PASS" for row in rows)
        rejection = sum(row["verdict"] == "REJECTED_UNKNOWN" for row in rows)
        positive = sum(row["direct_physx"]["collider"] == OBSTACLES for row in rows
                       if row["label"] in ("detour_inflated_obstacle", "occupied_goal_rejected"))
        status = "PASS" if (passed >= 10 and passed == manifest["planned_routes"] and
                            rejection >= 1 and positive >= 1 and dynamic["pass"]) else "FAILED"
        result = {
            "status": status, "isaac_version": Path("/isaac-sim/VERSION").read_text().strip(),
            "kit_build": app.get_kit_version(), "stage": path.name, "stage_sha256": digest(path),
            "route_plan_sha256": digest(route_source), "gpu_dynamics": False, "broadphase": "MBP",
            "engine": "CPU PhysX, static triangle meshes, overlap and continuous box sweeps",
            "meters_per_unit": 1.0, "up_axis": "Z", "gravity_m_s2": manifest["world_gravity"],
            "visual": visual_info,
            "reopened_stage_asset_offsets_m": offsets,
            "reopened_visual_points_n": len(reopened_points),
            "reopened_visual_points_max_delta_m":
                float(np.max(np.linalg.norm(reopened_points - expected_visual, axis=1))),
            "passed_planned_paths": passed, "unknown_goal_rejections": rejection,
            "direct_obstacle_positive_controls": positive, "dynamic_gravity_control": dynamic,
            "routes": rows,
        }
        (OUT / "physx_results.json").write_text(json.dumps(result, indent=2) + "\n")
        fieldnames = [k for k in rows[0] if k not in ("segments", "waypoint_overlap", "floor_probes", "direct_physx")]
        with (OUT / "physx_paths.csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames + ["direct_physx_hit", "direct_collider"])
            writer.writeheader()
            for row in rows:
                writer.writerow({**{k: row[k] for k in fieldnames},
                                 "direct_physx_hit": row["direct_physx"]["hit"],
                                 "direct_collider": row["direct_physx"]["collider"]})
        print(f"M6_PHYSX {status} {passed}/{manifest['planned_routes']} paths {rejection} unknown "
              f"{positive} obstacle positive controls gravity={dynamic}", flush=True)
        # The isolated no-render Kit process can stall during teardown. Shut
        # down after detaching PhysX and finishing all output writes.
        os._exit(0 if status == "PASS" else 2)
    except Exception:
        (OUT / "exception.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        os._exit(1)


asyncio.ensure_future(run())
