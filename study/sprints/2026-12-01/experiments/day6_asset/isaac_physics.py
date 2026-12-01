"""Executed by Kit's script extension in the Isaac Sim 5 image."""

import asyncio
import hashlib
import json
from pathlib import Path
import traceback

import carb
import numpy as np
import omni.kit.app
import omni.physx
import omni.usd
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils, Vt


OUT = Path("/d6")
VISUAL = "/World/Truck/Visual"
COLLIDER = "/World/Truck/Collider"


def mesh(stage, name, vertices, faces):
    m = UsdGeom.Mesh.Define(stage, name)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype="i4")))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1)))
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    m.CreateDoubleSidedAttr(True)
    m.CreateExtentAttr([Gf.Vec3f(*vertices.min(0).tolist()), Gf.Vec3f(*vertices.max(0).tolist())])
    return m


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stage_usd(data, manifest):
    path = OUT / "truck_collision.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    truck = UsdGeom.Xform.Define(stage, "/World/Truck")
    truck.GetPrim().CreateAttribute("fly2twin:scanOrigin", Sdf.ValueTypeNames.Double3).Set(
        Gf.Vec3d(*manifest["scan_origin_m"]))
    vs = mesh(stage, VISUAL, data["visual_vertices"], data["faces"])
    if data["colors"].shape != data["visual_vertices"].shape:
        raise ValueError("color must be a 3-channel value for every visual vertex")
    UsdGeom.PrimvarsAPI(vs).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex).Set(
        Vt.Vec3fArray.FromNumpy(data["colors"]))
    collision = mesh(stage, COLLIDER, data["collision_vertices"], data["faces"])
    collision.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(collision.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(collision.GetPrim()).CreateApproximationAttr("none")
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    cpu = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    cpu.CreateEnableGPUDynamicsAttr(False)
    cpu.CreateBroadphaseTypeAttr("MBP")
    stage.GetRootLayer().Save()
    return path


async def run():
    app = omni.kit.app.get_app()
    try:
        manifest = json.loads((OUT / "mesh_payload.json").read_text())
        payload = OUT / "mesh_payload.npz"
        if digest(payload) != manifest["payload_sha256"]:
            raise ValueError("payload SHA-256 mismatch")
        with np.load(payload, allow_pickle=False) as data:
            usd = stage_usd(data, manifest)
        context = omni.usd.get_context()
        success, message = await context.open_stage_async(str(usd))
        if not success:
            raise RuntimeError(message)
        reopened = context.get_stage()
        vis = UsdGeom.Mesh.Get(reopened, VISUAL)
        col = UsdGeom.Mesh.Get(reopened, COLLIDER)
        points = np.asarray(col.GetPointsAttr().Get())
        on_disk_delta = float(np.max(np.linalg.norm(points - np.asarray(vis.GetPointsAttr().Get()), axis=1)))
        face_count = len(col.GetFaceVertexCountsAttr().Get())
        colors = UsdGeom.PrimvarsAPI(vis).GetPrimvar("displayColor").Get()
        if len(colors) != len(points):
            raise ValueError("vertex colors did not survive the USD roundtrip")
        if not col.GetPrim().HasAPI(UsdPhysics.CollisionAPI) or face_count != manifest["triangles"]:
            raise ValueError("collision schema missing or face count changed")
        up_axis = UsdGeom.GetStageUpAxis(reopened)
        meters = UsdGeom.GetStageMetersPerUnit(reopened)
        if up_axis != "Z" or meters != 1.0 or on_disk_delta > 1e-4:
            raise ValueError("reopened coordinate gate failed")
        cache = UsdUtils.StageCache.Get()
        stage_id = cache.Insert(reopened).ToLongInt()
        sim = omni.physx.get_physx_simulation_interface()
        sim.attach_stage(stage_id)
        steps = 24
        for step in range(steps):
            sim.simulate(1.0 / 60, step / 60)
            sim.fetch_results()
        interface = omni.physx.get_physx_scene_query_interface()
        rows = []
        for ray in manifest["rays"]:
            hit = interface.raycast_closest(carb.Float3(*ray["origin"]), carb.Float3(*ray["direction"]),
                                            ray["max_distance_m"])
            actual = bool(hit["hit"])
            distance = float(hit["distance"]) if actual else None
            path = str(hit["collision"]) if actual else None
            delta = abs(distance - ray["expected_distance_m"]) if actual and ray["expected_hit"] else None
            rows.append({**ray, "physx_hit": actual, "physx_distance_m": distance, "physx_collider": path,
                         "distance_delta_m": delta,
                         "matches": actual == ray["expected_hit"] and (not actual or (path == COLLIDER and delta <= .002))})
        sim.detach_stage()
        cache.Erase(reopened)
        status = "PASS" if all(row["matches"] for row in rows) else "FAILED"
        version = Path("/isaac-sim/VERSION").read_text().strip()
        result = {"status": status, "isaac_version": version, "kit_build": app.get_kit_version(),
                  "physics": "CPU PhysX, static triangle mesh, MBP broadphase, GPU dynamics disabled",
                  "usd": str(usd), "usd_sha256": digest(usd), "face_count": face_count, "vertex_count": len(points), "visual_color_count": len(colors),
                  "up_axis": up_axis, "meters_per_unit": meters, "visual_collision_max_delta_m": on_disk_delta,
                  "gravity": "test convention, measured gravity absent", "explicit_cpu_steps": steps, "step_dt_s": 1.0 / 60,
                  "matches": sum(r["matches"] for r in rows), "total": len(rows), "rays": rows}
        (OUT / "isaac_probe.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"D6_PHYSX {status} {result['matches']}/{result['total']}", flush=True)
        app.post_quit(0 if status == "PASS" else 2)
    except Exception:
        (OUT / "exception.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        app.post_quit(1)


asyncio.ensure_future(run())
