"""Reopen the package and execute the velocity-limited patrol in CPU PhysX."""
import asyncio
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import traceback

import carb
import numpy as np
import omni.kit.app
import omni.physics.tensors as tensors
import omni.physx
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils, Vt

from sys import path
path.insert(0, "/code")
from patrol_control import Command, heading, wrap

ROOT = Path("/patrol")
REPORT = Path("/execution")
ROBOT = "/World/PatrolProxy"
FLOOR = "/World/Collision/Floor"
OBSTACLES = "/World/Collision/MeasuredObstacles"
FIXTURE = "/World/ScenarioBarrier"
PREVIEW = "/World/Visual/SurveyPoints"


def dump(file, data):
    file.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def vec(x):
    return carb.Float3(*(float(i) for i in x))


def quat(yaw):
    return carb.Float4(0, 0, math.sin(yaw/2), math.cos(yaw/2))


def cube(stage, name, position, size, color):
    obj = UsdGeom.Cube.Define(stage, name)
    obj.CreateSizeAttr(1.0)
    obj.AddTranslateOp().Set(Gf.Vec3d(*map(float,position)))
    obj.AddScaleOp().Set(Gf.Vec3f(*map(float,size)))
    obj.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return obj


def readback_pose(view):
    pose = view.get_transforms()[0].astype(float, copy=True)
    yaw = math.atan2(2 * (pose[6]*pose[5] + pose[3]*pose[4]),
                     1 - 2*(pose[4]**2 + pose[5]**2))
    return pose[:3], yaw, pose


def build_scene(config, routes, plane):
    original = Usd.Stage.Open(str(ROOT / "original_scene.usda"))
    output = ROOT / "scene.usdc"
    if not original.GetRootLayer().Export(str(output)):
        raise ValueError("Cannot export local metric scene")
    stage = Usd.Stage.Open(str(output))
    stage.RemovePrim("/World/RobotFootprint")
    robot = UsdGeom.Xform.Define(stage, ROBOT)
    initial = routes["loop"]["legs"][0]["reference_base_xyz_m"]
    robot.AddTranslateOp().Set(Gf.Vec3d(*initial[0]))
    robot.AddOrientOp().Set(Gf.Quatf(1, Gf.Vec3f(0)))
    robot.GetPrim().CreateAttribute("fly2twin:modelStatus", Sdf.ValueTypeNames.String).Set("provisional")
    api = UsdPhysics.RigidBodyAPI.Apply(robot.GetPrim())
    api.CreateRigidBodyEnabledAttr(True)
    api.CreateKinematicEnabledAttr(True)
    dimensions = config["model"]["body_dimensions_m"]
    height = config["model"]["ground_clearance_m"]
    chassis = cube(stage, f"{ROBOT}/BodyCollider", [0,0,height+dimensions[2]/2], dimensions, (.10,.76,.68))
    UsdPhysics.CollisionAPI.Apply(chassis.GetPrim()).CreateCollisionEnabledAttr(True)
    for i,(x,y) in enumerate(config["model"]["foot_probe_xy_m"]):
        cube(stage, f"{ROBOT}/VirtualSupportProbe_{i}", [x,y,height/2], [.025,.025,height], (.89,.76,.40))

    relief = UsdGeom.BasisCurves.Define(stage, "/World/Visual/PatrolRoute")
    points = np.array([q for leg in routes["loop"]["legs"] for q in leg["reference_base_xyz_m"]])
    points[:,2] += .03
    relief.CreateTypeAttr("linear")
    relief.CreateCurveVertexCountsAttr([len(points)])
    relief.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype("f4")))
    relief.CreateWidthsAttr([.05])
    relief.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    relief.CreateDisplayColorAttr([Gf.Vec3f(.08,.84,.70)])
    for i, leg in enumerate(routes["loop"]["legs"]):
        p = np.array(leg["reference_base_xyz_m"][0])
        p[2] += .055
        cube(stage, f"/World/Visual/Waypoint_{i}", p, [.08,.08,.11], (.95,.67,.19))
    np.save(ROOT / "lidar_preview.npy", np.asarray(UsdGeom.Points(stage.GetPrimAtPath(PREVIEW)).GetPointsAttr().Get()))
    if not stage.GetRootLayer().Save():
        raise ValueError("Cannot save constructed metric scene")
    return output


def internal_hit(hit):
    return str(hit.collision).startswith(ROBOT + "/") or str(hit.rigid_body) == ROBOT


def rigid_hits(query, shape, center, yaw, delta=None):
    contacts = []
    def receive(hit):
        if not internal_hit(hit):
            contacts.append(str(hit.collision))
        return True
    if delta is None:
        query.overlap_box(vec(shape), vec(center), quat(yaw), receive)
    else:
        travel = float(np.linalg.norm(delta))
        if travel > 1e-8:
            query.sweep_box_all(vec(shape), vec(center), quat(yaw), vec(delta/travel), travel, receive)
    return contacts


class Runner:
    def __init__(self, stage, config, data):
        self.stage, self.config, self.grid = stage, config, data
        self.ctrl = config["controller"]
        self.dt = self.ctrl["dt_s"]
        self.plane = data["floor_plane"]
        self.half = np.asarray(config["model"]["body_dimensions_m"])/2
        self.center_z = self.half[2] + config["model"]["ground_clearance_m"]
        self.sim = omni.physx.get_physx_simulation_interface()
        self.query = omni.physx.get_physx_scene_query_interface()
        self.stage_cache = UsdUtils.StageCache.Get()
        self.stage_id = self.stage_cache.Insert(stage).ToLongInt()
        self.indices = np.zeros(1, dtype=np.uint32)
        self.tick = 0

    def ground(self, xy):
        return float(np.asarray(xy) @ self.plane[:2] + self.plane[2])

    def body_center(self, xyz):
        return xyz + [0,0,self.center_z]

    def step(self):
        self.sim.simulate(self.dt,self.tick*self.dt)
        self.sim.fetch_results()
        self.tick += 1

    def install_case(self, start, yaw, patch):
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            if self.stage.GetPrimAtPath(FIXTURE):
                self.stage.RemovePrim(FIXTURE)
            robot = UsdGeom.Xformable(self.stage.GetPrimAtPath(ROBOT))
            translate, orient = robot.GetOrderedXformOps()
            translate.Set(Gf.Vec3d(*map(float,start)))
            orient.Set(Gf.Quatf(math.cos(yaw/2),Gf.Vec3f(0,0,math.sin(yaw/2))))
            if patch is not None:
                res = float(self.grid["resolution_m"])
                origin = self.grid["grid_origin_m"][:2]
                lo = origin + np.asarray(patch[0])*res
                hi = origin + (np.asarray(patch[1])+1)*res
                midpoint = (lo + hi)/2
                height = self.config["test_barrier_height_m"]
                center = [*midpoint, self.ground(midpoint)+height/2-.01]
                obj = cube(self.stage, FIXTURE, center, [*(hi-lo), height+.02], (.95,.33,.28))
                UsdPhysics.CollisionAPI.Apply(obj.GetPrim()).CreateCollisionEnabledAttr(True)
        self.tick=0
        self.sim.attach_stage(self.stage_id)
        for _ in range(4):
            self.step()
        sim_view = tensors.create_simulation_view("numpy")
        sim_view.set_subspace_roots("/")
        view = sim_view.create_rigid_body_view(ROBOT)
        if view.count != 1 or str(sim_view.device) != "cpu":
            raise RuntimeError(f"Expected one CPU rigid body, got {view.count} on {sim_view.device}")
        return sim_view, view

    def foot_support(self, xyz, yaw):
        c,s = math.cos(yaw),math.sin(yaw)
        offsets = np.asarray(self.config["model"]["foot_probe_xy_m"]) @ np.array([[c,s],[-s,c]])
        hits = 0
        errors = []
        for x,y in xyz[:2] + offsets:
            z = self.ground([x,y])
            hit = self.query.raycast_closest(vec([x,y,z+.08]), vec([0,0,-1]), .18, True)
            if hit["hit"] and str(hit["collision"]) == FLOOR:
                error = abs(float(hit["distance"]) - .08)
                errors.append(error)
                hits += error <= self.ctrl["floor_probe_tolerance_m"]
        return hits, max(errors, default=None)

    def check_nominal(self, route):
        result = []
        points = np.asarray(route["reference_base_xyz_m"])
        for a,b in zip(points, points[1:]):
            yaw = heading(a,b)
            result += rigid_hits(self.query, self.half, self.body_center(a), yaw, b-a)
        return result

    def one(self, name, legs, patch=None, nominal=None, loop=False):
        samples = []
        waypoint_report = []
        start = np.asarray(legs[0]["reference_base_xyz_m"][0],dtype=float)
        initial_yaw = heading(start, legs[0]["reference_base_xyz_m"][1])
        sim_view, view = self.install_case(start, initial_yaw, patch)
        try:
            initial, yaw, initial_pose = readback_pose(view)
            initial_error = float(np.linalg.norm(initial-start))
            initial_yaw_error = abs(wrap(yaw-initial_yaw))
            assert initial_error < 1e-5 and initial_yaw_error < 1e-5
            nominal_hits = self.check_nominal(nominal) if nominal else []
            trajectory_step = 0
            body_sweeps = 0
            overlap_n = 0
            foot_count = 0
            collision_ticks = 0
            floor_misses = 0

            def observe(leg_idx, segment_idx, command_name, v, w, previous):
                nonlocal trajectory_step, body_sweeps, overlap_n, foot_count, collision_ticks, floor_misses
                current, yaw, pose = readback_pose(view)
                hit_paths = rigid_hits(self.query, self.half, self.body_center(current), yaw)
                overlap_n += 1
                if previous is not None and np.linalg.norm(current-previous[0]) > 1e-8:
                    hit_paths += rigid_hits(self.query, self.half, self.body_center(previous[0]), previous[1],
                                            current-previous[0])
                    body_sweeps += 1
                nfeet, foot_err = self.foot_support(current,yaw)
                foot_count += nfeet
                floor_misses += len(self.config["model"]["foot_probe_xy_m"]) - nfeet
                collision_ticks += bool(hit_paths)
                track = {
                    "tick": trajectory_step, "time_s":trajectory_step*self.dt, "leg":leg_idx, "segment":segment_idx,
                    "command":command_name,"cmd_v_m_s":v,"cmd_omega_rad_s":w,
                    "x_m":pose[0],"y_m":pose[1],"z_m":pose[2],"qx":pose[3],"qy":pose[4],"qz":pose[5],"qw":pose[6],
                    "yaw_rad":yaw,"body_hit_paths":"|".join(sorted(set(hit_paths))),
                    "floor_supported_feet_n":nfeet,"floor_probe_max_abs_error_m":foot_err,
                }
                samples.append(track)
                trajectory_step += 1
                return current,yaw

            current,yaw = observe(0, -1, "initial", 0, 0, None)
            command = Command(self.ctrl)
            for i, leg in enumerate(legs):
                p = np.asarray(leg["reference_base_xyz_m"])
                for j, (a,b) in enumerate(zip(p[:-1],p[1:])):
                    travel_heading = heading(a,b)
                    for mode, target_yaw in [("turn",travel_heading),("straight",travel_heading)]:
                        for _ in range(6000):
                            action = command.compute(mode, current[:2], yaw, b[:2], target_yaw)
                            if action is None:
                                break
                            current,yaw = self.move(view, observe, current, yaw, i, j, mode, *action)
                        else:
                            raise RuntimeError(f"Controller iteration cap {name}:{i}:{j}:{mode}")
                err = float(np.linalg.norm(current - p[-1]))
                waypoint_report.append({"leg":leg["id"], "reached_at_tick":trajectory_step-1, "error_m":err})
            if loop:
                for _ in range(6000):
                    action = command.compute("turn", current[:2], yaw, start[:2], initial_yaw)
                    if action is None:
                        break
                    current,yaw = self.move(view, observe, current, yaw, len(legs), -1, "final_turn", *action)
                else:
                    raise RuntimeError("Controller could not restore start yaw")

            trajectory = REPORT / f"trajectory_{name}.csv"
            with trajectory.open("w") as stream:
                writer = csv.DictWriter(stream,fieldnames=samples[0])
                writer.writeheader()
                writer.writerows(samples)
            errors = np.asarray([[r["x_m"],r["y_m"],r["z_m"]] for r in samples])
            d = np.linalg.norm(np.diff(errors,axis=0),axis=1)
            metrics = {
                "id":name,"status":"PASS" if (not collision_ticks and not floor_misses and
                          all(item["error_m"] <= self.ctrl["waypoint_pass_m"] for item in waypoint_report)
                          and (not loop or (np.linalg.norm(current-initial) <= self.ctrl["waypoint_pass_m"]
                                            and abs(wrap(yaw-initial_yaw)) <= self.ctrl["loop_yaw_pass_rad"]))) else "FAIL",
                "observations_n":len(samples), "collision_ticks_n":collision_ticks,
                "overlap_queries_n":overlap_n, "translation_sweeps_n":body_sweeps,
                "foot_probes_n":len(samples)*len(self.config["model"]["foot_probe_xy_m"]),
                "foot_support_hits_n":foot_count,"waypoint_metrics":waypoint_report,
                "initial_pose_xyz_quat_xyzw":initial_pose.tolist(),
                "start_pose_abs_position_error_m":initial_error,"start_pose_abs_yaw_error_rad":initial_yaw_error,
                "end_xyz_m":current.tolist(),"end_yaw_rad":yaw,
                "closed_loop_xyz_error_m":float(np.linalg.norm(current-initial)) if loop else None,
                "closed_loop_yaw_error_rad":abs(wrap(yaw-initial_yaw)) if loop else None,
                "max_actual_speed_xyz_m_s":float(d.max()/self.dt),
                "max_actual_yaw_rate_rad_s":max(abs(wrap(a["yaw_rad"]-b["yaw_rad"])) / self.dt
                                                for a,b in zip(samples[1:],samples[:-1])),
                "duration_s":samples[-1]["time_s"], "actual_path_length_m":float(d.sum()),
                "nominal_forced_sweep_colliders":nominal_hits, "trajectory_file":trajectory.name,
                "trajectory_sha256":sha(trajectory),
            }
        finally:
            del view
            del sim_view
            self.sim.detach_stage()
        return metrics

    def move(self, view, observe, current, yaw, i, j, mode, v, w, direction):
        target_xy = current[:2] + v*self.dt*np.asarray(direction)
        theta = yaw+w*self.dt
        transform = np.asarray([[*target_xy,self.ground(target_xy),0,0,math.sin(theta/2),math.cos(theta/2)]],dtype="f4")
        view.set_kinematic_targets(transform,self.indices)
        self.step()
        return observe(i,j,mode,v,w,(current,yaw))

    def positive_dead_end(self, case):
        def loc(ij):
            xy = self.grid["grid_origin_m"][:2] + (np.asarray(ij)+.5)*float(self.grid["resolution_m"])
            return [*xy,self.ground(xy)]
        a,b = loc(case["start_ij"]), loc(case["goal_ij"])
        # Test the previously reachable ray across the sealing plane.
        y_idx = case["patch_ij_bounds_inclusive"][0][1]
        y = loc([case["start_ij"][0], y_idx])[1]
        through = [a[0], y - .25 if a[1] > y else y + .25, 0]
        through[2] = self.ground(through[:2])
        fabric, body = self.install_case(a, heading(a,through), case["patch_ij_bounds_inclusive"])
        try:
            hits = self.check_nominal({"reference_base_xyz_m":[a,through]})
        finally:
            del body
            del fabric
            self.sim.detach_stage()
        return {"id":case["id"],"forced_probe_hits":hits,"fixture_hit": FIXTURE in hits,
                "start_xyz_m":a,"goal_xyz_m":b}


async def run():
    try:
        config = json.loads((ROOT / "navigation.json").read_text())
        routes = json.loads((ROOT / "routes.json").read_text())
        grid = np.load(ROOT / "traversability.npz")
        scene = ROOT / "scene.usdc"
        if os.environ.get("PATROL_BUILD_STAGE") == "1":
            build_scene(config, routes, grid["floor_plane"])
            print("Wrote", scene, flush=True)
            os._exit(0)
        context = omni.usd.get_context()
        ok,message = await context.open_stage_async(str(scene))
        if not ok:
            raise RuntimeError(message)
        stage = context.get_stage()
        assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0 and UsdGeom.GetStageUpAxis(stage) == "Z"
        assert not stage.GetPrimAtPath(FIXTURE)
        identity = Gf.Matrix4d(1)
        xform = UsdGeom.XformCache()
        collision = np.load(ROOT / "collision.npz")
        asset_readback = {}
        for prim_path, prefix in ((FLOOR,"floor"),(OBSTACLES,"obstacle")):
            prim = stage.GetPrimAtPath(prim_path)
            assert xform.GetLocalToWorldTransform(prim) == identity and prim.HasAPI(UsdPhysics.CollisionAPI)
            mesh = UsdGeom.Mesh(prim)
            points = np.asarray(mesh.GetPointsAttr().Get())
            faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
            error = float(np.linalg.norm(points - collision[prefix+"_v"], axis=1).max())
            assert error <= 1e-6 and np.array_equal(faces,collision[prefix+"_f"])
            asset_readback[prefix] = {"vertices_n":len(points),"triangles_n":len(faces),"max_vertex_delta_m":error}
        pts = UsdGeom.Points(stage.GetPrimAtPath(PREVIEW)).GetPointsAttr().Get()
        asset_readback["LiDAR_visual_points_n"] = len(pts)
        robot = stage.GetPrimAtPath(ROBOT)
        assert UsdPhysics.RigidBodyAPI(robot).GetKinematicEnabledAttr().Get()
        gravity_scene = UsdPhysics.Scene(stage.GetPrimAtPath("/World/PhysicsScene"))
        assert list(gravity_scene.GetGravityDirectionAttr().Get()) == [0,0,-1]
        assert not gravity_scene.GetPrim().GetAttribute("physxScene:enableGPUDynamics").Get()
        runner = Runner(stage,config,grid)
        executions = [runner.one("closed_loop",routes["loop"]["legs"],loop=True)]
        for case in routes["tests"]:
            if case["kind"] in ("local_replan","narrow_passage"):
                executions.append(runner.one(case["id"],[case],case.get("patch_ij_bounds_inclusive"),case.get("nominal")))
        dead_end = runner.positive_dead_end(next(t for t in routes["tests"] if t["kind"]=="sealed_dead_end"))
        runner.stage_cache.Erase(stage)
        accepted = all(e["status"]=="PASS" for e in executions)
        positives = sum(FIXTURE in e["nominal_forced_sweep_colliders"] for e in executions)
        status = "PASS" if accepted and positives >= 1 and dead_end["fixture_hit"] else "FAIL"
        receipt = {
            "status":status,"isaac_sim_version":Path("/isaac-sim/VERSION").read_text().strip(),
            "kit_build":omni.kit.app.get_app().get_kit_version(),
            "stage":"scene.usdc","stage_sha256":sha(scene),"stage_up_axis":"Z","stage_meters_per_unit":1.0,
            "stage_gravity_m_s2":[0,0,-float(gravity_scene.GetGravityMagnitudeAttr().Get())],
            "engine":"CPU PhysX kinematic targets + rigid body state readback",
            "asset_readback":asset_readback, "successful_executions_n":sum(e["status"]=="PASS" for e in executions),
            "execution_count":len(executions), "forced_fixture_hits_n":positives,
            "dead_end_physx":dead_end, "executions":executions,
        }
        dump(REPORT / "physx_execution.json",receipt)
        for row in executions:
            print(row["id"],row["status"],row["observations_n"],row["collision_ticks_n"],
                  row["foot_support_hits_n"],"/",row["foot_probes_n"],flush=True)
        print("P0_PHYSX",status,"positive fixture sweeps",positives,"dead end fixture",dead_end,flush=True)
        os._exit(0 if status=="PASS" else 2)
    except Exception:
        (REPORT / "exception.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        os._exit(1)


asyncio.ensure_future(run())
