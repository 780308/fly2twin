"""Independently reopen the delivered scene and verify its default stationary robot."""
from collections import defaultdict
from pathlib import Path
import sys

import carb
import numpy as np
import omni.physics.tensors as tensors
import omni.physx
import omni.usd
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils

sys.path[:0] = [str(Path(__file__).parent), "/dynamics"]
from robot import BASE, ROBOT, SCENE, WHEELS
from safety import MapGuard
from scene import FLOOR
from telemetry import Contacts, attitude, write_csv
from scene_common import ROOT, OUTPUT, get_json, put_json, require, run_kit_task, sha256

OBSTACLES = "/World/Collision/MeasuredObstacles"
VISUAL = "/World/Visual"
GUIDES = "/World/NavigationEvidence"
GUARD = f"{GUIDES}/virtual_unknown_guard"


def xyz(vector):
    return carb.Float3(*(float(i) for i in vector))


def floor_hit(query, x, y, z):
    hits = []
    above = []
    def record(hit):
        path = str(hit.collision)
        if path == FLOOR:
            hits.append(float(hit.position[2]))
        elif not path.startswith(ROBOT + "/"):
            above.append(path)
        return True

    query.raycast_all(xyz([x, y, z+.30]), xyz([0., 0., -1.]), .39, record, True)
    require(hits, f"PhysX floor ray missed ({x:.6f}, {y:.6f})")
    return max(hits), above


def check_stage(stage, geometry, preflight, model):
    require(UsdGeom.GetStageMetersPerUnit(stage) == 1 and UsdGeom.GetStageUpAxis(stage) == "Z", "Stage coordinate convention")
    stage_base = stage.GetDefaultPrim()
    require(stage_base.GetPath().pathString == "/World", "Default stage prim")
    measured = np.asarray(stage_base.GetAttribute("fly2twin:TWorldFromFASTLIO").Get()).T
    require(np.array_equal(measured, np.asarray(preflight["world_from_fastlio"])), "World/FAST-LIO transform changed")
    files = {Path(layer.realPath).name for layer in stage.GetUsedLayers() if layer.realPath}
    require(files == {ROOT.name, "phase6_measured_scene.usdc", "burger_dynamics.usda"}, f"Stage layer stack {files}")
    for location, kind in ((FLOOR, "floor"), (OBSTACLES, "obstacle")):
        mesh = UsdGeom.Mesh.Get(stage, location)
        prim = mesh.GetPrim()
        require(mesh and prim.HasAPI(UsdPhysics.CollisionAPI) and not prim.HasAPI(UsdPhysics.RigidBodyAPI),
                f"{location} must be a static collision mesh")
        require(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get(), f"Disabled collider {location}")
        require(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "none", f"Collider is not a triangle mesh {location}")
        require(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) == Gf.Matrix4d(1.),
                f"Map geometry transformed at {location}")
        require(mesh.ComputePurpose() == UsdGeom.Tokens.guide, f"Collision purpose {location}")
        require(np.array_equal(np.asarray(mesh.GetPointsAttr().Get()), geometry[f"{kind}_v"]) and
                np.array_equal(np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3), geometry[f"{kind}_f"]),
                f"Geometry changed on USD reopened collider {location}")
    for parent in (VISUAL, GUIDES):
        for prim in Usd.PrimRange(stage.GetPrimAtPath(parent)):
            require(not prim.HasAPI(UsdPhysics.CollisionAPI), f"Overlay contains collider {prim.GetPath()}")
    guard = stage.GetPrimAtPath(GUARD)
    require(guard.GetAttribute("fly2twin:virtualUnknownGuard").Get() is True, "Missing virtual Unknown distinction")
    floor_visual = UsdGeom.Mesh.Get(stage, f"{VISUAL}/MeasuredFloor")
    require(np.array_equal(np.asarray(floor_visual.GetPointsAttr().Get()), geometry["floor_v"]), "Floor visual moved")
    lower = UsdGeom.Mesh.Get(stage, f"{VISUAL}/MeasuredObstacleCutaway")
    upper = UsdGeom.Mesh.Get(stage, f"{VISUAL}/MeasuredObstacleOverhead")
    cut = geometry["obstacle_v"][geometry["obstacle_f"], 2].min(axis=1) >= preflight["visual_cut_world_z_m"]
    for layer, triangles in ((lower, geometry["obstacle_f"][~cut]), (upper, geometry["obstacle_f"][cut])):
        require(np.array_equal(np.asarray(layer.GetPointsAttr().Get()), geometry["obstacle_v"]) and
                np.array_equal(np.asarray(layer.GetFaceVertexIndicesAttr().Get()).reshape((-1, 3)), triangles),
                f"Presentation moved or added obstacle triangles {layer.GetPath()}")
    phys = stage.GetPrimAtPath(SCENE)
    scene = UsdPhysics.Scene(phys)
    gravity = np.asarray(scene.GetGravityDirectionAttr().Get())*scene.GetGravityMagnitudeAttr().Get()
    require(np.allclose(gravity, preflight["measured_gravity_world_m_s2"], atol=1e-5), "Stage gravity mismatch")
    require(phys.GetAttribute("physxScene:enableGPUDynamics").Get() is False, "Stage requests GPU dynamics")
    require(phys.GetAttribute("physxScene:timeStepsPerSecond").Get() == round(1/model["physics"]["dt_s"]), "Physics rate changed")
    root = stage.GetPrimAtPath(ROBOT)
    require(root.HasAPI(UsdPhysics.ArticulationRootAPI), "Missing inherited articulation")
    bodies = {}
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            data = UsdPhysics.RigidBodyAPI(prim)
            path = str(prim.GetPath())
            require(path.startswith(ROBOT + "/") and data.GetRigidBodyEnabledAttr().Get() and
                    not data.GetKinematicEnabledAttr().Get(), f"Expected only dynamic robot bodies {path}")
            mass = UsdPhysics.MassAPI(prim)
            bodies[str(path)] = {"mass_kg": mass.GetMassAttr().Get(), "center_of_mass_m": list(mass.GetCenterOfMassAttr().Get()),
                                 "principal_inertia_kg_m2": list(mass.GetDiagonalInertiaAttr().Get())}
    wheel_rows = {}
    for side in WHEELS:
        path = f"{ROBOT}/{side}"
        tire = UsdGeom.Cylinder.Get(stage, f"{path}/Tire")
        joint = UsdPhysics.RevoluteJoint.Get(stage, f"{ROBOT}/Joints/{side}")
        drive = UsdPhysics.DriveAPI.Get(joint.GetPrim(), "angular")
        require(tire.GetAxisAttr().Get() == joint.GetAxisAttr().Get() == "Y" and
                np.isclose(tire.GetRadiusAttr().Get(), model["wheel"]["radius_m"]) and
                drive.GetTypeAttr().Get() == "force" and drive.GetTargetVelocityAttr().Get() == 0.,
                f"Historical drive geometry mismatch {side}")
        wheel_rows[side] = {"joint_axis": "Y", "anchor_relative_to_base_m": list(joint.GetLocalPos0Attr().Get()),
                            "radius_m": tire.GetRadiusAttr().Get(), "width_m": tire.GetHeightAttr().Get(),
                            "drive_max_force_Nm": drive.GetMaxForceAttr().Get(), "target_velocity_deg_s": 0.}
    require(len(bodies) == 4, "Expected Phase VI chassis, two driven wheels and support sphere")
    track = wheel_rows[WHEELS[0]]["anchor_relative_to_base_m"][1] - wheel_rows[WHEELS[1]]["anchor_relative_to_base_m"][1]
    require(np.isclose(track, model["wheel"]["track_m"]), "Wrong wheel track")
    return {"layers": sorted(files), "meters_per_unit": 1., "up_axis": "Z", "gravity_m_s2": gravity.tolist(),
            "static_colliders": [FLOOR, OBSTACLES], "track_m": float(track), "wheel_dimensions": wheel_rows,
            "rigid_bodies": bodies, "total_mass_kg": sum(body["mass_kg"] for body in bodies.values())}


def static_contact(stage, geometry, preflight, model, scene, refresh_targets):
    sim = omni.physx.get_physx_simulation_interface()
    query = omni.physx.get_physx_scene_query_interface()
    cache = UsdUtils.StageCache.Get()
    stage_id = cache.Insert(stage).ToLongInt()
    dt = model["physics"]["dt_s"]
    contact = Contacts(FLOOR, dt)
    subscriber = sim.subscribe_contact_report_events(contact.receive)
    origin = np.asarray(UsdGeom.Xformable.Get(stage, BASE).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation())
    recorded_spawn = np.asarray(get_json(OUTPUT / "composition.json")["authored_initial_base_xyz_m"])
    require(np.linalg.norm(origin - recorded_spawn) < 1e-9, "Default USD spawn does not match authored placement")
    guard = MapGuard(OUTPUT / "costmap.npz", model)
    require(guard.clearance(origin[:2], origin[:2]) >= guard.margin, "Start violates Known Free envelope")
    blocked_probes = []
    for row in preflight["non_free_goal_controls"]:
        xy = np.asarray(row["xy_m"])
        zero_motion_margin = guard.clearance(xy, xy)
        require(zero_motion_margin < guard.margin, "Runtime MapGuard admitted non-Free cell")
        blocked_probes.append({"label": row["label"], "xy_m": xy.tolist(), "clearance_m": zero_motion_margin})
    outside = guard.origin - guard.cell
    outside_clearance = guard.clearance(outside, outside)
    require(outside_clearance < guard.margin, "Runtime MapGuard admitted outside of map")
    rows = []
    reached = {}
    steps = round(2. / dt)
    try:
        sim.attach_stage(stage_id)
        sim.simulate(dt, 0.)
        sim.fetch_results()
        view = tensors.create_simulation_view("numpy")
        view.set_subspace_roots("/")
        base = view.create_rigid_body_view(BASE)
        drive = view.create_articulation_view(ROBOT)
        require(base.count == drive.count == 1 and str(view.device) == "cpu", "Expected one CPU articulation")
        wheel_views = {wheel: view.create_rigid_body_view(f"{ROBOT}/{wheel}") for wheel in WHEELS}
        dof_names = list(drive.shared_metatype.dof_names)
        wheel_indices = [dof_names.index(wheel) for wheel in WHEELS]
        zero_targets = np.zeros((1, len(dof_names)), dtype=np.float32)
        articulation_index = np.zeros(1, dtype=np.uint32)
        for tick in range(1, steps + 1):
            if tick > 1:
                if refresh_targets:
                    drive.set_dof_velocity_targets(zero_targets, articulation_index)
                sim.simulate(dt, (tick-1)*dt)
                sim.fetch_results()
            ground, blocked, collision, support = contact.at_tick(tick)
            pose = base.get_transforms()[0].astype(float)
            velocity = base.get_velocities()[0].astype(float)
            roll, pitch, yaw = attitude(pose)
            joint_rates = drive.get_dof_velocities()[0, wheel_indices]
            rows.append({
                "tick": tick, "time_s": tick*dt, "base_x_m": pose[0], "base_y_m": pose[1], "base_z_m": pose[2],
                "roll_rad": roll, "pitch_rad": pitch, "yaw_rad": yaw,
                "linear_speed_m_s": np.linalg.norm(velocity[:3]), "angular_speed_rad_s": np.linalg.norm(velocity[3:]),
                "left_wheel_rad_s": float(joint_rates[0]), "right_wheel_rad_s": float(joint_rates[1]),
                "support_links_n": support, "ground_force_N": ground, "other_contact_force_N": collision,
                "other_contact_paths": "|".join(blocked)})
        cases = preflight["routes"] if refresh_targets else {}
        for name, case in cases.items():
            surface = geometry[f"route_{name}"]
            phys_z = [floor_hit(query, x, y, z) for x, y, z in surface]
            errors = [abs(z - hit[0]) for z, hit in zip(surface[:, 2], phys_z)]
            check_clear = sorted({path for _, others in phys_z for path in others})
            require(max(errors) < 1e-4 and not check_clear, f"Unexpected mesh discontinuity or route obstruction {name}")
            require(len(errors) == case["ground_samples_n"], "Route sampling receipt changed")
            reached[name] = {"downward_physx_rays_n": len(errors), "max_intersection_delta_m": max(errors),
                             "unexpected_collider_paths": check_clear}
        for wheel, tire in wheel_views.items():
            wx, wy, wz, qx, qy, qz, qw = tire.get_transforms()[0].astype(float)
            floor_z, _ = floor_hit(query, wx, wy, wz)
            axle_z = 2*(qy*qz + qw*qx)
            dimensions = scene["wheel_dimensions"][wheel]
            extent = (dimensions["radius_m"] * np.sqrt(max(0., 1-axle_z**2)) +
                      .5*dimensions["width_m"]*abs(axle_z))
            dimensions["settled_world_axle_xyz_m"] = [wx, wy, wz]
            dimensions["settled_lowest_tire_z_m"] = wz-extent
            dimensions["settled_floor_under_axle_z_m"] = floor_z
            dimensions["settled_tire_gap_to_under_axle_floor_m"] = wz-extent-floor_z
        end_floor, _ = floor_hit(query, *pose[:3])
    finally:
        subscriber = None
        omni.physx.get_physx_interface().reset_simulation()
        sim.detach_stage()
    prefix = "settle" if refresh_targets else "passive_settle"
    state_path = OUTPUT / f"{prefix}_state.csv"
    contacts_path = OUTPUT / f"{prefix}_contacts.csv"
    write_csv(state_path, rows)
    write_csv(contacts_path, contact.rows, Contacts.COLUMNS)
    tail = rows[-60:]
    last_contact_tick = max((r["tick"] for r in contact.rows if r["kind"] == "ground"
                             and r["normal_impulse_N_s"] > 1e-5), default=0)
    # PhysX clears positive impulse callbacks when an uncommanded articulation
    # sleeps. Evaluate actual support before report cessation in that experiment.
    support_window = tail if refresh_targets else rows[max(0, last_contact_tick-30):last_contact_tick]
    last_ticks = {row["tick"] for row in support_window}

    positive = defaultdict(set)
    separations = defaultdict(list)
    vertical_forces = defaultdict(float)
    for row in contact.rows:
        if row["tick"] in last_ticks and row["kind"] == "ground":
            vertical_forces[row["tick"]] += row["normal_impulse_N_s"] * abs(row["normal_z"]) / dt
        if row["tick"] in last_ticks and row["kind"] == "ground" and row["normal_impulse_N_s"] > 1e-5:
            link = row["link"].split("/")[-1]
            positive[link].add(row["tick"])
            separations[link].append(row["separation_m"])
    coordinates = np.array([[row["base_x_m"], row["base_y_m"], row["base_z_m"]] for row in tail])
    metrics = {
        "cpu_steps": steps, "dt_s": dt, "duration_s": dt*steps, "tail_ticks": len(tail),
        "initial_authored_base_xyz_m": origin.tolist(), "final_base_xyz_m": pose[:3].tolist(),
        "final_base_height_over_physx_floor_m": float(pose[2]-end_floor),
        "base_drop_from_initial_authored_pose_m": float(origin[2]-pose[2]),
        "tail_position_range_m": float(np.linalg.norm(np.ptp(coordinates, axis=0))),
        "tail_max_linear_speed_m_s": float(max(row["linear_speed_m_s"] for row in tail)),
        "tail_max_abs_roll_pitch_deg": float(np.degrees(max(abs(row[k]) for row in tail for k in ("roll_rad", "pitch_rad")))),
        "support_window_tick_range": [min(last_ticks), max(last_ticks)] if last_ticks else None,
        "last_positive_reported_support_tick": last_contact_tick,
        "mean_vertical_ground_force_in_support_window_N": float(np.mean([vertical_forces[tick] for tick in sorted(last_ticks)]))
                                                          if last_ticks else 0.,
        "vertical_force_method": "Sum of absolute normal impulses projected onto world Z and divided by the physics step",
        "tail_ground_force_samples_reported": sum(row["ground_force_N"] > .01 for row in tail),
        "tail_max_speed_1_mm_s_diagnostic": "PASS" if max(row["linear_speed_m_s"] for row in tail) < .001 else "FAIL",
        "tail_max_speed_under_phase6_still_reference_20_mm_s": bool(max(row["linear_speed_m_s"] for row in tail) < .02),
        "expected_static_weight_N": scene["total_mass_kg"]*abs(scene["gravity_m_s2"][2]),
        "non_support_contact_samples": sum(bool(row["other_contact_paths"]) for row in rows),
        "positive_support_ticks_by_link": {k: len(v) for k, v in positive.items()},
        "support_separation_min_max_m": {k: [min(v), max(v)] for k, v in separations.items()},
        "wheel_velocity_targets": ("Historical zero wheel velocity targets refreshed at each step to keep force readback awake"
                                   if refresh_targets else "No body, joint, or pose writes after opening; authored zero targets"),
        "quiet_tail_interpretation": (None if refresh_targets else
                                      "After the last positive contact report, reported force samples are absent; resting pose remains measured"),

        "route_floor_raycasts": reached, "mapguard_rejected_goals": blocked_probes,
        "mapguard_outside_map_probe": {"xy_m": outside.tolist(), "clearance_m": outside_clearance},
        "mapguard_margin_m": guard.margin,
    }
    thresholds = {
        "zero_non_support_impulses": metrics["non_support_contact_samples"] == 0,
        "both_driven_wheels_within_2_mm_of_floor": all(
            abs(scene["wheel_dimensions"][k]["settled_tire_gap_to_under_axle_floor_m"]) < .002 for k in WHEELS),
    }
    if refresh_targets:
        thresholds.update({
            "both_driven_wheels_support_at_least_95_percent_of_tail": all(
                len(positive[k]) >= .95*len(tail) for k in WHEELS),
            "vertical_support_within_10_percent_of_weight": abs(
                metrics["mean_vertical_ground_force_in_support_window_N"] / metrics["expected_static_weight_N"]-1) < .10,
        })
    else:
        thresholds.update({
            "both_driven_wheels_report_positive_floor_impulse_before_tail": all(len(positive[k]) > 0 for k in WHEELS),
            "base_descended_from_initial_pose": metrics["base_drop_from_initial_authored_pose_m"] > 0,
            "tail_translation_range_under_1_mm": metrics["tail_position_range_m"] < .001,
            "tail_linear_speed_under_1_mm_s": metrics["tail_max_linear_speed_m_s"] < .001,
            "tail_abs_roll_pitch_under_2_deg": metrics["tail_max_abs_roll_pitch_deg"] < 2.,
        })
    return {"metrics": metrics, "criteria": thresholds, "pass": all(thresholds.values()),
            "wheel_dimensions": scene["wheel_dimensions"],
            "state_csv": state_path.name, "contacts_csv": contacts_path.name,
            "state_csv_sha256": sha256(state_path), "contacts_csv_sha256": sha256(contacts_path)}


async def run():
    context = omni.usd.get_context()
    success, details = await context.open_stage_async(str(ROOT))
    require(success, details)
    stage = context.get_stage()
    model = get_json(OUTPUT / "model.json")
    preflight = get_json(OUTPUT / "scene_preflight.json")
    with np.load(OUTPUT / "assembly_inputs.npz") as geometry:
        scene = check_stage(stage, geometry, preflight, model)
        settlement = static_contact(stage, geometry, preflight, model, scene, refresh_targets=True)
        await context.close_stage_async()
        success, details = await context.open_stage_async(str(ROOT))
        require(success, details)
        stage = context.get_stage()
        passive_scene = check_stage(stage, geometry, preflight, model)
        passive = static_contact(stage, geometry, preflight, model, passive_scene, refresh_targets=False)
        await context.close_stage_async()
    put_json(OUTPUT / "scene_validation.json", {
        "scene_sha256": sha256(ROOT), "engine": "Isaac Sim CPU PhysX; independently reopened",
        "coordinate_and_topology_readback": scene,
        "default_robot_static_contact": settlement,
        "passive_robot_static_contact": passive,
        "contact_gate": {"pass": passive["pass"] and settlement["pass"],
                         "basis": "Uncommanded default position stability and landing, plus sustained support with historical zero-velocity control"},
    })
    require(settlement["pass"], f"Zero-command robot contact criteria failed {settlement['criteria']}")
    require(passive["pass"], f"Uncommanded robot contact criteria failed {passive['criteria']}")


run_kit_task(run, "validation")
