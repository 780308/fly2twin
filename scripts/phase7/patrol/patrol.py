"""Run the packaged S20 stage using the Phase VI wheel controller and CPU PhysX."""
from copy import deepcopy
import csv
from dataclasses import dataclass
import inspect
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

import carb
import omni.physics.tensors as tensors
import omni.physx
import omni.usd
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

PHASE6 = Path(__file__).resolve().parents[2] / "phase6"
sys.path[:0] = [str(PHASE6 / "dynamics"), str(PHASE6 / "scenes")]
from controller import heading
from live_sensor import Monitor
from robot import BASE, ROBOT, SCENE, WHEELS, box, collision
from runner import CaseRun
from safety import MapGuard
from scene import spawn
from telemetry import sha

OBSTACLE = "/World/PhaseVIITestFixtures/unmapped_test_block"


@dataclass(frozen=True)
class Frame:
    """Live solver state at one physics tick. The hook may await Kit rendering."""
    stage: Usd.Stage
    case_id: str
    tick: int
    t_s: float
    phase: str
    state: dict
    planned_xy_m: list
    events: list
    rays: list


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


class PatrolSensor(Monitor):
    """Keep the last actual scan available for the recorder as well as its CSV."""

    def __init__(self, case, guard, query, output, collect_rays):
        super().__init__(case, guard, query, output)
        self.collect_rays = collect_rays
        self.rays = []

    def scan(self, state, tick, dt):
        start = self.log.stat().st_size
        hits = super().scan(state, tick, dt)
        if self.collect_rays:
            with self.log.open(newline="") as stream:
                header = next(csv.reader([stream.readline()]))
                stream.seek(start)
                self.rays = [
                    {key: (row[key] if key == "collider" else float(row[key]) if row[key] else None)
                     for key in header} for row in csv.DictReader(stream, fieldnames=header)
                ]
                origin = state["pose"][:3] + self.sensor_offset(state["pose"][3:])
                for ray in self.rays:
                    ray["origin_xyz_m"] = origin.tolist()
        return hits

    def sensor_offset(self, rotation):
        from live_sensor import rotate
        return rotate(rotation, self.cfg["translation_from_base_m"])


class PatrolRun(CaseRun):
    def __init__(self, stage, experiment, case, model, guard, output, on_frame, frame_stride):
        super().__init__(stage, experiment, case, case["id"], model, guard, output)
        self.on_frame = on_frame
        self.frame_stride = frame_stride
        self.last_frame = -1
        self.events = []
        self.read_sensor_events_n = 0
        self.active_points = self.points
        self.fixture = case.get("during_motion_obstacle")
        self.fixture_activated = False
        self.resume_recorded = False

    def install(self):
        # The caller always opens a fresh stage. Preserve its native viewport
        # session prims while the historical pre-motion pose is authored.
        session = self.stage.GetSessionLayer()
        with Usd.EditContext(self.stage, session):
            spawn(self.stage, self.case, self.experiment, self.cfg)
        self.stage.SetEditTarget(session)
        self.subscriber = self.sim.subscribe_contact_report_events(self.contacts.receive)
        self.sim.attach_stage(self.stage_id)
        self.sim.simulate(self.dt, 0.)
        self.sim.fetch_results()
        self.sim_view = tensors.create_simulation_view("numpy")
        self.sim_view.set_subspace_roots("/")
        self.base = self.sim_view.create_rigid_body_view(BASE)
        self.drive = self.sim_view.create_articulation_view(ROBOT)
        require(self.base.count == self.drive.count == 1 and str(self.sim_view.device) == "cpu",
                "Expected one CPU differential drive articulation and one chassis")
        self.dofs = list(self.drive.shared_metatype.dof_names)
        self.wheel_indices = [self.dofs.index(name) for name in WHEELS]
        self.targets = np.zeros((1, len(self.dofs)), dtype=np.float32)
        self.observe("settle", -1, np.zeros(2), (0., [], 0., 0))

    def note(self, event, **data):
        self.events.append({
            "event": event, "tick": int(self.tick), "t_s": self.tick*self.dt,
            "robot_xy_m": self.state["pose"][:2].tolist(),
            "robot_speed_m_s": float(np.linalg.norm(self.state["velocity"][:2])), **data,
        })

    async def frame(self, phase, force=False):
        if not self.on_frame or self.tick == self.last_frame or (not force and self.tick % self.frame_stride):
            return
        # PhysX copies solved transforms to the USD stage for Hydra readback.
        # The robot pose continues to be integrated exclusively by the solver.
        omni.physx.get_physx_interface().update_transformations(False, True, False, False)
        actual_transform = UsdGeom.Xformable.Get(self.stage, BASE).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        rendered_xyz = np.asarray(actual_transform.ExtractTranslation())
        require(np.linalg.norm(rendered_xyz-self.state["pose"][:3]) < 2e-5,
                f"Solver USD writeback does not match the live base at tick {self.tick}")
        packet = Frame(self.stage, self.name, self.tick, self.tick*self.dt, phase, self.state,
                       self.active_points.tolist(), list(self.events), self.monitor.rays if self.monitor else [])
        value = self.on_frame(packet)
        if inspect.isawaitable(value):
            await value
        self.last_frame = self.tick

    async def advance(self, command=(0., 0.), phase="hold", leg=-1, brake=False):
        result = super().step(command, phase, leg, brake)
        await self.frame(phase)
        return result

    async def hold_live(self, seconds, phase, brake=False):
        still = 0
        for _ in range(round(seconds/self.dt)):
            alive = await self.advance(phase=phase, brake=brake)
            speed = np.linalg.norm(self.state["velocity"][:2])
            still = still+1 if speed < self.control.cfg["stopped_speed_m_s"] else 0
            self.longest_still_n = max(self.longest_still_n, still)
            if not alive and not brake:
                break

    async def rotate_live(self, yaw, leg, phase):
        before = self.tick
        while self.terminated is None:
            command = self.control.turn(self.state, yaw)
            if command is None:
                break
            await self.advance(command, phase, leg)
        if before != self.tick:
            self.note("turn_completed", phase=phase, leg=leg, ticks=self.tick-before, target_yaw_rad=yaw,
                      actual_yaw_rad=self.state["yaw"])

    def maybe_inject(self):
        if not self.fixture or self.fixture_activated:
            return
        start, target = self.points[[0, -1]]
        direction = (target-start) / np.linalg.norm(target-start)
        progress = float((self.state["pose"][:2]-start) @ direction)
        speed = np.linalg.norm(self.state["velocity"][:2])
        if progress < self.fixture["trigger_progress_m"] or speed < self.fixture["trigger_min_speed_m_s"]:
            return
        require(self.monitor.phase == "tracking", "Obstacle must be inserted before any detection or braking")
        require(not self.stage.GetPrimAtPath(OBSTACLE), "Trial obstacle was present before injection")
        require(np.array_equal(self.guard.state, self.monitor.initial), "Planner map changed before injection")
        spec = self.fixture
        x, y, z = spec["center_xyz_m"]
        origin = carb.Float3(x, y, z+spec["size_xyz_m"][2]/2+.03)
        direction_down = carb.Float3(0., 0., -1.)
        before = self.query.raycast_closest(origin, direction_down, .06, True)
        require(not before["hit"], "Mapped geometry occupies the obstacle injection volume")
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            prim = box(self.stage, OBSTACLE, spec["center_xyz_m"], spec["size_xyz_m"], (.95, .22, .035))
            material = UsdShade.Material.Get(self.stage, "/World/PhaseVIMaterials/body")
            collision(prim, self.cfg["physics"], material)
            prim.CreateAttribute("fly2twin:role", Sdf.ValueTypeNames.String).Set(
                "Injected online test obstacle. Independent of the measured stage and of the planner.")
        self.sim.flush_changes()
        after = self.query.raycast_closest(origin, direction_down, .06, True)
        require(after["hit"] and str(after["collision"]) == OBSTACLE, "Live PhysX did not register the collider")
        self.fixture_activated = True
        self.note("obstacle_activated", collider=OBSTACLE, progress_m=progress, initial_stage_had_prim=False,
                  initial_map_still_unchanged=True, collider_query_before_hit=False,
                  collider_query_after_hit_distance_m=float(after["distance"]), **spec)

    def sensor_update(self):
        if not self.monitor:
            return None
        update = self.monitor.observe(self.state, self.tick, self.dt, self.active_points[-1])
        for event in self.monitor.events[self.read_sensor_events_n:]:
            self.events.append(event.copy())
            if event["event"] == "first_detection":
                self.note("brake_requested", wheel_velocity_target_rad_s=[0., 0.])
            if event["event"] == "stopped_replan":
                self.note("map_updated", occupied_cells=event["added_cells"])
                self.note("replan_ready", waypoints_xy_m=event["waypoints_xy_m"])
        self.read_sensor_events_n = len(self.monitor.events)
        return update

    async def follow_live(self):
        leg = 0
        while leg < len(self.active_points)-1 and self.terminated is None:
            target = self.active_points[leg+1]
            await self.rotate_live(heading(self.state["pose"][:2], target), leg, "turn")
            while self.terminated is None:
                self.maybe_inject()
                update = self.sensor_update()
                if update and "waypoints_xy_m" in update:
                    self.active_points = np.asarray(update["waypoints_xy_m"], dtype=float)
                    self.evidence.points = self.active_points
                    self.waypoint_target_count = len(self.waypoints)+len(self.active_points)-1
                    leg = 0
                    break
                if self.monitor and self.monitor.phase == "stopped_disconnected":
                    self.terminated = "NO_REPLAN_IN_KNOWN_SPACE"
                    break
                if update and update.get("stop"):
                    await self.advance(phase="sensor_brake", leg=leg, brake=True)
                    continue
                command = self.control.drive(self.state, target)
                if command is None:
                    error = float(np.linalg.norm(self.state["pose"][:2]-target))
                    self.waypoints.append({"xy_m": target.tolist(), "error_m": error, "t_s": self.tick*self.dt})
                    self.note("waypoint_reached", waypoint_xy_m=target.tolist(), error_m=error)
                    leg += 1
                    break
                if self.monitor and self.monitor.phase == "replanned" and not self.resume_recorded:
                    self.note("resumed_forward_drive", target_xy_m=target.tolist())
                    self.resume_recorded = True
                await self.advance(command, "drive", leg)
        if self.case.get("terminal_yaw_rad") is not None:
            await self.rotate_live(self.case["terminal_yaw_rad"], len(self.active_points)-2, "terminal_turn")

    async def run_live(self):
        try:
            self.install()
            if self.case.get("live_sensor"):
                self.monitor = PatrolSensor(self.case, self.guard, self.query, self.output, self.on_frame is not None)
                self.monitor.sample(self.state, self.tick, self.dt)
            await self.frame("settle", force=True)
            await self.hold_live(.65, "settle")
            self.longest_still_n = 0
            await self.follow_live()
            self.stop_limit += round(1.5/self.dt)
            await self.hold_live(1., "brake", brake=True)
            self.note("final_stop", termination=self.terminated)
            await self.frame("brake", force=True)
        finally:
            self.subscriber = None
            self.base = self.drive = self.sim_view = None
            omni.physx.get_physx_interface().reset_simulation()
            self.sim.detach_stage()
        return self.receipt("route")


def audit_plan(guard, points):
    require(points.ndim == 2 and points.shape[0] > 1 and points.shape[1] == 2 and np.isfinite(points).all(),
            "A route needs at least two finite XY positions in map meters")
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    require(np.all(lengths > 0), "Duplicate consecutive route waypoints")
    bounds = [guard.clearance(a, b) for a, b in zip(points[:-1], points[1:])]
    require(min(bounds) >= guard.margin, f"Route enters blocked envelope: {min(bounds):.6f}m vs {guard.margin:.6f}m")
    return float(lengths.sum()), min(bounds)


def hit_cells(guard, center, size):
    indices = np.indices(guard.state.shape).transpose(1, 2, 0)
    cell_center = guard.origin + (indices+.5)*guard.cell
    overlaps = np.all(abs(cell_center-center) < (size+guard.cell)/2 - 1e-10, axis=2)
    require(np.any(overlaps) and np.all(guard.state[overlaps] == 0), "Obstacle must overlap only initial Free cells")
    return np.argwhere(overlaps)


def evidence_report(run, result, planned_length, planned_clearance, start_map, stage_assets):
    rows = run.evidence.rows
    source_states = start_map
    new_states = run.guard.state
    changed = np.argwhere(source_states != new_states)
    newly_occupied = changed[(source_states[tuple(changed.T)] == 0) & (new_states[tuple(changed.T)] == 1)]
    require(len(newly_occupied) == len(changed), "The runtime map may only mark Free cells Occupied")
    np.savez_compressed(run.output / "costmaps_before_after.npz",
                        state_before=source_states, state_after=new_states, occupancy_delta_ij=changed,
                        grid_origin_xy_m=run.guard.origin, resolution_m=run.guard.cell)
    write_json(run.output / "events.json", {"events": run.events})
    numeric_collision_rows = [r for r in run.contacts.rows if r["kind"] == "collision"]
    positive = [r for r in numeric_collision_rows if r["normal_impulse_N_s"] > 0]
    fixture_event = next((e for e in run.events if e["event"] == "obstacle_activated"), None)
    detection = next((e for e in run.events if e["event"] == "first_detection"), None)
    replan = next((e for e in run.events if e["event"] == "stopped_replan"), None)
    resumed = next((e for e in run.events if e["event"] == "resumed_forward_drive"), None)
    brake = [r for r in rows if r["phase"] == "sensor_brake"]
    final_window = rows[-round(.5/run.dt):]
    extra_criteria = {
        "phase6_native_route_pass": result["status"] == "PASS",
        "no_positive_nonsupport_normal_impulses": not positive,
        "rest_at_goal": all(r["speed_m_s"] < run.control.cfg["stopped_speed_m_s"] for r in final_window),
    }
    event_summary = None
    if run.fixture:
        ordered = (fixture_event and detection and replan and resumed and
                   fixture_event["tick"] < detection["tick"] < replan["tick"] <= resumed["tick"])
        extra_criteria["online_injection_detection_stop_replan_resumption"] = bool(ordered)
        extra_criteria["planner_added_occupied_cells"] = len(changed) > 0
        if ordered and brake:
            requested = detection["tick"]
            first_still = next((r for r in brake if r["speed_m_s"] < run.control.cfg["stopped_speed_m_s"]), None)
            extra_criteria["physx_observed_braking_with_zero_wheel_targets"] = (
                first_still is not None and detection["speed_m_s"] > run.control.cfg["stopped_speed_m_s"] and
                all(r["left_target_rad_s"] == r["right_target_rad_s"] == 0. for r in brake))
            event_summary = {
                "detected_tick": requested, "detection_speed_m_s": detection["speed_m_s"],
                "first_below_stopped_speed_tick": first_still["tick"] if first_still else None,
                "actual_first_below_stopped_speed_latency_s": (first_still["tick"]-requested)*run.dt if first_still else None,
                "first_below_stopped_speed_distance_m": float(np.linalg.norm(
                    np.array([first_still["x_m"], first_still["y_m"]])-detection["xy_m"])) if first_still else None,
                "confirmed_stop_tick": replan["tick"], "confirmed_stop_distance_m": replan["stop_distance_m"],
                "initial_direct_plan": run.points.tolist(), "updated_plan": replan["waypoints_xy_m"],
                "map_added_occupied_cells_n": len(changed),
            }
        else:
            extra_criteria["physx_observed_braking_with_zero_wheel_targets"] = False
    elif run.case.get("live_sensor"):
        extra_criteria["negative_control_no_detection_or_map_change"] = detection is None and len(changed) == 0
    return {
        "case": run.name, "status": "PASS" if all(extra_criteria.values()) else "FAIL", "criteria": extra_criteria,
        "engine": "Isaac Sim 5.0.0 CPU PhysX", "stage_assets_sha256": stage_assets,
        "motion_source": "Phase VI force drives and measured rigid-body state; authored pose only during setup",
        "guard_margin_m": run.guard.margin, "full_robot_circle_radius_m": run.guard.radius,
        "planned_xy_length_m": planned_length, "planned_envelope_clearance_lower_m": planned_clearance,
        "planned_waypoints_xy_m": run.points.tolist(), "effective_controller": run.control.cfg,
        "native_metrics": result, "positive_nonsupport_contact_rows_n": len(positive),
        "all_nonsupport_contact_rows_n": len(numeric_collision_rows),
        "peak_nonsupport_normal_impulse_Ns": max((r["normal_impulse_N_s"] for r in positive), default=0.),
        "final_half_second_peak_speed_m_s": max(r["speed_m_s"] for r in final_window),
        "events_file": "events.json", "sensor_file": "scan_rays.csv" if run.monitor else None,
        "online_events": event_summary, "simulation_tick_frames": run.last_frame >= 0,
    }


async def execute(package: Path, experiment: Path, case_id: str, output: Path, on_frame=None, frame_stride=4) -> dict:
    """Reopen P0, execute one authorized route, and write raw telemetry to output."""
    package, experiment, output = Path(package), Path(experiment), Path(output)
    require(re.fullmatch(r"[A-Za-z0-9_-]+", case_id) and frame_stride > 0, "Invalid case or frame stride")
    plan = read_json(experiment)
    matches = [case for case in plan["cases"] if case["id"] == case_id]
    require(len(matches) == 1, f"Expected one case {case_id}")
    case = matches[0]
    require(not case.get("fixture_boxes"), "No pre-installed test fixtures are permitted in Phase VII cases")
    model = read_json(package / "model.json")
    if "max_speed_m_s" in case:
        override = float(case["max_speed_m_s"])
        require(0 < override <= model["controller"]["max_speed_m_s"], "Speed override must be positive and at most the Phase VI cap")
        model = deepcopy(model)
        model["controller"]["max_speed_m_s"] = override
    sources = {name: sha(package / name) for name in
               ("s20_patrol_scene.usdc", "phase6_measured_scene.usdc", "burger_dynamics.usda", "model.json", "costmap.npz")}
    require(sources == plan["p0_assets_sha256"], "The package differs from the one frozen by the experiment")
    stage_file = package / "s20_patrol_scene.usdc"
    geometry = read_json(package / "scene_validation.json")
    require(geometry["scene_sha256"] == sources[stage_file.name] and geometry["contact_gate"]["pass"],
            "Stage lacks matching P0 acceptance")
    guard = MapGuard(package / "costmap.npz", model)
    planned_length, planned_clearance = audit_plan(guard, np.asarray(case["waypoints_xy_m"], dtype=float))
    base_map = guard.state.copy()
    if fixture := case.get("during_motion_obstacle"):
        require(case.get("live_sensor"), "Live ray sensing required for unmapped test obstacles")
        hit_cells(guard, np.asarray(fixture["center_xyz_m"][:2]), np.asarray(fixture["size_xyz_m"][:2]))
    output.mkdir(parents=True, exist_ok=True)
    require(not (output / "metrics.json").exists(), f"Existing result in {output}")
    write_json(output / "case_spec.json", {"p0_assets_sha256": sources, "experiment_sha256": sha(experiment), "case": case})
    context = omni.usd.get_context()
    opened, error = await context.open_stage_async(str(stage_file))
    require(opened, error)
    try:
        stage = context.get_stage()
        require(UsdGeom.GetStageMetersPerUnit(stage) == 1 and UsdGeom.GetStageUpAxis(stage) == "Z", "Invalid S20 stage frame")
        require(stage.GetPrimAtPath(ROBOT).HasAPI(UsdPhysics.ArticulationRootAPI), "Missing Phase VI Burger")
        require(stage.GetPrimAtPath(SCENE).GetAttribute("physxScene:enableGPUDynamics").Get() is False,
                "Patrol requires CPU PhysX even when RTX records frames")
        require(not stage.GetPrimAtPath(OBSTACLE), "Obstacle accidentally included in the initial stage")
        run = PatrolRun(stage, plan, case, model, guard, output, on_frame, frame_stride)
        result = await run.run_live()
        receipt = evidence_report(run, result, planned_length, planned_clearance, base_map, sources)
        write_json(output / "metrics.json", receipt)
        return receipt
    finally:
        await context.close_stage_async()
