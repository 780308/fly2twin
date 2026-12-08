"""Run one articulated robot on an exported USD with closed-loop wheel drive."""
import math

import numpy as np
import omni.physics.tensors as tensors
import omni.physx
from pxr import Usd, UsdUtils

from controller import Controller, heading, wrap
from robot import BASE, ROBOT, WHEELS
from scene import FLOOR, install_fixtures, spawn
from telemetry import Contacts, Evidence, attitude, sha, write_csv


class CaseRun:
    def __init__(self, stage, experiment, case, name, cfg, guard, output):
        self.stage, self.experiment, self.case = stage, experiment, case
        self.name, self.cfg, self.guard, self.output = name, cfg, guard, output
        self.dt = cfg["physics"]["dt_s"]
        self.points = np.asarray(case["waypoints_xy_m"], dtype=float)
        self.evidence = Evidence(cfg, self.points)
        self.control = Controller(cfg["controller"], cfg["wheel"]["radius_m"], cfg["wheel"]["track_m"], self.dt)
        self.contacts = Contacts(experiment.get("floor_prim", FLOOR), self.dt)
        self.sim = omni.physx.get_physx_simulation_interface()
        self.query = omni.physx.get_physx_scene_query_interface()
        self.stage_cache = UsdUtils.StageCache.Get()
        self.stage_id = self.stage_cache.Insert(stage).ToLongInt()
        self.subscriber = None
        self.tick = 0
        self.index = np.zeros(1, dtype=np.uint32)
        self.state = None
        self.hit_paths = []
        self.waypoints = []
        self.waypoint_target_count = len(self.points) - 1
        self.terminated = None
        self.contact_tick = None
        self.brake_tick = None
        self.brake_origin = None
        self.brake_speed = None
        self.longest_still_n = 0
        self.monitor = None
        self.stop_limit = round(case.get("max_time_s", 120) / self.dt)
        self.guard_stops = 0
        self.prev_xy = None

    def install(self):
        session = self.stage.GetSessionLayer()
        session.Clear()
        with Usd.EditContext(self.stage, session):
            spawn(self.stage, self.case, self.experiment, self.cfg)
            install_fixtures(self.stage, self.case, self.cfg)
        self.stage.SetEditTarget(session)
        self.subscriber = self.sim.subscribe_contact_report_events(self.contacts.receive)
        self.sim.attach_stage(self.stage_id)
        self.sim.simulate(self.dt, 0.)
        self.sim.fetch_results()
        self.sim_view = tensors.create_simulation_view("numpy")
        self.sim_view.set_subspace_roots("/")
        self.base = self.sim_view.create_rigid_body_view(BASE)
        self.drive = self.sim_view.create_articulation_view(ROBOT)
        if self.base.count != 1 or self.drive.count != 1 or str(self.sim_view.device) != "cpu":
            raise RuntimeError("Expected one CPU differential drive articulation and one chassis")
        self.dofs = list(self.drive.shared_metatype.dof_names)
        self.wheel_indices = [self.dofs.index(name) for name in WHEELS]
        self.targets = np.zeros((1, len(self.dofs)), dtype=np.float32)
        self.observe("settle", -1, np.zeros(2), (0., [], 0., 0))

    def observe(self, phase, leg, wheels, contact):
        pose = self.base.get_transforms()[0].astype(float).copy()
        velocity = self.base.get_velocities()[0].astype(float).copy()
        rate = self.drive.get_dof_velocities()[0, self.wheel_indices].astype(float).copy()
        angle = self.drive.get_dof_positions()[0, self.wheel_indices].astype(float).copy()
        torque = self.drive.get_dof_projected_joint_forces()[0, self.wheel_indices].astype(float).copy()
        roll, pitch, yaw = attitude(pose)
        self.state = {"pose": pose, "velocity": velocity, "wheel_rate": rate, "wheel_angle": angle,
                      "joint_torque": torque, "yaw": yaw, "pitch": pitch, "roll": roll}
        xy = pose[:2]
        last = xy if self.prev_xy is None else self.prev_xy
        self.prev_xy = xy.copy()
        clearance = self.guard.clearance(last, xy) if self.guard else None
        self.evidence.record(self.tick, self.state, wheels, self.control.v, self.control.w, phase, leg, contact, clearance)

    def step(self, command=(0., 0.), phase="hold", leg=-1, brake=False):
        if self.tick >= self.stop_limit:
            self.terminated = "TIMEOUT"
            return False
        if self.guard and self.guard.predict(self.state, command[0]) < self.guard.margin:
            self.guard_stops += 1
            command, brake = (0., 0.), True
            self.terminated = "virtual_unknown_guard"
        wheels = self.control.issue(*command, immediate_brake=brake)
        self.targets[0, self.wheel_indices] = wheels
        self.drive.set_dof_velocity_targets(self.targets, self.index)
        self.tick += 1
        self.sim.simulate(self.dt, self.tick*self.dt)
        self.sim.fetch_results()
        contact = self.contacts.at_tick(self.tick)
        self.observe(phase, leg, wheels, contact)
        if self.monitor is not None:
            self.monitor.sample(self.state, self.tick, self.dt)
        self.hit_paths = contact[1]
        if self.hit_paths:
            if self.contact_tick is None:
                self.contact_tick = self.tick
            if self.case.get("kind") != "contact":
                self.terminated = "UNEXPECTED_CONTACT"
        return self.terminated is None

    def hold(self, seconds, phase, brake=False):
        n = round(seconds / self.dt)
        current_still = 0
        for _ in range(n):
            alive = self.step(phase=phase, brake=brake)
            speed = np.linalg.norm(self.state["velocity"][:2])
            current_still = current_still+1 if speed < .02 else 0
            self.longest_still_n = max(current_still, self.longest_still_n)
            if not alive and not brake:
                break
        return current_still

    def follow(self):
        points = self.points
        leg = 0
        while leg < len(points)-1 and self.terminated is None:
            start, target = points[leg:leg+2]
            if np.array_equal(start, target):
                raise ValueError(f"{self.name} contains duplicate adjacent route points")
            desired_heading = heading(self.state["pose"][:2], target)
            self.rotate(desired_heading, leg, "turn")
            while self.terminated is None:
                if self.monitor is not None:
                    update = self.monitor.observe(self.state, self.tick, self.dt, points[-1])
                    if update and update.get("waypoints_xy_m") is not None:
                        points = np.asarray(update["waypoints_xy_m"], dtype=float)
                        self.evidence.points = points
                        self.waypoint_target_count = len(self.waypoints) + len(points) - 1
                        leg = 0
                        break
                    if update and update.get("stop"):
                        self.step(phase="sensor_brake", leg=leg, brake=True)
                        continue
                command = self.control.drive(self.state, target)
                if command is None:
                    error = float(np.linalg.norm(self.state["pose"][:2] - target))
                    self.waypoints.append({"xy_m": target.tolist(), "error_m": error, "t_s": self.tick*self.dt})
                    leg += 1
                    break
                self.step(command, "drive", leg)
        final = self.case.get("terminal_yaw_rad")
        if final is not None:
            self.rotate(final, len(points)-2, "terminal_turn")

    def rotate(self, yaw, leg, phase):
        while self.terminated is None:
            command = self.control.turn(self.state, yaw)
            if command is None:
                break
            self.step(command, phase, leg)

    def contact_or_brake(self):
        n = round(self.case["drive_duration_s"] / self.dt)
        speed = self.case["command_speed_m_s"]
        yaw = self.state["yaw"]
        for _ in range(n):
            w = self.control.cfg["heading_gain_s_1"] * wrap(yaw - self.state["yaw"])
            if not self.step((speed, w), "control_drive") or self.contact_tick is not None:
                break
        self.brake_tick = self.tick + 1
        self.brake_origin = self.state["pose"][:2].copy()
        self.brake_speed = float(np.linalg.norm(self.state["velocity"][:2]))

    def run(self):
        kind = self.case.get("kind", "route")
        try:
            self.install()
            if self.case.get("live_sensor"):
                from live_sensor import make_sensor
                self.monitor = make_sensor(self.case, self.guard, self.query, self.output)
                self.monitor.sample(self.state, self.tick, self.dt)
            self.hold(self.case.get("duration_s", .65) if kind == "settle" else .65, "settle")
            self.longest_still_n = 0
            if kind == "route":
                self.follow()
            if kind in {"contact", "brake"}:
                self.contact_or_brake()
            self.stop_limit += round(1.5 / self.dt)
            if kind != "settle":
                self.hold(1., "brake", brake=True)
        finally:
            self.subscriber = None
            self.base = self.drive = self.sim_view = None
            omni.physx.get_physx_interface().reset_simulation()
            self.sim.detach_stage()
        return self.receipt(kind)

    def receipt(self, kind):
        trajectory = self.output / f"trajectory_{self.name}.csv"
        contact_log = self.output / f"contacts_{self.name}.csv"
        write_csv(trajectory, self.evidence.rows)
        write_csv(contact_log, self.contacts.rows, Contacts.COLUMNS)
        r = self.evidence.summarize()
        expected = self.case.get("expected_collider")
        colliders = sorted({p for row in self.evidence.rows for p in row["collision_paths"].split("|") if p})
        ends = self.state["pose"][:2]
        final = self.case.get("terminal_yaw_rad")
        end_error = float(np.linalg.norm(ends - self.points[-1])) if kind == "route" else None
        end_heading = abs(wrap(self.state["yaw"]-final)) if final is not None else None
        r.update({
            "id": self.name, "kind": kind, "waypoints": self.waypoints, "planned_waypoints_n": self.waypoint_target_count,
            "end_error_m": end_error, "end_heading_error_rad": end_heading,
            "start_xyz_m": [self.evidence.rows[0][cl] for cl in ("x_m", "y_m", "z_m")],
            "end_xyz_m": self.state["pose"][:3].tolist(), "end_yaw_rad": self.state["yaw"],
            "first_contact_tick": self.contact_tick, "contact_pairs": colliders,
            "guard_stops_n": self.guard_stops, "guard_label": "virtual_unknown_guard" if self.guard else None,
            "termination": self.terminated, "after_brake_max_consecutive_still_s": self.longest_still_n*self.dt,
            "trajectory_file": trajectory.name, "trajectory_sha256": sha(trajectory),
            "contact_file": contact_log.name, "contact_sha256": sha(contact_log),
        })
        if self.brake_origin is not None:
            brake = self.evidence.rows[self.brake_tick:]
            brake_xy = np.asarray([self.brake_origin, *[[row["x_m"], row["y_m"]] for row in brake]])
            r.update({"command_speed_m_s": self.case["command_speed_m_s"], "brake_tick": self.brake_tick,
                      "speed_before_brake_m_s": self.brake_speed,
                      "braking_net_distance_m": float(np.linalg.norm(ends-self.brake_origin)),
                      "braking_path_length_m": float(np.linalg.norm(np.diff(brake_xy, axis=0), axis=1).sum()),
                      "brake_target_mode": "zero wheel velocity demand"})
        unsupported = r["after_settling_samples_n"] - r["supported_after_settling_samples_n"]
        if kind == "settle":
            tail = self.evidence.rows[-60:]
            drift = float(np.linalg.norm(np.ptp(np.asarray([[row["x_m"], row["y_m"], row["z_m"]] for row in tail]), axis=0)))
            r.update({"last_half_second_translation_range_m": drift, "drop_height_observed_m": r["start_xyz_m"][2]-r["end_xyz_m"][2]})
            passed = r["drop_height_observed_m"] > .08 and drift < .003 and r["ground_force_mean_after_settle_N"] > 2
        elif kind == "route":
            passed = (len(self.waypoints) == self.waypoint_target_count and all(w["error_m"] <= .10 for w in self.waypoints)
                      and end_error <= .10 and (end_heading is None or end_heading <= .15)
                      and (kind != "route" or len(self.points) == 1 or r["peak_abs_drive_law_Nm"] > 0)
                      and unsupported <= .025 * r["after_settling_samples_n"])
        else:
            passed = r["after_brake_max_consecutive_still_s"] >= .5
            if kind == "contact":
                passed &= bool(colliders) and all(p.endswith("/" + expected) for p in colliders)
            else:
                passed &= self.brake_speed >= .8 * self.case["command_speed_m_s"]
        if kind != "contact":
            passed &= not colliders
        if self.guard:
            passed &= r["min_map_swept_clearance_m"] >= self.guard.margin
        r["status"] = "PASS" if passed and not self.terminated else "FAIL"
        return r
