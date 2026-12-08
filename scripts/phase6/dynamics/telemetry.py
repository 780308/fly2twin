"""Read actual rigid body and articulation state plus raw PhysX contact impulses."""
from collections import defaultdict
import csv
import hashlib
import math

import numpy as np
from pxr import PhysicsSchemaTools

from controller import segment_distance, wrap
from robot import BASE, ROBOT


def sha(path):
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def write_csv(path, rows, columns=None):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def attitude(pose):
    x, y, z, w = pose[3:]
    roll = math.atan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = math.asin(np.clip(2*(w*y - z*x), -1., 1.))
    yaw = math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return roll, pitch, yaw


class Contacts:
    COLUMNS = (
        "tick", "t_s", "kind", "link", "collider", "point_x_m", "point_y_m", "point_z_m",
        "normal_x", "normal_y", "normal_z", "impulse_N_s", "normal_impulse_N_s", "separation_m",
    )

    def __init__(self, floor, dt):
        self.floor = floor
        self.dt = dt
        self.raw = []
        self.rows = []
        self.contacts = defaultdict(float)

    def receive(self, headers, data):
        for item in headers:
            path_a = str(PhysicsSchemaTools.intToSdfPath(item.actor0))
            path_b = str(PhysicsSchemaTools.intToSdfPath(item.actor1))
            if path_a.startswith(ROBOT + "/") and not path_b.startswith(ROBOT + "/"):
                link = path_a
                collider = str(PhysicsSchemaTools.intToSdfPath(item.collider1))
            elif path_b.startswith(ROBOT + "/") and not path_a.startswith(ROBOT + "/"):
                link = path_b
                collider = str(PhysicsSchemaTools.intToSdfPath(item.collider0))
            else:
                continue
            category = "ground" if collider == self.floor and link != BASE else "collision"
            for block in data[item.contact_data_offset:item.contact_data_offset+item.num_contact_data]:
                impulse = np.asarray(tuple(block.impulse), dtype=float)
                normal = np.asarray(tuple(block.normal), dtype=float)
                normal_impulse = abs(float(impulse @ normal))
                self.raw.append((category, link, collider, *block.position, *normal, float(np.linalg.norm(impulse)),
                                 normal_impulse, block.separation))

    def at_tick(self, tick):
        self.contacts.clear()
        for row in self.raw:
            self.rows.append(dict(zip(self.COLUMNS, [tick, tick*self.dt, *row])))
            kind, link, collider = row[:3]
            self.contacts[kind, link, collider] += row[-2]/self.dt
        self.raw.clear()
        ground = sum(val for (category, _, _), val in self.contacts.items() if category == "ground")
        blocked = sorted({collider for (category, _, collider), force in self.contacts.items()
                          if category == "collision" and force > .01})
        collision = sum(val for (category, _, _), val in self.contacts.items() if category == "collision")
        support_links = {link for (category, link, _), force in self.contacts.items() if category == "ground" and force > .01}
        return ground, blocked, collision, len(support_links)


class Odometry:
    def __init__(self, radius, track, dt, state):
        self.radius, self.track, self.dt = radius, track, dt
        self.xy = state["pose"][:2].copy()
        self.yaw = state["yaw"]

    def update(self, wheels):
        left, right = self.radius * wheels
        v = .5 * (right + left)
        w = (right - left) / self.track
        heading = self.yaw + .5*w*self.dt
        self.xy += v*self.dt * np.array([math.cos(heading), math.sin(heading)])
        self.yaw = wrap(self.yaw + w*self.dt)
        return v, w


class Evidence:
    def __init__(self, cfg, points):
        self.dt = cfg["physics"]["dt_s"]
        self.wheel = cfg["wheel"]
        self.drive = cfg["drive"]
        self.points = points
        self.rows = []
        self.odom = None

    def record(self, tick, state, target, cmd_v, cmd_w, phase, leg, contact, clearance):
        velocity = state["velocity"]
        pose = state["pose"]
        yaw = state["yaw"]
        wheel = state["wheel_rate"]
        if self.odom is None or phase == "settle":
            self.odom = Odometry(self.wheel["radius_m"], self.wheel["track_m"], self.dt, state)
            odom_v, odom_w = 0., 0.
        else:
            odom_v, odom_w = self.odom.update(wheel)
        odom_error = float(np.linalg.norm(self.odom.xy - pose[:2]))
        ref = self.points[min(leg + 1, len(self.points)-1)]
        track_error = segment_distance(pose[:2], self.points[leg], ref) if leg >= 0 else None
        speed = float(np.linalg.norm(velocity[:2]))
        heading = np.array([math.cos(yaw), math.sin(yaw)])
        forward = float(heading @ velocity[:2])
        # Difference between wheel no-slip twist and live chassis twist at each wheel.
        half_track = self.wheel["track_m"] / 2
        projected = forward + np.array([-half_track, half_track]) * velocity[5]
        wheel_surface = self.wheel["radius_m"] * wheel
        slip = (wheel_surface - projected) / np.maximum(.02, np.maximum(abs(projected), abs(wheel_surface)))
        gain, cap = self.drive["damping_N_m_per_rad_s"], self.drive["force_limit_N_m"]
        estimate = np.clip(gain * (target - wheel), -cap, cap)
        force, hit_paths, impact, support_links = contact
        coords = dict(zip(("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"), pose))
        self.rows.append({
            "tick": tick, "t_s": tick*self.dt, "phase": phase, "segment": leg, **coords,
            "yaw_rad": yaw, "roll_rad": state["roll"], "pitch_rad": state["pitch"],
            "vx_m_s": velocity[0], "vy_m_s": velocity[1], "vz_m_s": velocity[2],
            "wx_rad_s": velocity[3], "wy_rad_s": velocity[4], "wz_rad_s": velocity[5],
            "speed_m_s": speed, "forward_m_s": forward, "cmd_v_m_s": cmd_v, "cmd_w_rad_s": cmd_w,
            "left_target_rad_s": target[0], "right_target_rad_s": target[1],
            "left_wheel_rad_s": wheel[0], "right_wheel_rad_s": wheel[1],
            "left_wheel_position_rad": state["wheel_angle"][0], "right_wheel_position_rad": state["wheel_angle"][1],
            "left_projected_joint_Nm": state["joint_torque"][0], "right_projected_joint_Nm": state["joint_torque"][1],
            "left_drive_law_Nm": estimate[0], "right_drive_law_Nm": estimate[1],
            "absolute_drive_power_proxy_W": float(np.abs(estimate * wheel).sum()),
            "left_slip_ratio": slip[0], "right_slip_ratio": slip[1],
            "odom_x_m": self.odom.xy[0], "odom_y_m": self.odom.xy[1], "odom_yaw_rad": self.odom.yaw,
            "odom_v_m_s": odom_v, "odom_w_rad_s": odom_w, "odom_error_m": odom_error,
            "tracking_error_m": track_error, "floor_force_N": force,
            "floor_support_links_n": support_links, "impact_force_N": impact,
            "collision_paths": "|".join(hit_paths), "map_swept_clearance_m": clearance,
        })

    def summarize(self):
        rows = self.rows
        moving = [r for r in rows if r["phase"] != "settle"]
        position = np.array([[r["x_m"], r["y_m"]] for r in rows])
        errors = [float(r["tracking_error_m"]) for r in rows if r["tracking_error_m"] is not None]
        clearances = [float(r["map_swept_clearance_m"]) for r in rows if r["map_swept_clearance_m"] is not None]
        coll = [bool(r["collision_paths"]) for r in rows]
        samples = [r for r in (moving or rows) if max(abs(r["left_target_rad_s"]), abs(r["right_target_rad_s"])) > 0.5]
        slip = [abs(float(r[field])) for r in samples for field in ("left_slip_ratio", "right_slip_ratio")]
        return {
            "duration_s": rows[-1]["t_s"], "samples_n": len(rows), "physx_steps_n": len(rows)-1,
            "path_length_m": float(np.linalg.norm(np.diff(position, axis=0), axis=1).sum()),
            "tracking_rmse_m": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
            "tracking_samples_n": len(errors),
            "clearance_samples_n": len(clearances),
            "min_map_swept_clearance_m": min(clearances, default=None),
            "max_speed_m_s": max(r["speed_m_s"] for r in rows),
            "max_yaw_rate_rad_s": max(abs(r["wz_rad_s"]) for r in rows),
            "max_abs_roll_rad": max(abs(r["roll_rad"]) for r in rows),
            "max_abs_pitch_rad": max(abs(r["pitch_rad"]) for r in rows),
            "peak_ground_normal_force_N": max(r["floor_force_N"] for r in rows),
            "ground_force_mean_after_settle_N": float(np.mean([r["floor_force_N"] for r in (moving or rows[-60:])])),
            "peak_collision_force_N": max(r["impact_force_N"] for r in rows),
            "collision_samples_n": sum(coll),
            "collision_events_n": sum(val and not previous for previous, val in zip([False, *coll], coll)),
            "ground_contact_samples_n": sum(r["floor_force_N"] > .01 for r in rows),
            "supported_after_settling_samples_n": sum(r["floor_force_N"] > .01 for r in moving),
            "after_settling_samples_n": len(moving),
            "peak_abs_projected_joint_Nm": max(abs(r[key]) for r in rows for key in ("left_projected_joint_Nm", "right_projected_joint_Nm")),
            "peak_abs_drive_law_Nm": max(abs(r[key]) for r in rows for key in ("left_drive_law_Nm", "right_drive_law_Nm")),
            "abs_drive_energy_proxy_J": self.dt * sum(r["absolute_drive_power_proxy_W"] for r in moving),
            "slip_abs_ratio_p95": float(np.percentile(slip, 95)) if slip else None,
            "slip_wheel_samples_n": len(slip),
            "final_odom_error_m": rows[-1]["odom_error_m"],
            "odom_rmse_m": float(np.sqrt(np.mean([r["odom_error_m"]**2 for r in (moving or rows)]))),
            "odom_final_yaw_error_rad": abs(wrap(rows[-1]["odom_yaw_rad"]-rows[-1]["yaw_rad"])),
        }
