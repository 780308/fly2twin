"""Stop-and-turn differential drive using measured pose and velocity."""
import math

import numpy as np


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def heading(start, end):
    return math.atan2(end[1] - start[1], end[0] - start[0])


def move_towards(current, target, limit):
    return current + max(-limit, min(limit, target - current))


class Controller:
    def __init__(self, config, radius, track, dt):
        self.cfg = config
        self.radius = radius
        self.track = track
        self.dt = dt
        self.v = 0.
        self.w = 0.

    def issue(self, v, w, immediate_brake=False):
        c = self.cfg
        self.v = move_towards(self.v, v, c["acceleration_m_s2"] * self.dt)
        self.w = move_towards(self.w, w, c["angular_acceleration_rad_s2"] * self.dt)
        if immediate_brake:
            self.v, self.w = 0., 0.
        return np.array([(self.v - self.w * self.track / 2) / self.radius,
                         (self.v + self.w * self.track / 2) / self.radius])

    def reached(self, distance, state):
        return (distance <= self.cfg["position_tolerance_m"]
                and np.linalg.norm(state["velocity"][:2]) <= self.cfg["stopped_speed_m_s"])

    def drive(self, state, target):
        c = self.cfg
        xy, yaw = state["pose"][:2], state["yaw"]
        residual = float(np.linalg.norm(target - xy))
        if self.reached(residual, state):
            return None
        error = wrap(heading(xy, target) - yaw)
        v = min(c["max_speed_m_s"], c["distance_gain_s_1"] * residual) * max(0., math.cos(error))**4
        if residual <= c["position_tolerance_m"] * .65:
            v = 0.
        w = max(-c["max_yaw_rate_rad_s"], min(c["max_yaw_rate_rad_s"], c["heading_gain_s_1"] * error))
        return v, w

    def turn(self, state, target):
        c = self.cfg
        error = wrap(target - state["yaw"])
        if abs(error) <= c["heading_tolerance_rad"] and abs(state["velocity"][5]) <= c["stopped_yaw_rate_rad_s"]:
            return None
        speed = min(c["max_yaw_rate_rad_s"], c["heading_gain_s_1"] * abs(error))
        return 0., math.copysign(speed, error)


def segment_distance(point, start, end):
    delta = end - start
    norm_sq = delta @ delta
    if norm_sq == 0:
        return float(np.linalg.norm(point - start))
    fraction = float(np.clip((point - start) @ delta / norm_sq, 0., 1.))
    return float(np.linalg.norm(point - (start + fraction * delta)))
