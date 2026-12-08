"""Pose-feedback turn-and-go control, for the explicitly kinematic proxy."""
import math


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def heading(a, b):
    return math.atan2(b[1]-a[1], b[0]-a[0])


class Command:
    def __init__(self, settings):
        self.settings = settings

    def compute(self, mode, current, heading_now, target, heading_target):
        cfg = self.settings
        if mode == "turn":
            error = wrap(heading_target - heading_now)
            if abs(error) <= cfg["yaw_epsilon_rad"]:
                return None
            w = min(cfg["max_yaw_rate_rad_s"], cfg["yaw_gain_per_s"]*abs(error))
            return 0.0, math.copysign(w, error), (0.0, 0.0)
        dx,dy = target[0]-current[0],target[1]-current[1]
        error = math.hypot(dx,dy)
        if error <= cfg["position_epsilon_m"]:
            return None
        v = min(cfg["max_speed_m_s"], cfg["position_gain_per_s"]*error)
        return v, 0.0, (dx/error, dy/error)
