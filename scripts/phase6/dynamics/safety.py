"""Conservative known-space guard at the measured pose and along its stop horizon."""
from pathlib import Path
import math

import numpy as np


class MapGuard:
    def __init__(self, path: Path, config):
        with np.load(path) as grid:
            self.state = grid["state_2d"]
            self.origin = grid["grid_origin_m"][:2]
            self.cell = float(grid["resolution_m"])
            self.radius = float(grid["envelope_radius_m"])
            self.margin = float(grid["min_margin_m"])
        if self.radius < config["envelope_radius_m"]:
            raise ValueError("Costmap radius does not enclose the robot's collision geometry")
        self.c = config["controller"]
        self.shape = np.asarray(self.state.shape)
        self.bound = self.origin + self.cell * self.shape

    def candidate_cells(self, xy, search):
        base = np.floor((xy - self.origin) / self.cell).astype(int)
        padding = int(math.ceil(search / self.cell)) + 1
        lo = np.minimum(self.shape, np.maximum(0, base - padding))
        hi = np.minimum(self.shape, np.maximum(0, base + padding + 1))
        neighbor = self.state[lo[0]:hi[0], lo[1]:hi[1]]
        cells = np.argwhere(neighbor != 0) + lo
        return self.origin + (cells + .5)*self.cell

    def clearance(self, xy, endpoint, search=.75):
        """Subtract the robot radius from exact point-to-box distances, with a segment sampling bound."""
        c = self.cell
        move = float(np.linalg.norm(endpoint - xy))
        points = xy[None, :]
        correction = 0.
        if move > 0:
            intervals = max(1, math.ceil(move / min(.01, c/8)))
            points = xy + np.linspace(0., 1., intervals+1)[:, None] * (endpoint - xy)
            correction = move / (2 * intervals)
        centers = self.candidate_cells(xy, search + move)
        border = min(float(np.min(points - self.origin)), float(np.min(self.bound - points)))
        if len(centers):
            delta = abs(centers[None, :, :] - points[:, None, :]) - c/2
            distance = np.sqrt(np.square(np.maximum(delta, 0)).sum(axis=2)).min()
            return min(search, border, float(distance) - correction) - self.radius
        return min(search, border) - self.radius

    def predict(self, state, wanted_v):
        xy = state["pose"][:2]
        linear = state["velocity"][:2]
        actual_speed = float(np.linalg.norm(linear))
        expected = np.array([math.cos(state["yaw"]), math.sin(state["yaw"])])
        latency = self.c["guard_latency_s"]
        decel = self.c["guard_minimum_braking_m_s2"]
        limit = self.c["acceleration_m_s2"]
        speed_next = max(0., min(float(wanted_v), actual_speed + limit * latency))
        future = speed_next * latency + speed_next**2 / (2 * decel)
        margin = self.clearance(xy, xy + expected * future)
        if actual_speed > .001:
            actual_stop = latency + actual_speed / (2 * decel)
            margin = min(margin, self.clearance(xy, xy + linear * actual_stop))
        return margin
