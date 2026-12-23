"""Sweep closed observation cells and search the confirmed-free component."""

from itertools import pairwise

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
import shapely as shp

from .freeze import MAX_SLOPE, MAX_STEP, MARGIN, RADIUS


EPS = 1e-8


def line_xy(points):
    xy = np.asarray(points, dtype=float)[:, :2]
    if len(xy) < 2 or (xy == xy[0]).all():
        return shp.Point(xy[0])
    return shp.LineString(xy)


def shortest_known_path(graph, start, goal):
    distances, preceding = shortest_path(graph, directed=False, indices=start, return_predecessors=True,
                                         unweighted=True)
    if not np.isfinite(distances[goal]):
        return []
    path = [goal]
    while path[-1] != start:
        path.append(int(preceding[path[-1]]))
    return path[::-1]


class GridChecker:
    def __init__(self, grid):
        self.grid = grid
        self.supported = grid.supported
        self.bounds = grid.origin + np.array(grid.state.shape) * grid.cell
        self.slope = grid.floor_slope if grid.floor_slope is not None else np.full(grid.state.shape, np.nan)
        self.height = grid.floor_z if grid.floor_z is not None else np.full(grid.state.shape, np.nan)
        self.steep = self.supported & (self.slope > MAX_SLOPE + EPS)
        self.unknown_ground = ~self.supported | ~np.isfinite(self.slope) | ~np.isfinite(self.height)
        bad_step_cells = np.zeros_like(self.supported)
        jump_lines = []
        jump_heights = []
        for axis in range(2):
            other = 1 - axis
            leading = [slice(None)] * 2
            trailing = leading.copy()
            leading[axis], trailing[axis] = slice(1, None), slice(None, -1)
            leading, trailing = tuple(leading), tuple(trailing)
            step = np.abs(self.height[leading] - self.height[trailing])
            active = (self.supported[leading] & self.supported[trailing]) & (step > MAX_STEP + EPS)
            bad_step_cells[leading] |= active
            bad_step_cells[trailing] |= active
            base = grid.origin + np.argwhere(active) * grid.cell
            base[:, axis] += grid.cell
            tip = base.copy()
            tip[:, other] += grid.cell
            if len(base):
                jump_lines.extend(shp.linestrings(np.stack((base, tip), axis=1)))
                jump_heights.extend(step[active])
        self.jump_lines = shp.STRtree(jump_lines)
        self.jump_heights = np.array(jump_heights)

        occupied = grid.origin + np.argwhere(grid.state == 1) * grid.cell
        self.occupied = shp.STRtree(shp.box(occupied[:, 0], occupied[:, 1], *(occupied + grid.cell).T))
        self.routing = {}
        for radius in (RADIUS, RADIUS + MARGIN):
            unknown_or_occupied = grid.state != 0
            obstructed = ndimage.binary_dilation(unknown_or_occupied, self.stencil(radius), border_value=1)
            unsafe_ground = ndimage.binary_dilation(self.unknown_ground | self.steep | bad_step_cells,
                                                    self.stencil(RADIUS), border_value=1)
            cells = np.argwhere(~(obstructed | unsafe_ground))
            index = np.full(grid.state.shape, -1, dtype=int)
            index[tuple(cells.T)] = np.arange(len(cells))
            rows = []
            columns = []
            for shift in ([1, 0], [0, 1]):
                neighbors = cells + shift
                within = (neighbors < index.shape).all(axis=1)
                rows.extend(index[tuple(cells[within].T)])
                columns.extend(index[tuple(neighbors[within].T)])
            valid = np.array(columns, dtype=int) >= 0
            graph = csr_matrix((np.ones(int(valid.sum())), (np.array(rows, dtype=int)[valid],
                                                           np.array(columns, dtype=int)[valid])),
                               shape=(len(cells), len(cells)))
            self.routing[radius] = (cells, index, graph)

    def stencil(self, radius):
        offsets = np.arange(-int(np.ceil(radius / self.grid.cell)), int(np.ceil(radius / self.grid.cell)) + 1)
        distances = np.maximum(np.abs(offsets) - .5, 0.) * self.grid.cell
        return distances[:, None] ** 2 + distances[None, :] ** 2 <= radius ** 2 + EPS

    def sweep(self, points, radius):
        line = line_xy(points)
        grid = self.grid
        low, high = np.asarray(line.bounds).reshape(2, 2)
        first = np.floor((low - radius - EPS - grid.origin) / grid.cell).astype(int).clip(0, grid.state.shape)
        last = (np.floor((high + radius + EPS - grid.origin) / grid.cell).astype(int) + 1).clip(0, grid.state.shape)
        bounds = grid.origin + np.moveaxis(np.indices(tuple(last - first)), 0, -1).reshape(-1, 2) * grid.cell
        bounds += first * grid.cell
        tiles = shp.box(bounds[:, 0], bounds[:, 1], *(bounds + grid.cell).T)
        distance = shp.distance(line, tiles)
        in_body = distance <= RADIUS + EPS
        in_clearance = distance <= radius + EPS
        window = tuple(slice(lo, hi) for lo, hi in zip(first, last))
        occupied = grid.state[window].ravel() == 1
        unknown = grid.state[window].ravel() == -1
        unknown_ground = int((in_body & self.unknown_ground[window].ravel()).sum())
        steep = int((in_body & self.steep[window].ravel()).sum())
        jumps = self.jump_lines.query(line, predicate="dwithin", distance=RADIUS + EPS)
        outside = bool(((low - radius) < grid.origin - EPS).any() or ((high + radius) > self.bounds + EPS).any())

        blocked = int((in_clearance & occupied).sum())
        unknown_count = int((in_clearance & unknown).sum())
        blocked_reason = [reason for condition, reason in ((blocked, "occupied_cell"), (steep, "slope"),
                                                          (len(jumps), "step")) if condition]
        unknown_reason = [reason for condition, reason in ((unknown_count, "unobserved_cell"),
                                                          (unknown_ground, "unobserved_ground"),
                                                          (outside, "outside_map")) if condition]
        nearest = self.occupied.nearest(line)
        observed_clearance = float(shp.distance(line, self.occupied.geometries[nearest])) if nearest is not None else None
        return {"status": "BLOCKED" if blocked_reason else "UNKNOWN" if unknown_reason else "PASS",
                "blocked_reason": blocked_reason, "unknown_reason": unknown_reason,
                "occupied_cells": blocked, "unknown_cells": unknown_count, "unknown_ground_cells": unknown_ground,
                "steep_ground_cells": steep, "step_edges_over_limit": len(jumps), "outside_map": outside,
                "minimum_floor_frames": int(grid.floor_frames[window].ravel()[in_body].min()) if in_body.any() else None,
                "maximum_ground_slope_deg": self.maximum(self.slope[window].ravel()[in_body]),
                "maximum_step_over_limit_m": self.maximum(self.jump_heights[jumps]),
                "nearest_occupied_centerline_m": observed_clearance,
                "clearance_after_effective_radius_m": None if observed_clearance is None else observed_clearance - radius}

    @staticmethod
    def maximum(values):
        finite = values[np.isfinite(values)]
        return float(finite.max()) if len(finite) else None

    def route(self, start, goal, radius):
        cells, index, graph = self.routing[radius]
        ij = np.floor((np.array([start[:2], goal[:2]]) - self.grid.origin) / self.grid.cell).astype(int)
        starts_inside = ((0 <= ij) & (ij < index.shape)).all()
        node = index[tuple(ij.T)] if starts_inside else np.array([-1, -1])
        statuses = [self.sweep([point], radius)["status"] for point in (start, goal)]
        answer = {"endpoints": statuses, "waypoints": [], "length_m": None}
        if "BLOCKED" in statuses:
            return answer | {"status": "ENDPOINT_BLOCKED"}
        if "UNKNOWN" in statuses:
            return answer | {"status": "ENDPOINT_UNKNOWN"}
        positions = shortest_known_path(graph, *node) if (node >= 0).all() else []
        if not positions:
            return answer | {"status": "NO_KNOWN_PATH"}
        xy = self.grid.origin + (cells[positions] + .5) * self.grid.cell
        generated = np.c_[xy, np.zeros(len(xy))]
        proposal = np.vstack((start, generated, goal))
        keep = np.r_[True, (np.abs(np.diff(proposal, axis=0)) > EPS).any(axis=1)]
        proposal = proposal[keep]
        checked = self.sweep(proposal, radius)
        if checked["status"] != "PASS":
            return answer | {"status": "NO_KNOWN_PATH", "graph_proposal_grid_check": checked}
        length = sum(float(np.linalg.norm(b - a)) for a, b in pairwise(proposal))
        return answer | {"status": "PATH_FOUND", "waypoints": proposal.tolist(),
                         "length_m": length, "graph_proposal_grid_check": checked}
