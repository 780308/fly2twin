"""Select reproducible short segments using construction observations only."""

from dataclasses import dataclass
from hashlib import file_digest
import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np
from scipy import ndimage


CELL = 0.05
RADIUS = 0.134
HEIGHT = 0.19125
MAX_SLOPE = 15.0
MAX_STEP = 0.02
MARGIN = 0.12071067811865475
FLOOR_FRAMES = 3
LENGTH = 0.4
SEED = 13
QUOTA = 16
GROUPS = ("distance_lt_radius", "distance_lt_radius_plus_margin", "distance_ge_radius_plus_margin",
          "unknown_boundary")
MAP = Path("navigation/map/observed_free_map.npz")
QUERIES = Path("queries/paths.json")


def digest(path):
    with path.open("rb") as data:
        return file_digest(data, "sha256").hexdigest()


def write_frozen(path, record):
    content = (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        tmp = Path(temporary.name)
        temporary.write(content)
    try:
        os.link(tmp, path)
    except FileExistsError:
        if path.read_bytes() != content:
            raise ValueError(f"Existing frozen record differs: {path}") from None
    finally:
        tmp.unlink()


@dataclass(frozen=True)
class ObservationMap:
    state: np.ndarray
    origin: np.ndarray
    cell: float
    floor_frames: np.ndarray
    interpolated: np.ndarray
    floor_z: np.ndarray | None
    floor_slope: np.ndarray | None

    @property
    def supported(self):
        return (self.floor_frames >= FLOOR_FRAMES) & ~self.interpolated

    @classmethod
    def read(cls, path):
        with np.load(path, allow_pickle=False) as data:
            state = data["state_2d"]
            origin = data["grid_origin_m"]
            cell = float(data["resolution_m"])
            floor = data["floor_evidence_frames"]
            interpolated = data.get("interpolated_ground_mask", np.zeros_like(state, dtype=bool))
            floor_z = data.get("floor_z_m")
            slope = data.get("floor_slope_deg")
        if (not np.isclose(cell, CELL, atol=1e-8, rtol=0) or state.ndim != 2 or state.size == 0
                or origin.ndim != 1 or len(origin) < 2 or not np.isfinite(origin).all()
                or not np.isin(state, [-1, 0, 1]).all() or floor.shape != state.shape
                or interpolated.shape != state.shape
                or any(values.shape != state.shape for values in (floor_z, slope) if values is not None)):
            raise ValueError(f"Incompatible observed grid: {path}")
        return cls(state, origin[:2], cell, floor, interpolated.astype(bool), floor_z, slope)


def point_to_occupied_squared(points, occupied):
    """Exact point-to-square distances in grid coordinates, bounded in memory."""
    distance = np.full(len(points), np.inf)
    if len(occupied):
        for offset in range(0, len(points), 128):
            batch = points[offset:offset + 128]
            deltas = np.maximum(np.abs(batch[:, None, :] - occupied[None, :, :]) - .5, 0.)
            distance[offset:offset + len(batch)] = np.min(np.sum(deltas ** 2, axis=2), axis=1)
    return distance


def collect_candidates(grid):
    supported = grid.supported
    steps = round(LENGTH / grid.cell)
    starts = np.argwhere(supported)
    directions = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    centers = (starts[:, None, None, :] + directions[None, :, None, :] * np.arange(steps + 1)[None, None, :, None])
    unique_centers, lookup = np.unique(centers.reshape(-1, 2), axis=0, return_inverse=True)
    squared = point_to_occupied_squared(unique_centers, np.argwhere(grid.state == 1))
    # The centers enumerate the projection of every occupied square center onto an axis-aligned segment.
    # Its exact segment distance is therefore the smallest point-to-square distance over these centers.
    distances = grid.cell * np.sqrt(squared[lookup].reshape(len(starts), 4, steps + 1).min(axis=2))

    reach = int(np.ceil(RADIUS / grid.cell))
    offsets = np.arange(-reach, reach + 1)
    distance_axis = np.maximum(np.abs(offsets) - .5, 0.) * grid.cell
    disk = distance_axis[:, None] ** 2 + distance_axis[None, :] ** 2 <= RADIUS ** 2
    unknown_cells = (grid.state == -1) | ~supported
    unknown_disk = ndimage.binary_dilation(unknown_cells, structure=disk, border_value=1)
    within = ((centers >= 0) & (centers < grid.state.shape)).all(axis=-1)
    indices = centers.clip(0, np.array(grid.state.shape) - 1)
    unknown = ((~within) | unknown_disk[indices[..., 0], indices[..., 1]]).any(axis=-1)

    pools = {key: [] for key in GROUPS}
    seen = set()
    for start_index, start in enumerate(starts):
        for direction_index, direction in enumerate(directions):
            goal = start + steps * direction
            pair = tuple(sorted((tuple(start), tuple(goal))))
            if pair in seen:
                continue
            seen.add(pair)
            clearance = distances[start_index, direction_index]
            group = GROUPS[int(clearance >= RADIUS) + int(clearance >= RADIUS + MARGIN)]
            candidate = (pair, start, goal, clearance, bool(unknown[start_index, direction_index]))
            pools[group].append(candidate)
            if candidate[-1]:
                pools[GROUPS[-1]].append(candidate)
    return pools


def freeze(run, map_path=None):
    run = run.resolve(strict=True)
    map_path = (map_path or run / MAP).resolve(strict=True)
    map_digest = digest(map_path)
    grid = ObservationMap.read(map_path)
    if digest(map_path) != map_digest:
        raise ValueError(f"Construction map changed during freeze: {map_path}")
    pools = collect_candidates(grid)
    selected = set()
    paths = []
    rng = random.Random(SEED)
    for group, pool in pools.items():
        available = [candidate for candidate in pool if candidate[0] not in selected]
        for index, (pair, start, goal, clearance, unknown) in enumerate(rng.sample(available, min(len(available), QUOTA)), 1):
            selected.add(pair)
            start_m = [*(grid.origin + grid.cell * (start + .5)), 0.0]
            goal_m = [*(grid.origin + grid.cell * (goal + .5)), 0.0]
            paths.append({"id": f"s{GROUPS.index(group) + 1}-{index:02d}", "group": group,
                          "split": "confirm" if index % 3 == 0 else "dev",
                          "start": start_m, "goal": goal_m, "unknown_boundary_in_construction": unknown,
                          "centerline_distance_to_uninflated_occupied_cells_m": float(clearance) if np.isfinite(clearance) else None})

    record = {
        "schema_version": 1,
        "frame": "Z_UP_m",
        "construction_map": str(map_path.relative_to(run) if map_path.is_relative_to(run) else map_path),
        "construction_map_sha256": map_digest,
        "protocol": {"radius_m": RADIUS, "height_m": HEIGHT, "slope_max_deg": MAX_SLOPE,
                     "step_max_m": MAX_STEP, "extra_clearance_m": MARGIN,
                     "cell_m": grid.cell, "min_floor_frames": FLOOR_FRAMES,
                     "segment_length_m": LENGTH, "directions": ["+X", "-X", "+Y", "-Y"],
                     "seed": SEED, "quota_per_group": QUOTA, "confirm": "3rd, 6th, ... per group",
                     "unknown_pool": "swept radius intersects unknown, unsupported or out-of-map; exclude already selected"},
        "candidate_counts": {group: len(pool) for group, pool in pools.items()},
        "selected_counts": {group: {split: sum(p["group"] == group and p["split"] == split for p in paths)
                                    for split in ("dev", "confirm")} for group in GROUPS},
        "paths": paths,
    }
    write_frozen(run / QUERIES, record)
    print(json.dumps({"queries": str(run / QUERIES), "paths": len(paths),
                      "selected_counts": record["selected_counts"], "sha256": digest(run / QUERIES)}))
