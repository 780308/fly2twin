"""Freeze natural segments and a separate diagnostic candidate pool."""

from collections import Counter
from itertools import product
import random

import numpy as np
import shapely as shp

from scripts.phase13.physical.freeze import LENGTH, RADIUS, ObservationMap
from scripts.phase13.physical.grid import GridChecker, line_xy

from .common import digest, load, path_receipt, write_frozen


SEED = 14
NATURAL_TARGET = 24
DIAGNOSTIC_TARGET = 8
MIDPOINT_SPACING_M = .15
DIAGNOSTIC_GRID_M = .25
DIAGNOSTIC_PADDING_M = .5
DEV_X_MAX = -1.618
CONFIRM_X_MIN = -1.082
GEOMETRY_EPS = 1e-9


def region(start, goal):
    xlo, xhi = sorted((start[0], goal[0]))
    if xhi <= DEV_X_MAX + GEOMETRY_EPS:
        return "dev"
    if xlo >= CONFIRM_X_MIN - GEOMETRY_EPS:
        return "confirm"
    return None


def segments_natural(grid):
    checker = GridChecker(grid)
    for ij in np.argwhere((grid.state == 0) & grid.supported):
        start = np.r_[grid.origin + grid.cell * (ij + .5), 0.]
        for delta in ((LENGTH, 0, 0), (0, LENGTH, 0)):
            goal = start + delta
            split = region(start, goal)
            if split and checker.sweep([start, goal], RADIUS)["status"] == "PASS":
                yield split, start, goal


def segments_diagnostic(grid):
    centers = grid.origin + grid.cell * (np.argwhere(grid.supported) + .5)
    lo = np.ceil((centers.min(axis=0) - DIAGNOSTIC_PADDING_M) / DIAGNOSTIC_GRID_M).astype(int)
    hi = np.floor((centers.max(axis=0) + DIAGNOSTIC_PADDING_M) / DIAGNOSTIC_GRID_M).astype(int)
    angles = np.deg2rad([0, 45, 90, 135])
    offsets = np.c_[np.cos(angles), np.sin(angles), np.zeros(len(angles))] * (LENGTH / 2)
    for i, j in product(range(lo[0], hi[0] + 1), range(lo[1], hi[1] + 1)):
        center = np.array([i * DIAGNOSTIC_GRID_M, j * DIAGNOSTIC_GRID_M, 0.])
        for offset in offsets:
            start, goal = center - offset, center + offset
            if split := region(start, goal):
                yield split, start, goal


def pick(pool, kind):
    random.Random(SEED).shuffle(pool)
    selected, centers = [], []
    for start, goal in pool:
        center = (start + goal) / 2
        if kind == "natural" and any(np.linalg.norm(center - other) < MIDPOINT_SPACING_M - GEOMETRY_EPS
                                     for other in centers):
            continue
        selected.append({"id": f"{kind}-{len(selected) + 1:04d}", "kind": kind,
                         "start": start.tolist(), "goal": goal.tolist()})
        centers.append(center)
        if kind == "natural" and len(selected) == NATURAL_TARGET:
            break
    return selected


def partition_witness(dev, confirm):
    west = [line_xy([row["start"], row["goal"]]) for row in dev]
    east = [line_xy([row["start"], row["goal"]]) for row in confirm]
    tree = shp.STRtree(east)
    idx, distances = tree.query_nearest(west, return_distance=True, all_matches=False)
    pair = idx[:, int(np.argmin(distances))]
    distance = float(distances.min())
    if distance < (CONFIRM_X_MIN - DEV_X_MAX) - GEOMETRY_EPS:
        raise ValueError("Develop and confirm paths overlap the frozen separation")
    return {"centerline_distance_m": distance, "body_footprint_distance_m": distance - 2 * RADIUS,
            "closest_ids": [dev[pair[0]]["id"], confirm[pair[1]]["id"]]}


def freeze(map_path, legacy_path, protocol, commit, out):
    grid = ObservationMap.read(map_path)
    source = {"legacy_observed_map_sha256": digest(map_path), "legacy_paths_sha256": digest(legacy_path),
              "protocol_sha256": digest(protocol), "protocol_commit": commit}
    memberships = {split: [] for split in ("dev", "confirm")}
    counts = {split: {} for split in memberships}
    for kind, generate in (("natural", segments_natural), ("diagnostic", segments_diagnostic)):
        splits = {split: [] for split in memberships}
        for split, start, goal in generate(grid):
            splits[split].append((start, goal))
        for split, pool in splits.items():
            counts[split][kind] = len(pool)
            memberships[split].extend(pick(pool, kind))
    partition = partition_witness(memberships["dev"], memberships["confirm"])
    for split, rows in memberships.items():
        write_frozen(out / f"{split}.json", path_receipt(split, rows, source=source, partition=partition,
            pool_counts=counts[split], emitted_counts=dict(Counter(row["kind"] for row in rows))))
    legacy = load(legacy_path)
    if (legacy["frame"] != "Z_UP_m" or len(legacy["paths"]) != 64
            or legacy["construction_map_sha256"] != source["legacy_observed_map_sha256"]):
        raise ValueError("Legacy regression must be the 64 frozen Phase XIII ICL segments")
    rows = [{"id": row["id"], "kind": "legacy_regression", "start": row["start"], "goal": row["goal"],
             "legacy_group": row["group"], "legacy_split": row["split"]} for row in legacy["paths"]]
    write_frozen(out / "regression.json", path_receipt("regression", rows, source=source))
