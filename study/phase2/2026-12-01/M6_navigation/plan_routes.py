"""Select deterministic start/goal cases and run four-connected A* through observed free space."""

import argparse
import csv
import heapq
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import ndimage


DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def astar(free, start, goal):
    if not (free[start] and free[goal]):
        return []
    counter = itertools.count()
    parent = {}
    dist = {start: 0}
    queue = [(0, next(counter), 0, start)]
    while queue:
        _, _, cost, here = heapq.heappop(queue)
        if cost != dist[here]:
            continue
        if here == goal:
            path = [here]
            while here != start:
                here = parent[here]
                path.append(here)
            return path[::-1]
        for di, dj in DIRS:
            node = here[0] + di, here[1] + dj
            if not (0 <= node[0] < free.shape[0] and 0 <= node[1] < free.shape[1] and free[node]):
                continue
            if cost + 1 < dist.get(node, np.inf):
                dist[node] = cost + 1
                h = sum(abs(a - b) for a, b in zip(node, goal))
                parent[node] = here
                heapq.heappush(queue, (cost + 1 + h, next(counter), cost + 1, node))
    return []


def straight_cells(start, goal):
    """Rasterize the centre-to-centre direct segment with at most 0.025 m spacing."""
    num = int(np.ceil(4 * np.linalg.norm(goal - start))) + 1
    return np.floor(np.linspace(start + .5, goal + .5, num)).astype("i4")


def xyz(points, data):
    ij = np.asarray(points)
    x, y = (data["grid_origin_m"][:2] + (ij + .5) * data["resolution_m"]).T
    z = data["floor_model_z_m"][tuple(ij.T)]
    return np.column_stack((x, y, z))


def route_case(label, start, goal, data, path, direct, unknown_dist, obstacle_dist):
    resolution = float(data["resolution_m"])
    nav, free = data["state_2d"], data["footprint_pass"]
    clearance = data["clearance_m"]
    probe_cells = np.unique(direct, axis=0)
    start_goal_xyz = xyz([start, goal], data)
    return {
        "label": label, "start_ij": start, "goal_ij": goal, "start_goal_xyz": start_goal_xyz.tolist(),
        "clearance_inflated_endpoint_ok": bool(free[start] and free[goal]),
        "path_count": len(path), "path_m": round(resolution * max(0, len(path) - 1), 4),
        "straight_m": float(np.linalg.norm(start_goal_xyz[1, :2] - start_goal_xyz[0, :2])),
        "path_min_clearance_m": float(clearance[tuple(np.asarray(path).T)].min()) if path else None,
        "path_min_unknown_center_distance_m":
            float(unknown_dist[tuple(np.asarray(path).T)].min()) if path else None,
        "direct_min_obstacle_center_distance_m": float(obstacle_dist[tuple(probe_cells.T)].min()),
        "direct_min_unknown_center_distance_m": float(unknown_dist[tuple(probe_cells.T)].min()),
        "direct_occupied_cells": int(np.count_nonzero(nav[tuple(probe_cells.T)] == 1)),
        "direct_unknown_cells": int(np.count_nonzero(nav[tuple(probe_cells.T)] == -1)),
        "path_ij": path, "path_world_foot_xyz": xyz(path, data).tolist() if path else [],
    }


def run(occupancy, out, compact=False):
    out.mkdir(exist_ok=False, parents=True)
    with np.load(occupancy / "occupancy.npz") as source:
        data = {key: source[key] for key in source.files}
    config = json.loads((occupancy / "occupancy.json").read_text())
    labels, nav = data["components"], data["state_2d"]
    resolution = float(data["resolution_m"])
    unknown_dist = ndimage.distance_transform_edt(nav != -1) * resolution
    obstacle_dist = ndimage.distance_transform_edt(nav != 1) * resolution
    min_component_size = 25 if compact else 150
    ids = np.flatnonzero(np.bincount(labels.ravel()) >= min_component_size)
    ids = ids[ids != 0]
    rng = np.random.default_rng(20261201)
    valid_pairs = []
    for component in ids:
        free = labels == component
        candidates = np.argwhere(free)
        for _ in range(800):
            start, goal = candidates[rng.choice(len(candidates), 2, replace=False)]
            straight_m = np.linalg.norm(start - goal) * resolution
            if straight_m < (.60 if compact else 1.20):
                continue
            path = astar(free, tuple(start.tolist()), tuple(goal.tolist()))
            direct = straight_cells(start, goal)
            route = route_case("", tuple(start.tolist()), tuple(goal.tolist()), data, path, direct,
                               unknown_dist, obstacle_dist)
            route.update(component_id=int(component))
            if path:
                valid_pairs.append(route)
    # Record the seed and the selection criteria. The pairs can be reproduced
    # without reading any PhysX outcomes.
    choices = [
        ("open", lambda row: row["direct_occupied_cells"] == 0 and row["direct_unknown_cells"] == 0
         and row["path_min_clearance_m"] >= .38,
         lambda row: (-row["straight_m"], -row["path_min_clearance_m"])),
        ("detour_inflated_obstacle", lambda row: row["direct_min_obstacle_center_distance_m"] <= .300001
         and row["direct_min_unknown_center_distance_m"] >= .35 and row["path_m"] / row["straight_m"] >= 1.10,
         lambda row: (row["direct_min_obstacle_center_distance_m"], -row["path_m"] / row["straight_m"])),
        ("narrow", lambda row: row["direct_occupied_cells"] == 0 and .26 <= row["path_min_clearance_m"] <= .33,
         lambda row: (row["path_min_clearance_m"], -row["path_m"])),
        ("unknown_boundary_safe", lambda row: row["direct_min_unknown_center_distance_m"] <= .25
         and row["path_min_unknown_center_distance_m"] <= .45 and row["direct_occupied_cells"] == 0,
         lambda row: (row["direct_min_unknown_center_distance_m"], -row["direct_unknown_cells"])),
    ]
    if compact:
        inflated_radius = config["physical_radius_m"] + config["inflation_margin_m"]
        center_distance = inflated_radius + resolution / np.sqrt(2)
        choices = [
            ("open", lambda r: r["direct_occupied_cells"] == 0 and r["direct_unknown_cells"] == 0
             and r["path_min_clearance_m"] >= inflated_radius + .04,
             lambda r: (-r["straight_m"], -r["path_min_clearance_m"])),
            ("detour_inflated_obstacle", lambda r: r["direct_min_obstacle_center_distance_m"] <= center_distance
             and r["path_m"] / r["straight_m"] >= 1.10,
             lambda r: (r["direct_min_obstacle_center_distance_m"], -r["path_m"] / r["straight_m"])),
            ("narrow", lambda r: inflated_radius <= r["path_min_clearance_m"] <= inflated_radius + .07,
             lambda r: (r["path_min_clearance_m"], -r["path_m"])),
            ("unknown_boundary_safe", lambda r: r["direct_min_unknown_center_distance_m"] <= center_distance
             and r["direct_occupied_cells"] == 0,
             lambda r: (r["direct_min_unknown_center_distance_m"], -r["direct_unknown_cells"])),
        ]
    routes = []
    seen = set()
    for label, predicate, score in choices:
        candidates = sorted((row for row in valid_pairs if predicate(row)), key=score)
        for _, group in itertools.groupby(sorted(candidates, key=lambda row: row["component_id"]),
                                           key=lambda row: row["component_id"]):
            group_count = 0
            for row in group:
                key = frozenset((row["start_ij"], row["goal_ij"]))
                if compact and any(abs(row["straight_m"] - old["straight_m"]) <= .12
                                   and np.linalg.norm(np.asarray(row["start_ij"]) - np.asarray(old["start_ij"])) <= 3
                                   and np.linalg.norm(np.asarray(row["goal_ij"]) - np.asarray(old["goal_ij"])) <= 3
                                   for old in routes if old["label"] == label):
                    continue
                if key not in seen:
                    seen.add(key)
                    routes.append({**row, "label": label})
                    group_count += 1
                    if group_count >= (4 if compact else 1):
                        break
    # Explicit negative cases. Select nearby unknown goals from the observed
    # boundary before running A*. A PhysX miss cannot turn a reject into a pass.
    for blocked_state, label, near in ((-1, "unknown_goal_rejected", unknown_dist),
                                       (1, "occupied_goal_rejected", obstacle_dist)):
        blocked = np.argwhere(nav == blocked_state)
        for component in ids:
            start = min(np.argwhere(labels == component), key=lambda p: near[tuple(p)])
            goal = blocked[np.argmin(np.linalg.norm(blocked - start, axis=1))]
            path = astar(data["footprint_pass"], tuple(start.tolist()), tuple(goal.tolist()))
            routes.append(route_case(label, tuple(start.tolist()), tuple(goal.tolist()), data, path,
                                     straight_cells(start, goal), unknown_dist, obstacle_dist))
    minimum_paths = 10
    success = sum(bool(row["path_ij"]) for row in routes)
    for i, row in enumerate(routes):
        row["route_id"] = f"P{i + 1:02d}"
    manifest = {
        "planner": "4-connected A* with Manhattan heuristic, no diagonal corner cutting",
        "direct_obstacle_detour": "Direct line enters the obstacle inflation envelope; A* stays outside it. The solid rectangular body can fit inside its safety envelope.",
        "seed": 20261201, "tested_candidate_pairs": len(valid_pairs), "component_min_cells": min_component_size,
        "planned_routes": success, "required_planned_routes": minimum_paths,
        "footprint_m": config["footprint_m"], "body_bottom_m": config["body_bottom_m"],
        "world_gravity": config["world_gravity"], "floor_plane": config["floor"]["plane_in_world_z_equals_ax_by_plus_c"],
        "routes": routes,
    }
    (out / "routes.json").write_text(json.dumps(manifest, indent=2) + "\n")
    keys = [key for key in routes[0] if key not in ("path_world_foot_xyz", "path_ij", "start_goal_xyz")]
    with (out / "routes.csv").open("w") as file:
        fieldnames = list(dict.fromkeys(["route_id", *keys]))
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(routes)
    print(json.dumps({"planned": success, "labels": {key: sum(r["label"] == key for r in routes)
                                                     for key, _, _ in choices}}), flush=True)
    if success < minimum_paths:
        raise RuntimeError(f"The planned dataset contains only {success}/{minimum_paths} distinct accepted paths")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("occupancy", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    run(args.occupancy, args.out, args.compact)
