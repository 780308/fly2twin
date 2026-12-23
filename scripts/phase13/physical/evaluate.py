"""Keep segment prediction, graph search, common sweep and reference errors separate."""

from collections import Counter
import csv
from itertools import pairwise
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .freeze import MARGIN, QUERIES, RADIUS, ObservationMap, digest, write_frozen
from .geometry import SurfaceChecker, mesh_triangles
from .grid import GridChecker


RADII = {"body": RADIUS, "with_margin": RADIUS + MARGIN}
STATES = ("PASS", "BLOCKED", "UNKNOWN")
STAGE = Path("A/scene/scene.usda")


def load(path):
    return json.loads(path.read_text())


def query_split(path, split):
    record = load(path)
    if record["schema_version"] != 1 or record["frame"] != "Z_UP_m":
        raise ValueError(f"Unexpected query schema or coordinate frame: {path}")
    rows = [row for row in record["paths"] if row["split"] == split]
    if len(rows) != len({row["id"] for row in rows}):
        raise ValueError(f"Duplicate frozen query ID: {path}")
    return record, rows


def compare_input(path, queries, split, query_hash):
    evidence = load(path)
    if (evidence.get("schema_version") != 1 or evidence.get("frame") != "Z_UP_m" or
            evidence.get("split") != split or evidence.get("queries_sha256", query_hash) != query_hash):
        raise ValueError(f"Mismatched schema, frame, split, or query hash: {path}")
    records = evidence["paths"]
    rows = {row["id"]: row for row in records}
    if set(rows) != {row["id"] for row in queries} or len(rows) != len(records):
        raise ValueError(f"Input must cover exactly the frozen {split} queries: {path}")
    for query in queries:
        row = rows[query["id"]]
        for side in ("start", "goal"):
            if not np.allclose(row[side], query[side], atol=1e-7, rtol=0):
                raise ValueError(f"Input moved requested {side}: {path} {query['id']}")
    return rows


def points3(points):
    path = np.array(points, dtype=float)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2 or not np.isfinite(path).all():
        raise ValueError("Expected at least two finite 3D path waypoints")
    return path


def path_length(points):
    return sum(float(np.linalg.norm(b - a)) for a, b in pairwise(points))


def sweep_proposal(query, waypoints, reported_length, surface):
    points = points3(waypoints)
    source, target = np.asarray(query["start"]), np.asarray(query["goal"])
    bridged = np.vstack([source, points, target])
    return {
        "length_3d_m": path_length(points), "length_xy_m": path_length(points[:, :2]),
        "reported_length_delta_m": None if reported_length is None else path_length(points) - reported_length,
        "maximum_waypoint_abs_z_m": float(abs(points[:, 2]).max()),
        "start_offset_xyz_m": (points[0] - source).tolist(), "goal_offset_xyz_m": (points[-1] - target).tolist(),
        "anchored_length_xy_m": path_length(bridged[:, :2]),
        "as_reported_common_sweep": {name: surface.sweep(points, radius) for name, radius in RADII.items()},
        "original_endpoint_bridges_common_sweep": {name: surface.sweep(bridged, radius) for name, radius in RADII.items()},
    }


def check_external(query, row, surface):
    if row is None:
        return {"status": "NOT_EXECUTED"}
    result = dict(row)
    result["status"] = "PATH_FOUND" if row["reachable"] else "NO_PATH_REPORTED"
    for key, out in (("waypoints", "proposed"), ("official_waypoints", "after_snap")):
        if row.get(key):
            result[out] = sweep_proposal(query, row[key], row.get("length_m"), surface)
    return result


def summarize(rows):
    stats = {}
    for name in RADII:
        predictions = [row["fixed_segment"]["grid"][name]["status"] for row in rows]
        truth = [row["reference"][name]["status"] for row in rows]
        triangles = [row["fixed_segment"]["loaded_collision"][name]["status"] for row in rows]
        known_blocked = truth.count("BLOCKED")
        known_pass = truth.count("PASS")
        false_pass = sum(a == "PASS" and b == "BLOCKED" for a, b in zip(predictions, truth))
        false_blocked = sum(a == "BLOCKED" and b == "PASS" for a, b in zip(predictions, truth))
        unknown = predictions.count("UNKNOWN")
        def fraction(numerator, denominator):
            return {"numerator": numerator, "denominator": denominator,
                    "ratio": numerator / denominator if denominator else None}
        stats[name] = {
            "grid": dict(Counter(predictions)), "loaded_collision": dict(Counter(triangles)),
            "reference": dict(Counter(truth)),
            "layer_disagreements": dict(Counter(f"{g}:{s}" for g, s in zip(predictions, triangles) if g != s)),
            "false_pass_over_reference_blocked": fraction(false_pass, known_blocked),
            "false_blocked_over_reference_pass": fraction(false_blocked, known_pass),
            "predicted_unknown_over_all_evaluated": fraction(unknown, len(predictions)),
            "reference_unknown": truth.count("UNKNOWN"),
            "reference_not_executed": sum(row["reference"][name].get("execution") == "NOT_EXECUTED" for row in rows),
            "reference_cross_check_failed": sum(row["reference"][name].get("execution") == "REFERENCE_REGISTRATION_FAILED"
                                                for row in rows),
            "grid_connectivity": dict(Counter(row["connectivity"]["grid"][name]["status"] for row in rows)),
            "grid_proposed_path_common_sweep": dict(Counter(row["connectivity"]["grid"][name]["common_sweep"]["status"]
                                                            for row in rows if "common_sweep" in row["connectivity"]["grid"][name])),
        }
    stats["external"] = {
        "find_path": dict(Counter(row["connectivity"]["external"]["status"] for row in rows)),
        "direct_segment": dict(Counter(str(row["connectivity"]["external"].get("direct_segment_reachable", "NOT_EXECUTED"))
                                       for row in rows)),
        "proposed_path_common_sweep": {name: dict(Counter(row["connectivity"]["external"]["proposed"]
                                                        ["original_endpoint_bridges_common_sweep"][name]["status"]
                                                        for row in rows if "proposed" in row["connectivity"]["external"]))
                                       for name in RADII},
        "connectivity_joint": dict(Counter(f"{row['connectivity']['grid']['body']['status']}:"
                                           f"{row['connectivity']['external']['status']}" for row in rows)),
        "length_for_both_path_proposals": [
            {"id": row["id"], "grid_m": options["grid"]["body"]["length_m"],
             "external_m": options["external"]["length_m"],
             "external_anchored_xy_m": options["external"]["proposed"]["anchored_length_xy_m"]}
            for row in rows for options in (row["connectivity"],)
            if options["grid"]["body"]["status"] == options["external"]["status"] == "PATH_FOUND"
        ],
    }
    return stats


def write_table(out, rows):
    columns = ("id", "group", "split", "grid_body", "grid_with_margin", "loaded_collision_body",
               "loaded_collision_with_margin", "reference_body", "reference_with_margin", "grid_path_body",
               "grid_path_body_length_m", "external_path", "external_path_length_m", "external_direct_segment",
               "external_path_common_sweep_body")
    with out.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            physical = row["fixed_segment"]
            grid_path = row["connectivity"]["grid"]["body"]
            external = row["connectivity"]["external"]
            proposed = external.get("proposed", {}).get("original_endpoint_bridges_common_sweep", {}).get("body", {})
            writer.writerow([row[key] for key in columns[:3]] + [
                physical[method][radius]["status"] for method in ("grid", "loaded_collision") for radius in RADII
            ] + [row["reference"][radius]["status"] for radius in RADII] + [
                grid_path["status"], grid_path["length_m"], external["status"], external.get("length_m"),
                external.get("direct_segment_reachable"), proposed.get("status")])


def evaluate(run, out, split, stage=None, external_path=None, reference_path=None, normal_route=None):
    started = perf_counter()
    run = run.resolve(strict=True)
    queries = run / QUERIES
    record, frozen = query_split(queries, split)
    frozen_hash = digest(queries)
    map_path = run / record["construction_map"]
    if digest(map_path) != record["construction_map_sha256"]:
        raise ValueError(f"Construction map changed since freeze: {map_path}")
    external = compare_input(external_path, frozen, split, frozen_hash) if external_path else {}
    reference = compare_input(reference_path, frozen, split, frozen_hash) if reference_path else {}
    grid = GridChecker(ObservationMap.read(map_path))
    floor, obstacles, stage_readback = mesh_triangles((stage or run / STAGE).resolve(strict=True))
    surface = SurfaceChecker(floor, obstacles)
    rows = []
    for query in frozen:
        start, goal = query["start"], query["goal"]
        path = points3([start, goal])
        physical = {"grid": {}, "loaded_collision": {}}
        routes = {}
        for name, radius in RADII.items():
            physical["grid"][name] = grid.sweep(path, radius)
            physical["loaded_collision"][name] = surface.sweep(path, radius)
            route = grid.route(start, goal, radius)
            if route["waypoints"]:
                route["common_sweep"] = surface.sweep(route["waypoints"], radius)
            routes[name] = route
        candidate = check_external(query, external.get(query["id"]), surface)
        truth = reference.get(query["id"], {"reference": {name: {"status": "UNKNOWN", "execution": "NOT_EXECUTED",
                                                              "reason": "No independent geometric reference"} for name in RADII}})
        if any(truth["reference"][name]["status"] not in STATES for name in RADII):
            raise ValueError(f"Invalid independent-reference state: {query['id']}")
        rows.append(query | {"fixed_segment": physical, "connectivity": {"grid": routes, "external": candidate},
                             "reference": truth["reference"]})
    out.mkdir(parents=True, exist_ok=False)
    summary = {"schema_version": 1, "frame": "Z_UP_m", "split": split, "total": len(rows),
               "status": "EXECUTED" if rows else "NO_FROZEN_QUERIES", "queries_sha256": frozen_hash,
               "construction_map_sha256": record["construction_map_sha256"],
               "external_sha256": digest(external_path) if external_path else None,
               "reference_evidence_sha256": digest(reference_path) if reference_path else None,
               "loaded_collision": stage_readback, "metrics": summarize(rows), "seconds": perf_counter() - started}
    if normal_route:
        frozen_control = load(normal_route)
        points = np.c_[frozen_control["waypoints_xy_m"], np.zeros(len(frozen_control["waypoints_xy_m"]))]
        summary["exploratory_normal_control"] = {"source": str(normal_route), "sha256": digest(normal_route),
                                                  "waypoints": points.tolist(), "length_m": path_length(points),
                                                  "grid": {name: grid.sweep(points, radius) for name, radius in RADII.items()},
                                                  "loaded_collision": {name: surface.sweep(points, radius) for name, radius in RADII.items()}}
    write_frozen(out / "paths.json", {"schema_version": 1, "frame": "Z_UP_m", "split": split,
                                      "queries_sha256": frozen_hash, "paths": rows})
    write_table(out / "paths.csv", rows)
    write_frozen(out / "summary.json", summary)
    print(json.dumps({key: summary[key] for key in ("status", "split", "total", "queries_sha256", "metrics", "seconds")}))
