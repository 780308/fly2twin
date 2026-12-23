"""Admit an original-endpoint Habitat proposal only after a live USD footprint sweep."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
from time import perf_counter

from .evaluate import RADII, compare_input, load, points3, query_split
from .freeze import digest, write_frozen
from .geometry import SurfaceChecker, mesh_triangles


DECISION = {"PASS": "ADMITTED", "BLOCKED": "REJECTED_BLOCKED", "UNKNOWN": "REJECTED_UNKNOWN"}


def checked_comparison(comparison, queries, navmesh, frozen, split):
    paths, receipt_path = comparison / "paths.json", comparison / "receipt.json"
    receipt = load(receipt_path)
    query_hash, mesh_hash = digest(queries), digest(navmesh)
    if (receipt["status"] != "PASS" or receipt["queries_sha256"] != query_hash or
            receipt["navmesh_sha256"] != mesh_hash or Path(receipt["navmesh"]).resolve() != navmesh.resolve() or
            receipt["source_usd"] is not None or receipt["pathfinder_build_wall_s"] is not None):
        raise ValueError(f"D receipt does not identify a query-only reopen of the requested inputs: {receipt_path}")
    result = compare_input(paths, frozen, split, query_hash)
    inputs = {"queries": str(queries), "queries_sha256": query_hash, "navmesh": str(navmesh),
              "navmesh_sha256": mesh_hash, "D_receipt": str(receipt_path), "D_receipt_sha256": digest(receipt_path),
              "D_paths": str(paths), "D_paths_sha256": digest(paths),
              "D_nav_executable_sha256": receipt["nav_executable_sha256"],
              "D_batch_query_seconds": receipt["pathfinder_query_wall_s"]}
    return result, inputs


def timed_sweeps(surface, points):
    reports, seconds = {}, {}
    for name, radius in RADII.items():
        started = perf_counter()
        reports[name] = surface.sweep(points, radius)
        seconds[name] = perf_counter() - started
    return reports, seconds


def inspect_row(query, d, surface):
    reachable, waypoints = d["reachable"], d["waypoints"]
    if type(reachable) is not bool or not isinstance(waypoints, list) or reachable != bool(waypoints):
        raise ValueError(f"D path policy has inconsistent reachability/waypoints: {query['id']}")
    start, goal = query["start"], query["goal"]
    if reachable:
        points3(waypoints)
        path, path_times = timed_sweeps(surface, points3([start, *waypoints, goal]))
        decision = DECISION[path["body"]["status"]]
    else:
        path, path_times = None, None
        decision = "NO_PATH_REPORTED"
    fixed, fixed_times = timed_sweeps(surface, points3([start, goal]))
    return {"id": query["id"], "group": query["group"], "split": query["split"], "start": start, "goal": goal,
            "original": "PATH_FOUND" if reachable else "NO_PATH_REPORTED", "admission": decision,
            "waypoints": waypoints, "D_length_m": d["length_m"],
            "D_direct_segment_reachable": d.get("direct_segment_reachable"),
            "proposed_path_sweep": path, "fixed_segment_sweep": fixed,
            "seconds": {"proposed_path_sweep": path_times, "fixed_segment_sweep": fixed_times}}


def write_table(output, rows):
    headings = ("id", "group", "split", "original", "admission", "D_length_m", "D_direct_segment_reachable")
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([*headings, "path_body", "path_margin", "fixed_body", "fixed_margin",
                         "path_body_seconds", "path_margin_seconds", "fixed_body_seconds", "fixed_margin_seconds"])
        for row in rows:
            path = row["proposed_path_sweep"] or {}
            fixed = row["fixed_segment_sweep"]
            path_timing = row["seconds"]["proposed_path_sweep"] or {}
            fixed_timing = row["seconds"]["fixed_segment_sweep"]
            writer.writerow([row[key] for key in headings] +
                            [path.get(name, {}).get("status") for name in RADII] +
                            [fixed[name]["status"] for name in RADII] +
                            [path_timing.get(name) for name in RADII] + [fixed_timing[name] for name in RADII])


def admission(queries, navmesh, comparison, stage, out, split, count):
    started = perf_counter()
    _, frozen = query_split(queries, split)
    if len(frozen) != count:
        raise ValueError(f"Expected {count} frozen {split} queries, found {len(frozen)}")
    original, inputs = checked_comparison(comparison, queries, navmesh, frozen, split)
    begin = perf_counter()
    floor, obstacles, layers = mesh_triangles(stage.resolve(strict=True))
    reopen_seconds = perf_counter() - begin
    begin = perf_counter()
    surface = SurfaceChecker(floor, obstacles)
    setup_seconds = perf_counter() - begin
    rows = [inspect_row(query, original[query["id"]], surface) for query in frozen]
    result = {"schema_version": 1, "frame": "Z_UP_m", "split": split, "pid": os.getpid(), "count": len(rows),
              "inputs": inputs | {"opened_usd": layers},
              "radius_m": RADII, "reopen_seconds": reopen_seconds, "sweep_setup_seconds": setup_seconds,
              "original_counts": dict(Counter(row["original"] for row in rows)),
              "admission_counts": dict(Counter(row["admission"] for row in rows)),
              "seconds": perf_counter() - started, "paths": rows}
    out.mkdir(parents=True, exist_ok=False)
    write_frozen(out / "admission.json", result)
    write_table(out / "admission.csv", rows)
    print(json.dumps({key: result[key] for key in ("pid", "count", "reopen_seconds", "original_counts", "admission_counts", "seconds")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("queries", "navmesh", "comparison", "stage", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "confirm"), required=True)
    parser.add_argument("--count", type=int, required=True)
    admission(**vars(parser.parse_args()))
