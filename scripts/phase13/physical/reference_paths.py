"""Independently sweep offered D paths after the scene reference has passed calibration."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from .evaluate import RADII, compare_input, load, query_split, sweep_proposal
from .freeze import digest, write_frozen
from .geometry import SurfaceChecker
from .reference import read_reference, support_reference


def check_paths(queries, external, calibrated, obj, transform, obj_basis, out, split):
    started = perf_counter()
    _, frozen = query_split(queries, split)
    query_hash = digest(queries)
    proposals = compare_input(external, frozen, split, query_hash)
    previous = load(calibrated)
    approved = compare_input(calibrated, frozen, split, query_hash)
    if previous["status"] != "EXECUTED" or previous["coordinate_cross_check"]["status"] != "PASS":
        raise ValueError(f"Reference needs a passing coordinate cross-check: {calibrated}")
    world, faces, reference_inputs = read_reference(obj, transform, obj_basis)
    for key in ("obj_sha256", "obj_basis_sha256", "world_transform_sha256", "world_from_obj",
                "triangles", "vertices", "obj_import"):
        if reference_inputs[key] != previous["reference_source"][key]:
            raise ValueError(f"Reference geometry changed after calibration: {key}")
    triangles = world[faces]
    ground, ground_receipt = support_reference(triangles)
    if ground_receipt != previous["reference_ground"]:
        raise ValueError("Reference support selection changed after calibration")
    surface = SurfaceChecker(triangles[ground], triangles[~ground])

    rows = []
    for query in frozen:
        path = proposals[query["id"]]
        evidence = {"external_path_reachable": path["reachable"],
                    "external_direct_segment_reachable": path.get("direct_segment_reachable"),
                    "external_reported_length_m": path.get("length_m"),
                    "fixed_segment_reference": approved[query["id"]]["reference"]}
        if path["reachable"]:
            evidence["proposed_path_reference"] = sweep_proposal(query, path["waypoints"], path["length_m"], surface)
        rows.append(query | evidence)
    aggregates = {"D_fixed_segment_vs_reference_body": dict(Counter(
        f"{row['external_direct_segment_reachable']}:{row['fixed_segment_reference']['body']['status']}" for row in rows)),
        "D_path_offered": sum(row["external_path_reachable"] for row in rows),
        "reference_path_checks": {name: dict(Counter(row["proposed_path_reference"]
                                                    ["original_endpoint_bridges_common_sweep"][name]["status"]
                                                    for row in rows if row["external_path_reachable"]))
                                  for name in RADII}}
    result = {"schema_version": 1, "frame": "Z_UP_m", "split": split, "queries_sha256": query_hash,
              "calibrated_reference_sha256": digest(calibrated), "external_paths_sha256": digest(external),
              "metrics": aggregates, "paths": rows, "seconds": perf_counter() - started}
    write_frozen(out, result)
    print(json.dumps({"output": str(out), "metrics": aggregates, "seconds": result["seconds"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--calibrated", type=Path, required=True)
    parser.add_argument("--obj", type=Path, required=True)
    parser.add_argument("--transform", type=Path, required=True)
    parser.add_argument("--obj-basis", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "confirm"), required=True)
    check_paths(**vars(parser.parse_args()))
