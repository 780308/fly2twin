"""Assign path labels only inside the independent OBJ evaluator."""

from collections import Counter
from time import perf_counter

from scripts.phase13.physical.geometry import SurfaceChecker
from scripts.phase13.physical.reference import calibrate, read_reference, support_reference

from .candidates import DIAGNOSTIC_TARGET
from .common import RADII, digest, geometry_fields, load, path_receipt, read_paths, write_frozen


def diagnostic_class(states):
    body, margin = states["body"], states["with_margin"]
    if (body["status"] == margin["status"] == "PASS"
            and margin["clearance_after_effective_radius_lower_m"] >= .01
            and body["support_centerline_to_boundary_m"] >= RADII["body"] + .01):
        return "PASS"
    if (body["status"] == margin["status"] == "BLOCKED"
            and "collision" in body["blocked_reason"]
            and body["nearest_triangle_centerline_upper_m"] <= RADII["body"] - .01):
        return "BLOCKED"
    return None


def adjudicate(candidates, split, obj, world, basis, calibration_run, out):
    began = perf_counter()
    source = read_paths(candidates, split)
    vertices, faces, receipt = read_reference(obj, world, basis)
    triangles = vertices[faces]
    floor, ground = support_reference(triangles)
    registration = calibrate(vertices, faces, calibration_run)
    for row, original in zip(registration["frames"], load(calibration_run / "source.json")["frames"], strict=True):
        row["published_source"] = original
    valid = ground["status"] == registration["status"] == "PASS"
    checker = SurfaceChecker(triangles[floor], triangles[~floor]) if valid else None
    selected, adjudicated = [], []
    diagnostics = Counter()
    candidate_count = 0
    for row in source["paths"]:
        diagnosis = row["kind"] == "diagnostic"
        if diagnosis:
            candidate_count += 1
            if checker is None or all(diagnostics[state] == DIAGNOSTIC_TARGET for state in ("PASS", "BLOCKED")):
                continue
        points = [row["start"], row["goal"]]
        states = {radius: (checker.sweep(points, value) | {"execution": "EXECUTED"}) if valid else
                  {"status": "UNKNOWN", "execution": "REFERENCE_REGISTRATION_FAILED"}
                  for radius, value in RADII.items()}
        status = diagnostic_class(states) if diagnosis else None
        include = not diagnosis or (status is not None and diagnostics[status] < DIAGNOSTIC_TARGET)
        adjudicated.append(row | {"reference": states, "diagnostic_class": status, "selected": include})
        if include:
            selected.append(row | {"reference": states})
            if diagnosis:
                diagnostics[status] += 1
    requested = path_receipt(split, [geometry_fields(row) for row in selected],
                            candidates_sha256=digest(candidates), source=source["source"])
    write_frozen(out / "paths.json", requested)
    checked = [row for row in adjudicated if row["kind"] == "diagnostic"]
    write_frozen(out / "reference.json", path_receipt(split, selected, paths_sha256=digest(out / "paths.json"),
        candidates_sha256=digest(candidates), status="PASS" if valid else "REFERENCE_REGISTRATION_FAILED",
        reference_source=receipt, reference_ground=ground, registration=registration,
        diagnostics={"pool": candidate_count, "examined": len(checked), "unexamined": candidate_count - len(checked),
                     "selected_class_counts": dict(diagnostics), "target_per_class": DIAGNOSTIC_TARGET,
                     "examined_class_counts": dict(Counter(row["diagnostic_class"] or "AMBIGUOUS" for row in checked))},
        seconds=perf_counter() - began))
    write_frozen(out / "candidate_audit.json", path_receipt(split, adjudicated, candidates_sha256=digest(candidates)))
