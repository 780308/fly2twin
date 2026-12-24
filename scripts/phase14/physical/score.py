"""Predict from relocated assets, then join predictions to independent labels."""

from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from .common import (ARMS, CHECKERS, KINDS, RADII, STATES, agreement, digest, load, path_receipt,
                     read_paths, verify_exact_rows, write_frozen)


GRID = Path("map/observed_free_map.npz")
COLLISION = Path("measured_collision.usdc")


def predict(asset, paths, split, out):
    from scripts.phase13.physical.freeze import ObservationMap
    from scripts.phase13.physical.geometry import SurfaceChecker, mesh_triangles
    from scripts.phase13.physical.grid import GridChecker

    began = perf_counter()
    source = read_paths(paths, split)
    receipt = load(asset / "build.json")
    if receipt["status"] != "PASS":
        raise ValueError("Expected completed independent build")
    for expected in (GRID, COLLISION):
        if receipt["assets"][str(expected)] != digest(asset / expected):
            raise ValueError(f"Asset digest mismatch: {expected}")
    checker = GridChecker(ObservationMap.read(asset / GRID))
    floor, obstacles, readback = mesh_triangles(asset / COLLISION)
    if ([row["path"] for row in readback["layers"]] != [str(asset / COLLISION)]
            or readback["robot_colliders_excluded"]):
        raise ValueError("Independent collider composed external USD content")
    bounds = {"support": floor, "obstacle": obstacles}
    for row in readback["scene_colliders"]:
        name = row["role"]
        if row["triangles"] != receipt["triangle_counts"][name]:
            raise ValueError(f"Collider face count changed when reopening {name}")
        row["triangle_sha256"] = sha256(bounds[name].astype("<f8", copy=False).tobytes()).hexdigest()
    surface = SurfaceChecker(floor, obstacles)
    rows = []
    for row in source["paths"]:
        points = [row["start"], row["goal"]]
        grid = {name: checker.sweep(points, radius) for name, radius in RADII.items()}
        loaded = {name: surface.sweep(points, radius) for name, radius in RADII.items()}
        combined = {}
        for name in RADII:
            pair = {grid[name]["status"], loaded[name]["status"]}
            combined[name] = {"status": "PASS" if pair == {"PASS"} else "BLOCKED" if "BLOCKED" in pair else "UNKNOWN"}
        rows.append(row | {"grid": grid, "loaded_collision": loaded, "combined": combined})
    write_frozen(out / "predictions.json", path_receipt(split, rows, arm=receipt["arm"],
        paths_sha256=digest(paths), build_sha256=digest(asset / "build.json"), asset_sha256=receipt["assets"],
        group_manifest_sha256=receipt["manifest_sha256"], pairing=receipt.get("pairing"),
        loaded_collision=readback, seconds=perf_counter() - began))


def fraction(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "ratio": numerator / denominator if denominator else None}


def summarize(rows, checker, radius):
    truth = [row[f"reference_{radius}"] for row in rows]
    known_pass, known_blocked = truth.count("PASS"), truth.count("BLOCKED")
    predictions = {arm: [row[f"{arm}_{checker}_{radius}"] for row in rows] for arm in ARMS}
    metrics = {"reference": {state: truth.count(state) for state in STATES}, "arms": {}}
    for arm, predicted in predictions.items():
        joint = Counter(zip(predicted, truth, strict=True))
        metrics["arms"][arm] = {
            "prediction": {state: predicted.count(state) for state in STATES},
            "false_pass": fraction(joint["PASS", "BLOCKED"], known_blocked),
            "false_blocked": fraction(joint["BLOCKED", "PASS"], known_pass),
            "not_admitted_among_true_pass": fraction(joint["BLOCKED", "PASS"] + joint["UNKNOWN", "PASS"], known_pass),
            "unknown_all": fraction(predicted.count("UNKNOWN"), len(rows)),
            "unknown_true_pass": fraction(joint["UNKNOWN", "PASS"], known_pass),
            "unknown_true_blocked": fraction(joint["UNKNOWN", "BLOCKED"], known_blocked),
            "joint": {f"{p}:{t}": joint[p, t] for p in STATES for t in STATES},
        }
    transitions = Counter(zip(truth, predictions["H"], predictions["M90"], strict=True))
    triples = list(zip(rows, truth, predictions["H"], predictions["M90"], strict=True))
    metrics["paired"] = {
        "truth_H_M90": {f"{t}:{h}:{m}": n for (t, h, m), n in sorted(transitions.items())},
        "new_false_pass_M90": [row["id"] for row, ref, h, m in triples if ref == "BLOCKED" and h != "PASS" and m == "PASS"],
        "removed_false_pass_M90": [row["id"] for row, ref, h, m in triples if ref == "BLOCKED" and h == "PASS" and m != "PASS"],
        "new_correct_pass_M90": [row["id"] for row, ref, h, m in triples if ref == "PASS" and h != "PASS" and m == "PASS"],
        "lost_correct_pass_M90": [row["id"] for row, ref, h, m in triples if ref == "PASS" and h == "PASS" and m != "PASS"],
    }
    return metrics


def all_metrics(rows):
    return {kind: {radius: {checker: summarize(selected, checker, radius) for checker in CHECKERS}
                   for radius in RADII}
            for kind in KINDS if (selected := [row for row in rows if row["kind"] == kind])}


def score(paths, reference, h, m90, split, out):
    expected = read_paths(paths, split)["paths"]
    truth = read_paths(reference, split)
    arms = {arm: read_paths(path, split) for arm, path in zip(ARMS, (h, m90), strict=True)}
    frozen = digest(paths)
    for item in (truth, *arms.values()):
        if item["paths_sha256"] != frozen:
            raise ValueError("Datasets use different adjudicated path files")
        verify_exact_rows(expected, item["paths"])
    if (any(item["arm"] != arm for arm, item in arms.items())
            or arms["H"]["group_manifest_sha256"] == arms["M90"]["group_manifest_sha256"]
            or arms["H"]["build_sha256"] == arms["M90"]["build_sha256"]):
        raise ValueError("Expected distinct, correctly ordered H/M90 builds")
    high_pair, mixed_pair = (arms[arm]["pairing"] for arm in ARMS)
    common_high = mixed_pair["high_image_sha256"]
    high_images = high_pair["high_image_sha256"]
    pairing = {"same_xy_orientation_ordered_sites":
               high_pair["ordered_site_xy_orientation_sha256"] == mixed_pair["ordered_site_xy_orientation_sha256"],
               "H_high": len(high_images), "M90_high": len(common_high),
               "unchanged_high_rgbd": sum(high_images.get(site) == evidence for site, evidence in common_high.items())}
    if (not pairing["same_xy_orientation_ordered_sites"] or pairing["H_high"] != 362
            or pairing["M90_high"] != 272 or pairing["unchanged_high_rgbd"] != 272):
        raise ValueError(f"Observed groups differ beyond the frozen height substitutions: {pairing}")
    rows = []
    for path, ref, high, mixed in zip(expected, truth["paths"], arms["H"]["paths"], arms["M90"]["paths"], strict=True):
        agreement(ref["reference"])
        row = {"split": split, "id": path["id"], "kind": path["kind"]}
        row.update({f"{endpoint}_{axis}_m": value for endpoint in ("start", "goal")
                    for axis, value in zip("xyz", path[endpoint], strict=True)})
        row.update({f"reference_{r}": ref["reference"][r]["status"] for r in RADII})
        for arm, prediction in zip(ARMS, (high, mixed), strict=True):
            for checker in CHECKERS:
                agreement(prediction[checker])
                row.update({f"{arm}_{checker}_{r}": prediction[checker][r]["status"] for r in RADII})
        rows.append(row)
    if any(out.iterdir()) or not rows:
        raise ValueError("Expected an empty score directory and at least one frozen path")
    with (out / "paths.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_frozen(out / "summary.json", {"split": split, "path_count": len(rows), "paths_sha256": frozen,
        "reference_sha256": digest(reference), "reference_status": truth["status"], "diagnostic_candidates": truth["diagnostics"],
        "pairing": pairing,
        "predictions_sha256": {"H": digest(h), "M90": digest(m90)},
        "build_sha256": {arm: arms[arm]["build_sha256"] for arm in ARMS},
        "metrics": all_metrics(rows), "table_sha256": digest(out / "paths.csv")})


def verify_table(paths, summary):
    with paths.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    receipt = load(summary)
    if (receipt["table_sha256"] != digest(paths) or receipt["path_count"] != len(rows)
            or receipt["metrics"] != all_metrics(rows)):
        raise ValueError("Physical table differs from the archived summary")
    return {"status": "PASS", "split": receipt["split"], "path_count": len(rows), "sha256": digest(paths)}
