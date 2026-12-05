#!/usr/bin/env python3
"""Run the frozen P3 cycle diagnosis, candidates, and E03/D checks."""

import argparse
from contextlib import closing
import csv
import importlib
import json
import platform
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pycolmap as pc
import scipy

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
M2 = REPO / "study/phase2/2026-12-01/M2_glomap"
sys.path.insert(0, str(M2))

from trace import HISTORIC_CODE, make_graph, mapping_options, native_poses, open_pipeline, sha, write
from analyze import edges, fit_sim3, metric_pair_rows, reprojection, rotation_angle
from cycles import diagnose, distribution, pair_id
from run import db_identity, utc
from weighted import establish_tracks, replay_rotations, run_weighted

WORK = REPO.parent / "fly2twin_work"
E03 = WORK / "sprint_20261201/E03_same_database_cpu"
HISTORICAL = WORK / "phase2_20261201/m2_trace_01"
IMAGES = WORK / "data/sources/truck_3dgs_colmap/images"
FROZEN = E03 / "frozen.db"
REFERENCES = {"UNIFORM": HISTORICAL / "baseline_retry_02/models/export",
              "INLIER_MATCH_COUNT": HISTORICAL / "match_count_01/models/export",
              "E03_incremental": E03 / "incremental/models/0"}


def read(path):
    return json.loads(path.read_text())


def csv_rows(path, rows, fieldnames=None):
    with path.open("w", newline="") as record:
        if rows or fieldnames:
            writer = csv.DictWriter(record, fieldnames or list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def model_sha(path):
    return {item.name: sha(item) for item in sorted(path.glob("*.bin"))}


def frozen_frames(cfg):
    frames = read(E03 / "frames.json")
    assert len(frames) == cfg["images"] and len({f["name"] for f in frames}) == cfg["images"]
    assert sum(f["split"] == "train" for f in frames) == cfg["train"]
    assert sum(f["split"] == "development" for f in frames) == cfg["development"]
    return frames


def frozen_setup(args):
    cfg = read(HERE / "protocol.json")
    frames = frozen_frames(cfg)
    library = Path(importlib.import_module("pycolmap._core").__file__)
    if sha(FROZEN) != cfg["input_database_sha256"] or sha(library) != cfg["native_core_sha256"] or pc.has_cuda:
        raise ValueError("unexpected frozen database or native CPU library")
    return cfg, frames, library


def get_cache(path, cfg):
    database = pc.Database.open(path)
    cache = pc.DatabaseCache.create(database, pc.DatabaseCacheOptions(min_num_matches=cfg["min_native_inliers"],
                                                                     ignore_watermarks=False))
    database.close()
    if cache.num_images() != cfg["images"]:
        raise ValueError("unexpected frozen cache image count")
    return cache


def diagnose_frozen(args):
    cfg, frames, library = frozen_setup(args)
    out = args.out / "diagnosis"
    out.mkdir()
    snapshot = out / "copy.db"
    shutil.copyfile(FROZEN, snapshot)
    files = [E03 / "frames.json", E03 / "run.json", FROZEN, library, HERE / "protocol.json",
             HERE.parent / "decision_protocol.md", HERE / "cycles.py", HERE / "weighted.py", Path(__file__),
             HERE / "run_cycle.sh", M2 / "trace.py", M2 / "compare.py", HISTORIC_CODE / "run.py",
             HISTORIC_CODE / "analyze.py", HISTORIC_CODE.parent / "day3_ba/fixed_depth_sensitivity.py"]
    inputs = {str(path): sha(path) for path in files}
    rgb = {f["name"]: sha(IMAGES / f["name"]) for f in frames}
    if any(rgb[f["name"]] != f["sha256"] for f in frames):
        raise ValueError("frozen JPEG SHA did not match")
    write(out / "inputs.json", {"input_sha256": inputs, "RGB_sha256": rgb, "timestamp_utc": utc(),
                                "source_commit": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
                                "native_version": pc.__version__, "scipy_version": scipy.__version__, "numpy_version": np.__version__,
                                "python_version": platform.python_version(), "host": platform.node(),
                                "native_source_commit": cfg["native_source_commit"]})
    shutil.copyfile(HERE / "protocol.json", out / "protocol.json")
    options = mapping_options(IMAGES, False)
    (out / "mapping_options.txt").write_text(options.summary() + "\n")
    cache = get_cache(snapshot, cfg)
    graph, original = make_graph(cache)
    results = diagnose(cache, {f["name"]: f["frame_id"] for f in frames}, original, cfg)
    csv_rows(out / "all_short_cycles.csv", results["cycles"])
    csv_rows(out / "cycle_residuals.csv", results["edges"])
    csv_rows(out / "independent_paths.csv", results["paths"])
    csv_rows(out / "competition.csv", results["competition"])
    csv_rows(out / "prune_decisions.csv", results["decisions"], None if results["decisions"] else ["pair_id", "decision"])
    write(out / "relative_poses.json", original)
    write(out / "interventions_locked.json", {"weights": results["weights"], "pruned_pair_ids": sorted(results["removed"]),
                                             "selection_utc": utc(), "graph_connected_images": results["filtered_graph_connected_images"],
                                             "diagnosis_policy_sha256": sha(out / "protocol.json"),
                                             "native_graph_edges": graph.num_edges, "database_copy_sha256": sha(snapshot)})
    write(out / "diagnosis_summary.json", {
        "native_graph_edges": graph.num_edges, "verified_poses": len(original),
        "round_trip_graph_db": sha(FROZEN) == cfg["input_database_sha256"],
        "cycle_closure_deg": {str(length): distribution([r["closure_deg"] for r in results["cycles"] if r["length"] == length])
                              for length in (3, 4)},
        "cycle_counts": {str(length): sum(r["length"] == length for r in results["cycles"]) for length in (3, 4)},
        "independent_path_count": distribution([r["independent_paths"] for r in results["edges"]]),
        "weight_distribution": distribution(list(results["weights"].values())),
        "missing_loop_count": sum(r["independent_paths"] == 0 for r in results["edges"]),
        "one_path_only_count": sum(r["independent_paths"] == 1 for r in results["edges"]),
        "prune_considered": len(results["decisions"]), "pruned_edges": len(results["removed"]),
        "focal_edges": [r for r in results["edges"] if r["role"] != "background"]
    })
    print(f"diagnosis: {graph.num_edges} native edges, {len(results['cycles'])} unique loops, "
          f"{len(results['removed'])} frozen removals", flush=True)


def make_pruned_db(path, excluded):
    shutil.copyfile(FROZEN, path)
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as db, db:
        if db.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
            raise ValueError("could not switch the private pruned database to rollback journaling")
        db.execute("ATTACH DATABASE ? AS frozen", (FROZEN.as_uri() + "?mode=ro&immutable=1",))
        changes = {}
        marks = ",".join("?" for _ in excluded)
        for table in ("two_view_geometries", "matches"):
            before = db.execute(f"SELECT count(*), sum(rows) FROM {table}").fetchone()
            affected = db.execute(f"SELECT pair_id, rows FROM {table} WHERE pair_id IN ({marks}) ORDER BY pair_id",
                                  excluded).fetchall()
            statement = db.executemany(f"DELETE FROM {table} WHERE pair_id = ?", [(i,) for i in excluded])
            after = db.execute(f"SELECT count(*), sum(rows) FROM {table}").fetchone()
            diff = db.execute(f"SELECT count(*) FROM (SELECT * FROM {table} EXCEPT SELECT * FROM frozen.{table})").fetchone()[0]
            if diff or before[0] - after[0] != len(affected):
                raise ValueError("filtered SQLite rows differ from the frozen inputs")
            changes[table] = {"before": before, "after": after, "rows_deleted": statement.rowcount,
                              "deleted_pairs_and_counts": affected}
    before = db_identity(FROZEN)
    after = db_identity(path)
    for table, frozen in before["tables"].items():
        if table not in changes and frozen != after["tables"][table]:
            raise ValueError(f"non-pair table changed: {table}")
    if [row[0] for row in changes["two_view_geometries"]["deleted_pairs_and_counts"]] != excluded:
        raise ValueError("not every designated verified pair was removed")
    return {"frozen_sha256": before["sha256"], "pruned_sha256": after["sha256"], "pair_table_changes": changes,
            "nonpair_tables_unchanged": True, "integrity_check": after["integrity_check"]}


def run_pruned(args):
    cfg, frames, library = frozen_setup(args)
    staged = args.out / "diagnosis"
    choices = read(staged / "interventions_locked.json")
    out = args.out / "pruned"
    out.mkdir()
    removed = choices["pruned_pair_ids"]
    if not removed:
        write(out / "no_candidate.json", {"status": "no_eligible_removals", "timestamp_utc": utc()})
        return
    local = out / "input.db"
    integrity = make_pruned_db(local, removed)
    write(out / "pruned_database_receipt.json", {"input": integrity, "fixed_choice_hash": sha(staged / "interventions_locked.json"),
                                                "graph_connected_images": choices["graph_connected_images"]})
    db = pc.Database.open(local)
    options = mapping_options(IMAGES, False)
    (out / "mapping_options.txt").write_text(options.summary() + "\n")
    export, stages = open_pipeline(db, IMAGES, out, False)
    db.close()
    write(out / "models.json", {"export": model_sha(export),
                               "progress": {folder.name: model_sha(folder) for folder in stages},
                               "db_after": sha(local), "original_db_after": sha(FROZEN)})


def run_continuous(args):
    cfg, frames, library = frozen_setup(args)
    staged = args.out / "diagnosis"
    choices = read(staged / "interventions_locked.json")
    if sha(staged / "copy.db") != choices["database_copy_sha256"]:
        raise ValueError("frozen database copy changed")
    out = args.out / "weighted"
    out.mkdir()
    options = mapping_options(IMAGES, False)
    (out / "mapping_options.txt").write_text(options.summary() + "\n")
    writable_copy = out / "input.db"
    shutil.copyfile(staged / "copy.db", writable_copy)
    cache = get_cache(writable_copy, cfg)
    weights = {int(identifier): weight for identifier, weight in choices["weights"].items()}
    if not all(0 < weight <= 1 for weight in weights.values()) or all(weight == 1 for weight in weights.values()):
        raise ValueError("expected nontrivial frozen strictly positive continuous weights")
    (out / "interventions_locked.sha256").write_text(sha(staged / "interventions_locked.json") + "\n")
    export = run_weighted(cache, options, weights, IMAGES, out, write)
    write(out / "models.json", {"export": model_sha(export), "readonly_seed_after": sha(staged / "copy.db"),
                               "mapper_copy_after": sha(writable_copy),
                               "original_db_after": sha(FROZEN)})


def verify_replay(args):
    """Numerical no-intervention check against saved native prefix, through Track only."""
    cfg, frames, library = frozen_setup(args)
    staged = args.out / "diagnosis"
    choices = read(staged / "interventions_locked.json")
    writable_copy = args.out / "neutral_input.db"
    shutil.copyfile(staged / "copy.db", writable_copy)
    cache = get_cache(writable_copy, cfg)
    options = mapping_options(IMAGES, False)
    weights = dict.fromkeys(map(int, choices["weights"]), 1.0)
    candidate, component, graph, pairs, stats = replay_rotations(cache, options.mapper, weights)
    native = HISTORICAL / "baseline_retry_02/models/tracks_prerun"
    native_tracks = pc.Reconstruction(native)
    native_pairs = read(HISTORICAL / "baseline_analysis_01/rotation_graph.json")
    baseline_pairs = native_pairs["stages"][-1]["pairs"]
    native_valid = {int(i) for i, item in baseline_pairs.items() if item["valid"]}
    valid = {i for i in pairs if graph.is_valid(i)}
    errors = []
    for f, g in zip(frames[:-1], frames[1:]):
        im1, im2 = [candidate.find_image_with_name(frame["name"]) for frame in (f, g)]
        nat1, nat2 = [native_tracks.find_image_with_name(frame["name"]) for frame in (f, g)]
        if all(image is not None and image.has_pose for image in (im1, im2, nat1, nat2)):
            left = im2.cam_from_world().rotation * im1.cam_from_world().rotation.inverse()
            right = nat2.cam_from_world().rotation * nat1.cam_from_world().rotation.inverse()
            errors.append(float(np.degrees(left.angle_to(right))))
    track_counts = establish_tracks(candidate, component, sorted(valid), options.mapper)
    def membership(model):
        return {tuple(sorted((element.image_id, element.point2D_idx) for element in point.track.elements))
                for point in model.points3D.values()}
    observed, expected = membership(candidate), membership(native_tracks)
    write(args.out / "neutral_replay_check.json", {"native_track_model_sha256": model_sha(native),
                                                  "native_pair_receipt_sha256": sha(HISTORICAL / "baseline_analysis_01/rotation_graph.json"),
                                                  "native_registered": native_tracks.num_reg_images(),
                                                  "public_replay_registered": candidate.num_reg_images(),
                                                  "native_pairs_valid": len(native_valid), "replay_pairs_valid": len(valid),
                                                  "matching_valid_pairs": len(valid & native_valid),
                                                  "native_only_valid_pairs": sorted(native_valid - valid),
                                                  "replay_only_valid_pairs": sorted(valid - native_valid),
                                                  "native_tracks": len(expected), "public_replay_tracks": len(observed),
                                                  "exact_track_memberships_in_common": len(observed & expected),
                                                  "shared_adjacent_relative_rotation_error_deg": distribution(errors),
                                                  "adjacent_rotations_compared": len(errors), "track_counts": track_counts})


def same_points(image_a, image_b, matches):
    a = np.array([point.point3D_id for point in image_a.points2D], dtype=np.uint64)
    b = np.array([point.point3D_id for point in image_b.points2D], dtype=np.uint64)
    a, b = a[matches[:, 0]], b[matches[:, 1]]
    return int(np.count_nonzero((a == b) & (a != np.iinfo(np.uint64).max)))


def frame_pairs(frames, pairs_data):
    raw, verified, by_name = pairs_data
    with sqlite3.connect(FROZEN.as_uri() + "?immutable=1", uri=True) as db:
        result = []
        for a, b in zip(frames[:-1], frames[1:]):
            id_a, id_b = by_name[a["name"]], by_name[b["name"]]
            identifier = pair_id(id_a, id_b)
            row = db.execute("SELECT rows, cols, data FROM two_view_geometries WHERE pair_id=?", (identifier,)).fetchone()
            if not row or not row[0]:
                result.append((identifier, None))
                continue
            nrows, columns, blob = row
            if columns != 2 or nrows != verified[identifier]:
                raise ValueError("unexpected verified correspondence shape")
            matches = np.frombuffer(blob, dtype="<u4").reshape(nrows, columns)
            raw_row = db.execute("SELECT data FROM matches WHERE pair_id=?", (identifier,)).fetchone()
            if not raw_row or not set(map(tuple, matches)).issubset(set(map(tuple, np.frombuffer(raw_row[0], dtype="<u4").reshape(-1, 2)))):
                raise ValueError("verified correspondences differ from the Phase II match-score domain")
            result.append((identifier, matches if id_a < id_b else matches[:, ::-1]))
    return result


def model_eval(route, reference, frames, model_path, pair_inputs, pair_matches, cfg):
    model = pc.Reconstruction(model_path)
    if not model.is_valid():
        raise ValueError(f"invalid model {route}")
    poses, by_name = native_poses(model, frames)
    train = np.array([frame["split"] == "train" for frame in frames])
    present = np.isfinite(poses).all((1, 2))
    coverage = {"train_registered": int(np.count_nonzero(train & present)),
                "development_registered": int(np.count_nonzero(~train & present))}
    rows, diagnostics = edges(route, "phase3_eval", frames, poses, pair_inputs)
    edge_roles = {tuple(i): "target" for i in cfg["diagnosis"]["target_edges"]}
    edge_roles.update({tuple(i): "neighbor" for i in cfg["diagnosis"]["neighbor_edges"]})
    for row, (identifier, matches) in zip(rows, pair_matches):
        both = row["valid"]
        row["pair_id"] = identifier
        row["role"] = edge_roles.get((row["from_id"], row["to_id"]), "background")
        row["has_frozen_verified_pair"] = matches is not None
        row["verified_same_3D_point"] = (same_points(by_name[row["from_name"]], by_name[row["to_name"]], matches)
                                          if (both and matches is not None) else None)
        row["same_3D_for_fixed_denominator"] = row["verified_same_3D_point"] or 0
    points = {identifier: point.xyz for identifier, point in model.points3D.items()}
    lengths = [point.track.length() for point in model.points3D.values()]
    rep = [reprojection(by_name[frame["name"]], points) for frame in frames
           if frame["split"] == "train" and frame["name"] in by_name]
    errors = np.concatenate([item[0] for item in rep]) if rep else np.empty(0)
    joined = {"sim3_train": None, "D_aligned_development_center_error": None,
              "D_aligned_development_rotation_error_deg": None}
    dev_rows = []
    if present[train].all():
        scale, rotation, shift = fit_sim3(poses[train, :3, 3], reference[train, :3, 3])
        eval_mask = present & ~train
        aligned = scale * poses[eval_mask, :3, 3] @ rotation.T + shift
        dr = np.linalg.norm(aligned - reference[eval_mask, :3, 3], axis=1)
        rot = rotation @ poses[eval_mask, :3, :3]
        da = rotation_angle(rot.transpose(0, 2, 1) @ reference[eval_mask, :3, :3])
        joined = {"sim3_train": {"scale": scale, "rotation": rotation.tolist(), "shift": shift.tolist(),
                                  "fit_centers": int(train.sum())},
                  "D_aligned_development_center_error": distribution(dr),
                  "D_aligned_development_rotation_error_deg": distribution(da)}
    else:
        eval_mask = np.zeros(len(train), dtype=bool)
        dr = da = []
    evaluated = {int(i): (float(r), float(a)) for i, r, a in zip(np.flatnonzero(eval_mask), dr, da)}
    for i in np.flatnonzero(~train):
        center, angle = evaluated.get(int(i), (None, None))
        dev_rows.append({"route": route, "frame": frames[i]["frame_id"], "registered": bool(present[i]),
                         "D_center_error": center, "D_full_so3_error_deg": angle})
    stats = {"source": "Phase II / E03 historical model" if route in REFERENCES else "Phase III new model",
             "model_path": str(model_path), "model_file_sha256": model_sha(model_path), "registered": model.num_reg_images(),
             **coverage, **diagnostics, **joined,
             "points": model.num_points3D(), "observations": model.compute_num_observations(),
             "track_length": distribution(lengths), "train_reprojection_px": distribution(errors),
             "train_observations_scored": int(len(errors)),
             "train_observations_unscored": sum(item[1] for item in rep) - len(errors),
             "verified_same_3D_per_adjacent": distribution([r["same_3D_for_fixed_denominator"] for r in rows]),
             "adjacent_missing_verified_pair": sum(not r["has_frozen_verified_pair"] for r in rows),
             "adjacent_verified_pair_with_zero_same_point": sum(row["has_frozen_verified_pair"] and row["verified_same_3D_point"] == 0 for row in rows),
             "flagged_pairs": [[row["from_id"], row["to_id"]] for row in rows if row["flagged"]]}
    return rows, dev_rows, stats


def decisions_for(route, model, reference, rows, reference_rows, depth):
    def threshold(key, quantile, limit, lower=False):
        values = model[key]
        return ((values[quantile] >= limit if lower else values[quantile] <= limit)
                if values is not None else None)

    target_and_controls = [row for row in rows if row["role"] != "background"]
    d_targets = {row["pair_id"]: row["verified_same_3D_point"] for row in reference_rows if row["role"] == "target"}
    d_verified = reference["verified_same_3D_per_adjacent"]
    d_reprojection = reference["train_reprojection_px"]
    targets = [row for row in target_and_controls if row["role"] == "target"]
    return {"one_model_with_251_registered": model["registered"] == 251,
            "all_250_adjacent_valid_and_no_jump": model["valid_edges"] == 250 and model["flagged_edges"] == 0,
            "nine_focal_no_jump": all(row["valid"] and not row["flagged"] for row in target_and_controls),
            "each_target_has_90pct_D_verified_same_point": all(
                row["same_3D_for_fixed_denominator"] >= .9 * d_targets[row["pair_id"]] for row in targets),
            "all_edge_same_point_p10_at_least_90pct_D": threshold("verified_same_3D_per_adjacent", "p10", .9 * d_verified["p10"], True),
            "all_edge_same_point_p50_at_least_90pct_D": threshold("verified_same_3D_per_adjacent", "p50", .9 * d_verified["p50"], True),
            "point_count_at_least_90pct_D": model["points"] >= .9 * reference["points"],
            "observation_count_at_least_90pct_D": model["observations"] >= .9 * reference["observations"],
            "train_reprojection_p50_at_most_110pct_D": threshold("train_reprojection_px", "p50", 1.10 * d_reprojection["p50"]),
            "train_reprojection_p90_at_most_110pct_D": threshold("train_reprojection_px", "p90", 1.10 * d_reprojection["p90"]),
            "development_center_p90_at_most_D_median_step": threshold(
                "D_aligned_development_center_error", "p90", reference["step_median_native_units"]),
            "development_so3_p90_at_most_5deg": threshold("D_aligned_development_rotation_error_deg", "p90", 5),
            "fixed_depth_support_at_least_129424_of_132110": (
                depth["candidate_pixels"] == 132110 and depth["supported_pixels"] >= 129424 if depth is not None else None)}


def evaluate(args):
    from compare import depth_support
    cfg, frames, library = frozen_setup(args)
    out = args.out / "comparison"
    out.mkdir()
    candidate_paths = {"CYCLE_CONTINUOUS_PUBLIC_REPLAY": args.out / "weighted/export",
                       "CYCLE_PRUNE_NATIVE": args.out / "pruned/export"}
    paths = {**REFERENCES, **{name: path for name, path in candidate_paths.items() if (path / "images.bin").exists()}}
    reference, _ = native_poses(pc.Reconstruction(REFERENCES["E03_incremental"]), frames)
    pair_inputs = metric_pair_rows(FROZEN)
    pair_matches = frame_pairs(frames, pair_inputs)
    by_route = {}
    all_development = []
    stats = {}
    for name, path in paths.items():
        by_route[name], dev, stats[name] = model_eval(name, reference, frames, path, pair_inputs, pair_matches, cfg)
        all_development.extend(dev)
    csv_rows(out / "adjacent_edges.csv", [item for route_rows in by_route.values() for item in route_rows])
    csv_rows(out / "development_camera_errors.csv", all_development)
    ref = stats["E03_incremental"]
    d_rows = by_route["E03_incremental"]
    if [r["verified_same_3D_point"] for r in d_rows if r["role"] == "target"] != [455, 441, 489]:
        raise ValueError("D target verified track counts disagree with the frozen decision protocol")
    if ref["points"] != 36473 or ref["observations"] != 228853:
        raise ValueError("D model inventory disagrees with the frozen decision protocol")
    # The historical D evaluator requires every registered pose for the fixed
    # 220-center fit and all 29 test rows. Partial models record unverified.
    depth_support(WORK, frames, {name: path for name, path in paths.items() if stats[name]["registered"] == 251}, out)
    depth = read(out / "depth_support.json")
    if depth["routes"]["E03_incremental"]["supported_pixels"] != 130745 or any(
            report["candidate_pixels"] != 132110 for report in depth["routes"].values()):
        raise ValueError("depth agreement did not preserve the historical 132110 denominator/reference")
    historical_depth = read(M2 / "interventions/depth_support.json")
    if depth["input_sha256"] != historical_depth["input_sha256"]:
        raise ValueError("actual Phase II fixed-depth assets have changed")
    gates = {}
    for name, model in stats.items():
        model["fixed_D_depth_support"] = depth["routes"].get(name)
        checks = decisions_for(name, model, ref, by_route[name], d_rows, model["fixed_D_depth_support"])
        gates[name] = {"checks": checks, "all_checks_pass": all(value is True for value in checks.values())}
    for name in candidate_paths.keys() - stats.keys():
        gates[name] = {"checks": {}, "all_checks_pass": False,
                       "status": ("no_candidate" if (args.out / "pruned/no_candidate.json").exists() and name == "CYCLE_PRUNE_NATIVE"
                                  else "unverified_no_export")}
    matrix = [{"route": name, "origin": row["source"], "registered": row["registered"], "valid_edges": row["valid_edges"],
               "flagged_edges": row["flagged_edges"], "target_verified_same_point": " ".join(
                   str(r["verified_same_3D_point"]) for r in by_route[name] if r["role"] == "target"),
               "adjacent_same_3D_p10": row["verified_same_3D_per_adjacent"]["p10"],
               "adjacent_same_3D_p50": row["verified_same_3D_per_adjacent"]["p50"],
               "points": row["points"], "observations": row["observations"],
               "train_reprojection_p50_px": (row["train_reprojection_px"] or {}).get("p50"),
               "train_reprojection_p90_px": (row["train_reprojection_px"] or {}).get("p90"),
               "development_center_p50": (row["D_aligned_development_center_error"] or {}).get("p50"),
               "development_center_p90": (row["D_aligned_development_center_error"] or {}).get("p90"),
               "development_so3_p50_deg": (row["D_aligned_development_rotation_error_deg"] or {}).get("p50"),
               "development_so3_p90_deg": (row["D_aligned_development_rotation_error_deg"] or {}).get("p90"),
               "fixed_depth_supported": (row["fixed_D_depth_support"] or {}).get("supported_pixels"),
               "fixed_depth_denominator": (row["fixed_D_depth_support"] or {}).get("candidate_pixels"),
               "gates_pass": gates[name]["all_checks_pass"]}
              for name, row in stats.items()]
    for route in candidate_paths.keys() - stats.keys():
        matrix.append({key: (route if key == "route" else gates[route]["status"] if key == "origin" else None)
                       for key in matrix[0]})
    csv_rows(out / "intervention_matrix.csv", matrix)
    write(out / "mapper_metrics.json", stats)
    write(out / "gates.json", gates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("diagnose", "neutral", "pruned", "weighted", "evaluate"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out = args.out.resolve()
    allowed = WORK / "phase3_20261205"
    if args.out.parent != allowed or not args.out.name.startswith("p3_"):
        raise ValueError("output must use an isolated P3 work directory")
    methods = {"diagnose": diagnose_frozen, "neutral": verify_replay, "pruned": run_pruned,
               "weighted": run_continuous, "evaluate": evaluate}
    started = time.perf_counter()
    print(f"{args.stage} started {utc()}", flush=True)
    methods[args.stage](args)
    print(f"{args.stage} ended {utc()} elapsed_s={time.perf_counter() - started:.3f}", flush=True)


if __name__ == "__main__":
    main()
