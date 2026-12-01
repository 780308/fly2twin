#!/usr/bin/env python3
"""Run same-start, same-observation CPU Ceres BA on both E03 models."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time

import numpy as np
import pycolmap as pc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "E03_frontend"))
from analyze import (edges, evaluate, metric_pair_rows, model_inventory, reference_poses)  # noqa: E402
from run import sha, write  # noqa: E402


THREADS = 8
MAX_SECONDS = 120
MODES = ("fixed", "refine_focal")
ROUTES = ("global", "incremental")


def observations(rec):
    digest = hashlib.sha256()
    total = 0
    for image_id in sorted(rec.reg_image_ids()):
        image = rec.image(image_id)
        digest.update(image.name.encode() + b"\0")
        for point_index, point in enumerate(image.points2D):
            if point.has_point3D():
                digest.update(struct.pack(">QQdd", point_index, point.point3D_id, *point.xy))
                total += 1
    if total != rec.compute_num_observations():
        raise ValueError(f"measured {total} tracked observations differs from native count")
    return {"registered": sorted(rec.reg_image_ids()), "observation_sha256": digest.hexdigest(),
            "observations": total, "points": sorted(rec.points3D)}


def fingerprints(path):
    return {p.name: sha(p) for p in sorted(path.glob("*.bin"))}


def optimize(source, output, mode, expected, route):
    rec = pc.Reconstruction(source)
    observed = observations(rec)
    if observed != expected:
        raise ValueError("BA initial registered population/observations differ")
    config = pc.BundleAdjustmentConfig()
    for image_id in sorted(rec.reg_image_ids()):
        config.add_image(image_id)
    config.fix_gauge(pc.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    opts = pc.BundleAdjustmentOptions()
    opts.refine_focal_length = mode == "refine_focal"
    opts.refine_principal_point = False
    opts.refine_extra_params = False
    opts.refine_sensor_from_rig = False
    opts.print_summary = True
    opts.backend = pc.BundleAdjustmentBackend.CERES
    opts.ceres.use_gpu = False
    opts.ceres.loss_function_type = pc.LossFunctionType.HUBER
    opts.ceres.loss_function_scale = 1.0
    opts.ceres.solver_options.max_num_iterations = 40
    opts.ceres.solver_options.max_solver_time_in_seconds = MAX_SECONDS
    opts.ceres.solver_options.num_threads = THREADS
    opts.ceres.solver_options.function_tolerance = 1e-8
    (output / "options.txt").write_text(opts.summary() + "\n" + config.summary() + "\n")
    if config.num_residuals(rec) != 2 * expected["observations"]:
        raise ValueError("BA residual denominator differs from shared graph")
    pc.set_random_seed(42)
    ba = pc.create_default_bundle_adjuster(opts, config, rec)
    started = time.perf_counter()
    summary = ba.solve()
    elapsed = time.perf_counter() - started
    if not summary.is_solution_usable():
        raise RuntimeError(summary.brief_report())
    target = output / "model"
    target.mkdir()
    rec.write(target)
    loaded = pc.Reconstruction(target)
    after = observations(loaded)
    if after != expected:
        raise ValueError("BA changed the original observation/point graph")
    cost = summary.ceres_summary
    record = {"route": route, "mode": mode, "wall_seconds": elapsed, "ceres_max_seconds": MAX_SECONDS,
              "termination": str(summary.termination_type), "usable": bool(summary.is_solution_usable()),
              "residual_scalars": summary.num_residuals, "initial_ceres_huber_cost": cost.initial_cost,
              "final_ceres_huber_cost": cost.final_cost, "ceres_brief_report": summary.brief_report(),
              "gauge": str(config.fixed_gauge), "input": str(source), "input_sha256": fingerprints(source),
              "output_sha256": fingerprints(target), "observation_sha256": expected["observation_sha256"]}
    write(output / "solver.json", record)
    return loaded, record


def csv_file(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("e03", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    e03, out = a.e03.resolve(), a.output.resolve()
    out.mkdir()
    record = json.loads((e03 / "run.json").read_text())
    frames = json.loads((e03 / "frames.json").read_text())
    ref_path = Path(record["reference"]) / "cameras.npz"
    if sha(ref_path) != record["reference_sha256"]["cameras.npz"]:
        raise ValueError("public A cameras differ from E03")
    ref = reference_poses(ref_path, frames)
    pairs = metric_pair_rows(e03 / "frozen.db")
    metrics, frame_rows, edge_rows = {}, [], []
    for route in ROUTES:
        rec, index, _ = model_inventory(route, e03, frames)
        source = e03 / route / "models" / str(index)
        expected = observations(rec)
        was = fingerprints(source)
        metrics[route] = {}
        for mode in ("original", *MODES):
            name = f"{route}_{mode}"
            if mode == "original":
                model, solver = rec, None
            else:
                dest = out / name
                dest.mkdir()
                print(f"Running {name} ({expected['observations']} observations)", flush=True)
                model, solver = optimize(source, dest, mode, expected, route)
            native, per_frame, summary = evaluate(name, model, frames, ref, index, {})
            per_edge, summary["edges"] = edges(name, "day3", frames, native, pairs)
            summary["solver"] = solver
            summary["observation_sha256"] = expected["observation_sha256"]
            summary["three_original_edges"] = [e for e in per_edge if e["original_edge"]]
            frame_rows.extend(per_frame)
            edge_rows.extend(per_edge)
            metrics[route][mode] = summary
        if fingerprints(source) != was:
            raise ValueError("historical E03 model files changed")
    csv_file(out / "per_frame.csv", frame_rows)
    csv_file(out / "adjacent_edges.csv", edge_rows)
    write(out / "summary.json", {"e03": str(e03), "python": sys.version, "pycolmap": pc.__version__,
                                "ceres": pc.__ceres_version__, "script_sha256": sha(Path(__file__)),
                                "head": os.popen("git rev-parse HEAD").read().strip(), "results": metrics})


if __name__ == "__main__":
    main()
