#!/usr/bin/env python3
"""Exercise the continuous candidate implementation with all confidences equal to one."""

import argparse
import subprocess
from pathlib import Path
import shutil

import pycolmap as pc

from experiment import (FROZEN, HERE, IMAGES, M2, REFERENCES, REPO, WORK,
                        csv_rows, decisions_for, frame_pairs, frozen_setup,
                        get_cache, mapping_options, metric_pair_rows,
                        model_eval, model_sha, native_poses, read, sha, utc, write)
from weighted import run_weighted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main_run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out = args.out.resolve()
    primary = args.main_run.resolve()
    if args.out.parent != WORK / "phase3_20261205" or not args.out.name.startswith("p3_"):
        raise ValueError("output must use an isolated P3 work directory")
    cfg, frames, library = frozen_setup(args)
    selected = primary / "diagnosis/interventions_locked.json"
    primary_inputs = primary / "diagnosis/inputs.json"
    original = primary / "diagnosis/copy.db"
    seed = read(selected)
    if sha(original) != seed["database_copy_sha256"]:
        raise ValueError("database identity differs from weighted replay")
    prior_code = read(primary_inputs)["input_sha256"]
    files = [HERE / name for name in ("weighted.py", "cycles.py", "protocol.json")]
    if any(prior_code[str(path)] != sha(path) for path in files):
        raise ValueError("replay or intervention selection implementation changed")
    options = mapping_options(IMAGES, False)
    (args.out / "mapping_options.txt").write_text(options.summary() + "\n")
    write(args.out / "inputs.json", {
        "frozen_database_sha256": sha(FROZEN), "diagnostic_database_copy_sha256": sha(original),
        "interventions_locked_sha256": sha(selected), "primary_input_receipt_sha256": sha(primary_inputs),
        "uniform_confidence_weight": 1, "timestamp_utc": utc(),
        "source_commit": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
        "source_file_sha256": {str(path): sha(path) for path in [*files, HERE / "experiment.py", Path(__file__), library]}})
    writable = args.out / "input.db"
    shutil.copyfile(original, writable)
    cache = get_cache(writable, cfg)
    native_export = run_weighted(cache, options, {int(identifier): 1. for identifier in seed["weights"]},
                                 IMAGES, args.out, write)
    from compare import depth_support
    reference_path = REFERENCES["E03_incremental"]
    name = "UNIFORM_PUBLIC_REPLAY"
    reference, _ = native_poses(pc.Reconstruction(reference_path), frames)
    pair_inputs = metric_pair_rows(FROZEN)
    matches = frame_pairs(frames, pair_inputs)
    rows, dev, stats = model_eval(name, reference, frames, native_export, pair_inputs, matches, cfg)
    d_rows, _, d_stats = model_eval("E03_incremental", reference, frames, reference_path, pair_inputs, matches, cfg)
    csv_rows(args.out / "adjacent_edges.csv", rows)
    csv_rows(args.out / "development_camera_errors.csv", dev)
    depth_support(WORK, frames, {name: native_export} if stats["registered"] == 251 else {}, args.out)
    depth = read(args.out / "depth_support.json")
    if depth["input_sha256"] != read(M2 / "interventions/depth_support.json")["input_sha256"]:
        raise ValueError("Phase II depth assets differ")
    measured = depth["routes"].get(name)
    if measured and measured["candidate_pixels"] != 132110:
        raise ValueError("fixed D denominator changed")
    stats["fixed_D_depth_support"] = measured
    checks = decisions_for(name, stats, d_stats, rows, d_rows, measured)
    write(args.out / "metrics.json", {"metrics": stats, "checks": checks, "all_checks_pass": all(v is True for v in checks.values()),
                                    "model_file_sha256": model_sha(native_export), "sealed_database_sha256": sha(original)})
    print(f"uniform public replay ended {utc()}")


if __name__ == "__main__":
    main()
