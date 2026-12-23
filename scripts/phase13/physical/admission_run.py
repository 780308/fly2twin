"""Run two independently reopened Habitat and admission arms, then conventional and reference checks."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import shutil
from statistics import median
import subprocess
import sys
from time import perf_counter

from .evaluate import STAGE, load
from .freeze import MAP, QUERIES, digest, write_frozen


REPO = Path(__file__).resolve().parents[3]
STUDY = Path("study/phase13/physical")
MANIFEST = STUDY / "admission_inputs.json"
BASIS = STUDY / "icl_obj_basis.json"
LOCKED_CODE = ("admission.py", "admission_run.py", "__main__.py", "freeze.py", "evaluate.py", "geometry.py",
               "grid.py", "reference.py", "reference_paths.py", "tables.py")


def locked_checkout(commit):
    sha = subprocess.check_output(["git", "rev-parse", "--verify", f"{commit}^{{commit}}"], cwd=REPO, text=True).strip()
    paths = [MANIFEST, BASIS, Path("scripts/phase13/habitat/compare.py"),
             *(Path("scripts/phase13/physical") / name for name in LOCKED_CODE)]
    hashes = {}
    for path in paths:
        committed = subprocess.check_output(["git", "show", f"{sha}:{path}"], cwd=REPO)
        if (REPO / path).read_bytes() != committed:
            raise ValueError(f"Working copy differs from the locked commit: {path}")
        hashes[str(path)] = digest(REPO / path)
    return {"locked_commit": sha, "files_sha256": hashes}


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Locked input hash changed: {path}")
    return path


def scene_inputs(root, spec, nav_hash):
    run = root / spec["run"]
    bake = root / spec["existing_bake"]
    previous = load(checked(bake / "receipt.json", spec["bake_receipt_sha256"]))
    expected = {"queries_sha256": spec["queries_sha256"], "source_usd_sha256": spec["collision_sha256"],
                "navmesh_sha256": spec["navmesh_sha256"], "nav_executable_sha256": nav_hash, "status": "PASS"}
    if any(previous[key] != value for key, value in expected.items()):
        raise ValueError(f"Original D bake is incompatible with the locked scene: {bake}")
    scene_files = {QUERIES: "queries_sha256", MAP: "grid_sha256", STAGE: "stage_sha256",
                   STAGE.parent / "measured_collision.usdc": "collision_sha256"}
    for name, key in scene_files.items():
        checked(run / name, spec[key])
        if "equivalent_run" in spec:
            checked(root / spec["equivalent_run"] / name, spec[key])
    return run, checked(bake / "tum.navmesh", spec["navmesh_sha256"])


def call(out, step, component, arguments):
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    command = [sys.executable, "-B", "-m", component, *map(str, arguments)]
    log = logs / f"{step}.log"
    started = perf_counter()
    began_at = datetime.now(timezone.utc).isoformat()
    env = os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PXR_WORK_THREAD_LIMIT": "2",
                        "CUDA_VISIBLE_DEVICES": ""}
    with log.open("x") as stream:
        process = subprocess.Popen(command, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT)
        exit_code = process.wait()
    job = {"step": step, "argv": command, "pid": process.pid, "started_utc": began_at, "exit": exit_code,
           "wall_seconds": perf_counter() - started, "log": str(log)}
    with (out / "jobs.jsonl").open("a") as stream:
        stream.write(json.dumps(job) + "\n")
    print(json.dumps({key: job[key] for key in ("step", "pid", "exit", "wall_seconds")}), flush=True)
    if exit_code != 0:
        raise SystemExit(f"{step} exited {exit_code}: {log}")
    return job


def independent_accuracy(admission, reference=None):
    candidates = [row for row in admission["paths"] if row["original"] == "PATH_FOUND"]
    proposed = {}
    if reference is not None:
        if (reference["queries_sha256"] != admission["inputs"]["queries_sha256"] or
                reference["external_paths_sha256"] != admission["inputs"]["D_paths_sha256"] or
                reference["split"] != admission["split"]):
            raise ValueError("Independent proposal labels must use this original D replay")
        proposed = {row["id"]: row["proposed_path_reference"]["original_endpoint_bridges_common_sweep"]["body"]["status"]
                    for row in reference["paths"] if row["external_path_reachable"]}
        if set(proposed) != {row["id"] for row in candidates}:
            raise ValueError("Independent proposal evaluation dropped or added an original path")
    joint = Counter((row["admission"], proposed.get(row["id"], "UNKNOWN")) for row in candidates)
    known_pass = sum(count for (_, truth), count in joint.items() if truth == "PASS")
    known_blocked = sum(count for (_, truth), count in joint.items() if truth == "BLOCKED")
    known = known_pass + known_blocked
    saved = joint["REJECTED_BLOCKED", "BLOCKED"]
    lost = joint["REJECTED_BLOCKED", "PASS"] + joint["REJECTED_UNKNOWN", "PASS"]
    after = known_pass + saved - lost
    return {"all_original_proposals": len(candidates), "no_path_reported": len(admission["paths"]) - len(candidates),
            "GT_known_denominator": known, "GT_pass": known_pass, "GT_blocked": known_blocked,
            "GT_unknown": len(candidates) - known, "reference_available": reference is not None,
            "baseline_correct": known_pass, "post_admission_correct": after,
            "blocked_proposals_correctly_withheld": saved, "passable_proposals_withheld": lost,
            "blocked_proposals_withheld_by_unknown": joint["REJECTED_UNKNOWN", "BLOCKED"],
            "net_correct_count": saved - lost if known else None,
            "net_correctness_percentage_points": 100 * (saved - lost) / known if known else None,
            "admission_by_reference": {f"{decision}:{truth}": count for (decision, truth), count in sorted(joint.items())}}


def replay_diff(a, b):
    rows_a = {row["id"]: row for row in a["paths"]}
    rows_b = {row["id"]: row for row in b["paths"]}
    if set(rows_a) != set(rows_b):
        raise ValueError("Replay selected a different frozen sample roster")
    keys = ("original", "waypoints", "D_length_m", "D_direct_segment_reachable", "admission",
            "proposed_path_sweep", "fixed_segment_sweep")
    times = [[row["seconds"]["proposed_path_sweep"]["body"] for row in arm["paths"]
              if row["original"] == "PATH_FOUND"] for arm in (a, b)]
    timing = [{"count": len(values), "total_seconds": sum(values), "median_seconds": median(values) if values else None,
               "max_seconds": max(values) if values else None} for values in times]
    return {"D_full_output_hash_equal": a["inputs"]["D_paths_sha256"] == b["inputs"]["D_paths_sha256"],
            "changed_query_ids": {key: [query for query in rows_a if rows_a[query][key] != rows_b[query][key]] for key in keys},
            "scene_reopen_seconds": [a["reopen_seconds"], b["reopen_seconds"]],
            "body_sweep_per_proposal": timing,
            "D_batch_query_seconds": [a["inputs"]["D_batch_query_seconds"], b["inputs"]["D_batch_query_seconds"]]}


def run_protocol(root, locked_commit, out):
    runtime = locked_checkout(locked_commit)
    lock = load(REPO / MANIFEST)
    if lock["schema_version"] != 1 or lock["repeats"] != 2 or lock["split_counts"] != {"dev": 44, "confirm": 20}:
        raise ValueError("Unexpected locked repetitions or sample counts")
    root = root.resolve(strict=True)
    if shutil.disk_usage(root).free < 50 * 1024 ** 3:
        raise RuntimeError("Physical replay needs the agreed 50 GiB disk reserve")
    cpus = sorted(os.sched_getaffinity(0))[:5]
    os.sched_setaffinity(0, cpus)
    nav = checked(root / lock["nav_executable"], lock["nav_executable_sha256"])
    scenes = {name: scene_inputs(root, spec, lock["nav_executable_sha256"]) for name, spec in lock["scenes"].items()}
    reference = lock["icl_reference"]
    obj = checked(root / reference["obj"], reference["obj_sha256"])
    transform = checked(root / reference["world_transform"], reference["world_transform_sha256"])
    calibrated = {"dev": checked(root / reference["dev_calibrated"], reference["dev_calibrated_sha256"])}
    out = (out or root / "physical/admission_001").resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_frozen(out / "lock.json", runtime | {"manifest": lock, "python": sys.executable, "pid": os.getpid(),
                                                "cpu_affinity": cpus, "root": str(root)})
    gate = {}
    for repeat in range(1, lock["repeats"] + 1):
        for name, (run, mesh) in scenes.items():
            for split, count in lock["split_counts"].items():
                key = f"pass_{repeat:02d}_{name}_{split}"
                destination = out / f"pass_{repeat:02d}" / name / split
                destination.mkdir(parents=True)
                d = destination / "habitat"
                d_job = call(out, f"{key}_D", "scripts.phase13.habitat.compare",
                             ["--nav", nav, "--navmesh", mesh, "--paths", run / QUERIES,
                              "--split", split, "--out", d])
                result = destination / "admission"
                gate_job = call(out, f"{key}_admission", "scripts.phase13.physical.admission",
                                ["--queries", run / QUERIES, "--navmesh", mesh, "--comparison", d,
                                 "--stage", run / STAGE, "--split", split, "--count", count, "--out", result])
                admitted = load(result / "admission.json")
                opened = admitted["inputs"]["opened_usd"]
                loaded_layers = {layer["path"]: layer["sha256"] for layer in opened["layers"]}
                active_colliders = {mesh["layer"] for mesh in opened["scene_colliders"]}
                collision = str(run / STAGE.parent / "measured_collision.usdc")
                if (admitted["pid"] != gate_job["pid"] or active_colliders != {collision} or
                        loaded_layers.get(collision) != lock["scenes"][name]["collision_sha256"]):
                    raise ValueError(f"Admission used an unexpected process or loaded collision layer: {result}")
                gate[repeat, name, split] = {"D_paths": d / "paths.json", "admission": admitted,
                                             "D_pid": d_job["pid"], "admission_pid": gate_job["pid"],
                                             "D_wall_seconds": d_job["wall_seconds"],
                                             "admission_wall_seconds": gate_job["wall_seconds"]}

    reference_dir = out / "reference"
    reference_dir.mkdir()
    icl_run = scenes["icl"][0]
    common_reference = ["--queries", icl_run / QUERIES, "--obj", obj, "--transform", transform, "--obj-basis", REPO / BASIS]
    calibrated["confirm"] = reference_dir / "icl_confirm_fixed.json"
    call(out, "icl_confirm_reference", "scripts.phase13.physical",
         ["reference", *common_reference, "--calibration-run", icl_run, "--split", "confirm", "--out", calibrated["confirm"]])
    proposed_reference = {}
    for repeat in range(1, lock["repeats"] + 1):
        for split in lock["split_counts"]:
            path = reference_dir / f"icl_{split}_D_pass_{repeat:02d}.json"
            call(out, f"icl_{split}_GT_path_pass_{repeat:02d}", "scripts.phase13.physical.reference_paths",
                 [*common_reference, "--external", gate[repeat, "icl", split]["D_paths"], "--calibrated", calibrated[split],
                  "--out", path, "--split", split])
            proposed_reference[repeat, split] = path

    report = {}
    for name, (run, _) in scenes.items():
        records = report[name] = {}
        for split in lock["split_counts"]:
            one, two = [gate[i, name, split] for i in (1, 2)]
            checks = [independent_accuracy(gate[i, name, split]["admission"],
                                           load(proposed_reference[i, split]) if name == "icl" else None) for i in (1, 2)]
            conventional = out / "conventional" / name / split
            command = ["evaluate", "--run", run, "--out", conventional, "--split", split, "--external", one["D_paths"]]
            if name == "icl":
                command += ["--reference-evidence", calibrated[split]]
            if name == "fr1":
                command += ["--normal-route", run / "navigation/route.json"]
            call(out, f"{name}_{split}_conventional", "scripts.phase13.physical", command)
            command = ["--evidence", conventional / "paths.json", "--out", conventional / "table.csv"]
            if name == "icl":
                command += ["--reference-paths", proposed_reference[1, split]]
            call(out, f"{name}_{split}_table", "scripts.phase13.physical.tables", command)
            records[split] = {"replay": replay_diff(one["admission"], two["admission"]), "independent_accuracy": checks,
                              "executable_receipts": [{key: replay[key] for key in ("D_pid", "admission_pid",
                                                                                   "D_wall_seconds", "admission_wall_seconds")}
                                                      for replay in (one, two)],
                              "original_counts": [replay["admission"]["original_counts"] for replay in (one, two)],
                              "admission_counts": [replay["admission"]["admission_counts"] for replay in (one, two)],
                              "conventional": str(conventional / "summary.json")}
    write_frozen(out / "summary.json", {"schema_version": 1, "scenes": report,
                                        "child_peak_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--locked-commit", required=True)
    parser.add_argument("--out", type=Path)
    run_protocol(**vars(parser.parse_args()))
