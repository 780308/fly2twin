#!/usr/bin/env python3
"""Freeze the historical Truck pair database and run two native CPU mappers."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import subprocess
import sys
import time

import pycolmap as pc


EXPECTED_DB = "f9f3bce22e5f60344163f53a48d405ae1138c8841407520ce0f0c16855df555e"
ROUTES = ("global", "incremental")
SEED = 42
THREADS = 10
TIMEOUT_SECONDS = 600
REPO = Path(__file__).resolve().parents[5]


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def db_connect(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)


def canonical_value(value):
    if value is None:
        return b"n"
    if isinstance(value, int):
        return b"i" + struct.pack(">q", value)
    if isinstance(value, float):
        return b"f" + struct.pack(">d", value)
    data = value.encode("utf-8") if isinstance(value, str) else value
    return (b"s" if isinstance(value, str) else b"b") + struct.pack(">Q", len(data)) + data


def journal_sizes(path):
    return {suffix: path.with_name(path.name + suffix).stat().st_size if
            path.with_name(path.name + suffix).exists() else 0 for suffix in ("-wal", "-journal")}


def db_identity(path):
    journals = journal_sizes(path)
    if any(journals.values()):
        raise ValueError(f"nonempty SQLite sidecar for {path}: {journals}")
    database_sha = sha(path)
    tables = {}
    with db_connect(path) as conn:
        integrity = conn.execute("PRAGMA integrity_check").fetchall()
        foreign = conn.execute("PRAGMA foreign_key_check").fetchall()
        if integrity != [("ok",)] or foreign:
            raise ValueError(f"SQLite consistency failed for {path}: {integrity}, {foreign}")
        for table, schema in conn.execute(
                "SELECT name, sql FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"):
            quoted = '"' + table.replace('"', '""') + '"'
            columns = conn.execute(f"PRAGMA table_info({quoted})").fetchall()
            primary = sorted((column[5], column[0] + 1) for column in columns if column[5])
            order = ", ".join(str(i) for i in ([i for _, i in primary] or list(range(1, len(columns) + 1))))
            digest = hashlib.sha256()
            digest.update(canonical_value(schema))
            count = 0
            for row in conn.execute(f"SELECT * FROM {quoted} ORDER BY {order}"):
                for value in row:
                    digest.update(canonical_value(value))
                count += 1
            tables[table] = {"rows": count, "sha256": digest.hexdigest()}
        db_names = [name for name, in conn.execute("SELECT name FROM images ORDER BY name")]
        cameras = [
            {"camera_id": i, "model_id": model, "width": w, "height": h,
             "params": list(struct.unpack("<4d", params)), "has_prior_focal_length": bool(prior)}
            for i, model, w, h, params, prior in conn.execute("SELECT * FROM cameras ORDER BY camera_id")
        ]
        raw_matches = conn.execute("SELECT count(*), sum(rows) FROM matches").fetchone()
        pairs, pair_inliers = conn.execute("SELECT count(*), sum(rows) FROM two_view_geometries").fetchone()
        verified = conn.execute("SELECT count(*) FROM two_view_geometries WHERE rows >= 15").fetchone()[0]
    combined = hashlib.sha256("".join(f"{name}:{row['sha256']}\n" for name, row in tables.items()).encode()).hexdigest()
    if sha(path) != database_sha or journal_sizes(path) != journals:
        raise ValueError(f"SQLite bytes or sidecars changed during validation: {path}")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": database_sha, "journals": journals,
            "semantic_sha256": combined, "tables": tables, "camera_rows": cameras,
            "image_names": db_names, "raw_match_pair_rows": raw_matches[0], "raw_match_rows_total": raw_matches[1],
            "candidate_pair_rows": pairs, "two_view_inlier_rows_total": pair_inliers,
            "verified_pairs_ge15": verified, "integrity_check": "ok", "foreign_key_violations": 0}


def snapshot_db(source_path, destination_path):
    with db_connect(source_path) as source, sqlite3.connect(destination_path) as destination:
        source.backup(destination)
    destination_path.chmod(0o444)


def freeze_inputs(root, output):
    reference = root / "data/prepared/A"
    images = root / "data/sources/truck_3dgs_colmap/images"
    historical = root / "truck/B_sfm/database.db"
    source = db_identity(historical)
    if source["sha256"] != EXPECTED_DB or len(source["tables"]) != 11 or source["candidate_pair_rows"] != 1873:
        raise ValueError("historical B database identity failed")
    camera, = source["camera_rows"]
    if (camera["model_id"], camera["width"], camera["height"], camera["params"][2:]) != (1, 979, 546, [489.5, 273.0]):
        raise ValueError(f"expected frozen one-camera PINHOLE database, found {camera}")
    with (reference / "frame_map.csv").open(newline="") as f:
        old_frames = list(csv.DictReader(f))
    frames = []
    for row in old_frames:
        path = images / row["source_name"]
        digest = sha(path)
        if digest != row["image_sha256"] or Path(row["path"]).resolve() != path.resolve():
            raise ValueError(f"frozen RGB identity differs: {path}")
        frames.append({"frame_id": int(row["frame_id"]), "name": path.name, "path": str(path),
                       "sha256": digest, "bytes": path.stat().st_size})
    selection = json.loads((reference / "selection.json").read_text())
    if len(frames) != 251 or {f["name"] for f in frames} != set(source["image_names"]):
        raise ValueError("reference image set does not equal the complete database")
    if {f["name"] for f in frames} != {p.name for p in images.glob("*.jpg")}:
        raise ValueError("image directory has a different JPG population")
    if len(selection["train_indices"]) != 220 or len(selection["test_indices"]) != 31:
        raise ValueError("reference split has unexpected counts")
    if sorted(selection["train_indices"] + selection["test_indices"]) != list(range(251)):
        raise ValueError("reference split is not a partition of the input")
    for i, frame in enumerate(frames):
        frame["split"] = "train" if i in selection["train_indices"] else "development"
    write(output / "frames.json", frames)
    with (output / "frames.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(frames[0]))
        writer.writeheader()
        writer.writerows(frames)
    frozen = output / "frozen.db"
    snapshot_db(historical, frozen)
    frozen_identity = db_identity(frozen)
    d_path = root / "truck/D_sfm/database.db"
    d_identity = db_identity(d_path)
    if d_identity["semantic_sha256"] != source["semantic_sha256"]:
        differing = [table for table in source["tables"] if source["tables"][table] != d_identity["tables"].get(table)]
    else:
        differing = []
    identities = dict(historical_B=source, historical_D_current=d_identity, historical_B_D_differing_tables=differing,
                      frozen=frozen_identity, runs={})
    if frozen_identity["semantic_sha256"] != source["semantic_sha256"]:
        raise ValueError("backup differs in content from historical B database")
    reference_sha = {name: sha(reference / name)
                     for name in ("frame_map.csv", "selection.json", "cameras.npz", "source_to_work.json")}
    return images, reference, reference_sha, identities


def options_for(route, images):
    common = {"image_path": str(images), "num_threads": THREADS, "random_seed": SEED,
              "multiple_models": True, "min_model_size": 10, "min_num_matches": 15,
              "ignore_watermarks": False}
    pc.set_random_seed(SEED)
    if route == "global":
        opt = pc.GlobalPipelineOptions(**common)
        mapper = opt.mapper
        mapper.num_threads = THREADS
        mapper.random_seed = SEED
        mapper.rotation_averaging.random_seed = SEED
        mapper.global_positioning.random_seed = SEED
        mapper.global_positioning.use_gpu = False
        mapper.retriangulation.random_seed = SEED
        ba = mapper.bundle_adjustment
        ba.backend = pc.BundleAdjustmentBackend.CERES
        ba.refine_focal_length = True
        ba.refine_principal_point = False
        ba.refine_extra_params = True
        ba.ceres.use_gpu = False
        ba.ceres.solver_options.num_threads = THREADS
        return opt
    opt = pc.IncrementalPipelineOptions(**common, ba_refine_principal_point=False,
                                        ba_refine_focal_length=True, ba_refine_extra_params=True,
                                        ba_use_gpu=False, use_prior_position=False, init_num_trials=200)
    opt.ba_local_backend = opt.ba_global_backend = pc.BundleAdjustmentBackend.CERES
    opt.mapper.num_threads = THREADS
    opt.mapper.random_seed = SEED
    opt.triangulation.random_seed = SEED
    return opt


def execute(route, images, work):
    db = work / "database.db"
    output = work / "models"
    output.mkdir()
    options = options_for(route, images)
    (work / "options.txt").write_text(options.summary(write_type=True) + "\n")
    mapping = pc.global_mapping if route == "global" else pc.incremental_mapping
    start = time.perf_counter()
    models = mapping(db, images, output, options=options)
    finish = time.perf_counter()
    counts = {str(i): {"registered": model.num_reg_images(), "points": model.num_points3D(),
                       "observations": model.compute_num_observations()} for i, model in sorted(models.items())}
    write(work / "native_mapping.json", {"mapping_seconds": finish - start, "models": counts})
    if not counts:
        raise RuntimeError("no reconstruction returned")


def orchestrate(root, output):
    output.mkdir()
    images, reference, references_sha, identities = freeze_inputs(root, output)
    record = {"started_at": utc(),
              "git_sha": subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip(),
              "git_status_short": subprocess.check_output(["git", "-C", REPO, "status", "--short"], text=True).splitlines(),
              "driver_sha256": sha(Path(__file__)), "pycolmap": pc.__version__, "colmap": pc.COLMAP_version,
              "ceres": pc.__ceres_version__, "pycolmap_native_path": pc._core.__file__,
              "pycolmap_native_sha256": sha(Path(pc._core.__file__)), "python": sys.version,
              "interpreter": sys.executable, "host": os.uname().nodename,
              "reference": str(reference), "reference_sha256": references_sha,
              "frames_sha256": sha(output / "frames.csv"), "seed": SEED,
              "threads_per_mapper": THREADS, "wall_timeout_seconds_per_mapper": TIMEOUT_SECONDS,
              "disk_budget_bytes": 2 * 1024**3, "runs": []}
    write(output / "run.json", record)
    write(output / "database_identity.json", identities)
    for route in ROUTES:
        work = output / route
        work.mkdir()
        db = work / "database.db"
        shutil.copyfile(output / "frozen.db", db)
        before = db_identity(db)
        if before["sha256"] != identities["frozen"]["sha256"] or before["semantic_sha256"] != identities["frozen"]["semantic_sha256"]:
            raise ValueError(f"{route} input does not equal frozen database")
        identities["runs"][route] = {"before": before}
        write(output / "database_identity.json", identities)
        cmd = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "worker",
               "--route", route, "--images", str(images), "--work", str(work)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        machine = {"route": route, "argv": cmd, "environment_overrides": {k: env[k] for k in
                   ("CUDA_VISIBLE_DEVICES", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "PYTHONDONTWRITEBYTECODE")}, "started_at": utc()}
        record["runs"].append(machine)
        write(output / "run.json", record)
        print(f"{utc()} launching {route} (CPU): {work}", flush=True)
        start = time.perf_counter()
        with (work / "mapping.log").open("w") as f:
            try:
                process = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=TIMEOUT_SECONDS)
                machine.update(exit_code=process.returncode, timed_out=False)
            except subprocess.TimeoutExpired:
                machine.update(exit_code=124, timed_out=True)
        machine.update(wall_seconds=time.perf_counter() - start, finished_at=utc())
        write(output / "run.json", record)
        after = db_identity(db)
        identities["runs"][route]["after"] = after
        write(output / "database_identity.json", identities)
        print(f"{utc()} {route}: exit {machine['exit_code']} in {machine['wall_seconds']:.1f}s", flush=True)
        if after["semantic_sha256"] != before["semantic_sha256"]:
            raise ValueError(f"{route} mapper changed database contents")
    end = db_identity(root / "truck/B_sfm/database.db")
    if end["sha256"] != identities["historical_B"]["sha256"] or end["semantic_sha256"] != identities["historical_B"]["semantic_sha256"]:
        raise ValueError("original historical database changed")
    identities["historical_B_after_sha256"] = end["sha256"]
    write(output / "database_identity.json", identities)
    record["finished_at"] = utc()
    write(output / "run.json", record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("--work-root", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path)
    worker = sub.add_parser("worker")
    worker.add_argument("--route", required=True, choices=ROUTES)
    worker.add_argument("--images", required=True, type=Path)
    worker.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "run":
        orchestrate(args.work_root.resolve(), args.output.resolve())
    else:
        execute(args.route, args.images, args.work)


if __name__ == "__main__":
    main()
