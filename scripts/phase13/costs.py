"""Extract elapsed, storage and sensor cost from original receipts without replaying any training."""
import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from scripts.phase12.runtime import read, sha, write
from .ledger import attempts
from .report import RUNS, table


def size(path):
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())


def epoch(receipt):
    return int(receipt["id"].split("-")[0])*1e-9


def milestones(w, run, history):
    original = [r for r in history if r["operation"] != "verify"]
    rel = {}
    first = epoch(original[0])
    active = 0.
    for r in original:
        start = epoch(r)
        for name, finish in r.get("stage_finish_s", {}).items():
            if name in rel:
                continue
            rel[name] = dict(pid=r["main_pid"], command_s=finish, active_s=active+finish,
                             elapsed_s=start-first+finish, receipt=r["receipt"])
        if r["status"] == "interrupted":
            log = w/Path(r["receipt"]).parent/"train.log"
            span = log.stat().st_mtime-start
            if not 250 < span < 265:
                raise ValueError("Check original training log timestamps before reconstructing the interruption")
            rel["interrupted_command"] = dict(from_launch_until_last_log_s=span, receipt=r["receipt"],
                                               last_log_mtime_ns=log.stat().st_mtime_ns)
            active += span
        else:
            active += r["elapsed_seconds"]
    for key, path in (("first_A_on_disk", "A/first.png"), ("first_onboard_on_disk", "onboard/t0000.png")):
        if (run/path).is_file():
            rel[key] = dict(elapsed_s=(run/path).stat().st_mtime-first, source=path)
    if run.parent.name != "fr1":
        probe = w/"physical/wheel_001"/run.parent.name
        rel["first_onboard_on_disk"] = dict(elapsed_s=(probe/"t0000.png").stat().st_mtime-first,
                                              source=str((probe/"t0000.png").relative_to(w)))
        rel["onboard_probe"] = {k:read(probe/"record.json")[k] for k in ("drive_s", "combined_s")}
    for label, path in (("master", "fr1/film_001/film.json"), ("share", "fr1/film_share_001/film.json")):
        if run.parent.name == "fr1":
            film = read(w/path)
            rel[label] = dict(seconds=film["seconds"], elapsed_s=datetime.fromisoformat(film["finished"]).timestamp()-first,
                              file_bytes=film["bytes"], video_sha256=film["video_sha256"])
    return dict(first_command_epoch_s=first, times=rel,
                successful_verifies=[dict(route=r["route"], elapsed_s=r["elapsed_seconds"], pid=r["main_pid"])
                                     for r in history if r["operation"] == "verify" and r["status"] == "complete"],
                memory_threshold_wait_s=sum(r.get("wait_gpu_seconds", 0) for r in history))


def latency(path, arm):
    doc = read(path)
    vr = arm == "VR"
    times = [r["observation_ms" if vr else "latency_ms"] for r in doc["frames"]]
    if (len(times) < 36 or any(r["status"] != "PASS" or (r["width"],r["height"]) != (640,480)
                               for r in doc["frames"])):
        raise ValueError(f"Insufficient 640x480 observations: {path}")
    n = len(times)-6
    p50, p95 = np.percentile(times[6:], [50, 95])
    if vr:
        alloc, reserve = [doc["cuda_memory"][f"peak_{k}_bytes"]/2**20 for k in ("allocated", "reserved")]
        load = doc["stage_seconds"]["load_gaussians_and_initialize_cuda"]
    else:
        summary = doc["stats"]
        if summary["warmup"] != 5 or summary["n"] != n:
            raise ValueError("Latency sample mismatch")
        np.testing.assert_allclose([p50, p95], [summary["p50_ms"], summary["p95_ms"]])
        alloc, reserve = [summary.get(f"peak_{k}_mib") for k in ("allocated","reserved")]
        load = summary["load_s"]
    return dict(arm=arm, load_s=load, first_ms=times[0], warmup=5, n=n,
                p50_ms=float(p50), p95_ms=float(p95), allocator_peak_mib=alloc, reserved_peak_mib=reserve,
                sha256=sha(path))


def external(w):
    tools = {}
    for build in ("run_001", "diagnostic_001"):
        logfile = w/"habitat"/build/"jobs.jsonl"
        import json
        jobs = [json.loads(row) for row in logfile.read_text().splitlines()]
        tools["habitat/"+build] = [dict(name=d["name"], pid=d["pid"], exit=d["exit"], seconds=d["elapsed_s"])
                                     for d in jobs if d["event"] == "finished"]
    for build in ("preflight_001", "fr1_001", "fr3_001"):
        runs = []
        for f in sorted((w/"vr"/build/"logs").glob("*.json")):
            row = read(f)
            if "seconds" in row and "exit_code" in row:
                runs.append(dict(name=f.stem, pid=row.get("pid"), exit=row["exit_code"], seconds=row["seconds"]))
        tools["vr/"+build] = runs
    tools["vr_scores"] = {f.parent.name:{k:read(f)[k] for k in ("main_pid", "pid", "seconds", "exit_code")}
                           for f in sorted((w/"ops/vr_scores_001").glob("*/attempt.json"))}
    return tools


def costs(w, out):
    out.mkdir(parents=True)
    history = list(attempts(w))
    result, observations, stages = {}, [], []
    for scene, name in RUNS.items():
        run = w/scene/name
        entries = [r for r in history if Path(r["run"]) == run]
        item = milestones(w, run, entries)
        result[scene] = item
        for receipt in sorted((run/"state").glob("*.json")):
            d = read(receipt)
            if d["status"] != "complete" or d["exit_code"] != 0:
                raise ValueError(f"Incomplete receipt {receipt}")
            stage = d["stage"]
            stages.append(dict(scene=scene, stage=stage, attempt=d["attempt"], pid=d["pid"],
                               seconds=d["seconds"], max_rss_kib=d["host_cost"]["max_rss_kib"],
                               output_bytes=size(run/stage), gpu_free_mib=d.get("gpu_before", {}).get("free_mib"),
                               min_free_mib_sampled=d.get("min_free_mib_sampled"), resume=d["resume_checkpoint"],
                               product_sha256=d["product"]))
        package = read(run/"A/scene/package_receipt.json")
        layout = read(run/"layout/layout.json")
        a = read(run/"A/readback.json")
        m = read(run/"navigation/map/map_summary.json")
        geo = read(run/"survey/survey.json")
        data = dict(vertices=a["vertices"], faces=a["faces"], first=a["first"],
                    atlas_slots=len(layout["selected"]), atlas_capacity=layout["slot_capacity"],
                    atlas_area_fraction=layout["assigned_area_m2"]/layout["total_area_m2"],
                    first_valid=a["first"]["valid"], geometry_checks=geo["training_surface"],
                    map={k: v for k, v in m.items() if isinstance(v, (int, float, str))},
                    nav_shapes={k:v for k,v in package.items() if k.endswith("_triangles")})
        item.update(asset=data, bytes={str(p):size(run/p) for p in
                    ("A/scene", "A/scene/appearance.png", "survey/registered_rgbd_tsdf.ply",
                     "A/scene/measured_collision.usdc", "navigation/map", ".cache", "logs", "superseded",
                     "B/scene", "train", "train/model/export/gaussians.ply", "train/model/export",
                     "sources") if (run/p).exists()})
        nav = w/"habitat/run_001"/("tum_dev" if scene == "fr1" else scene+"_dev")
        bake = read(nav/"receipt.json")
        item["D"] = dict(bytes=size(Path(bake["navmesh"])), **{k: bake[k] for k in (
            "elapsed_s", "pathfinder_build_wall_s", "pathfinder_query_wall_s", "navmesh_sha256")})
        if scene == "icl":
            continue
        seg = []
        for f in sorted((run/"train/fit").glob("segment_*.json")):
            seg.append({k:v for k, v in read(f).items() if k in (
                "iteration","first","train_seconds","segment_train_seconds","segment_wall_seconds",
                "peak_allocated_mib","peak_reserved_mib","total_visits","gaussians","fit_runtime_sha256")})
        item["segments"] = seg
        for split in (["gallery", "motion", "motion_repeat"] if scene=="fr1" else ["gallery", "dev", "confirm"]):
            for arm in ("A","B","C","VR"):
                if arm == "VR":
                    if split == "motion_repeat":
                        continue
                    group = "c_views" if split == "motion" else "c_"+split
                    folder = w/"vr"/(scene+"_001")/group
                elif split == "motion":
                    folder = run/"superseded"/read(run/"state/paired_physics.json")["attempt"]/("motion_"+arm)
                else:
                    folder = run/(split.removesuffix("_repeat")+"_"+arm)
                observations.append(dict(scene=scene, split=split, path=str(folder.relative_to(w)),
                                         **latency(folder/"render_manifest.json", arm)))
    table(out/"latency.csv", observations)
    table(out/"stages.csv", stages)
    write(out/"costs.json", dict(root=str(w), scenes=result, modules=external(w)))
    for k, v in result.items():
        print(k, {a: round(t["elapsed_s"], 3) for a, t in v["times"].items() if "elapsed_s" in t
                  and a in ("A","first_A_on_disk","first_onboard_on_disk","score_dev","score_confirm","share")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    costs(args.root.resolve(), args.out.resolve())
