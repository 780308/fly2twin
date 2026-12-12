"""Account fit, failure, reference render and memory-profiling time."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess

from recon.io.common import dump
from .inputs import TRAINING, read


def failed_attempts(log):
    active = None
    last_step, last_time = None, None
    preceding_run_time = 0.
    for line in log.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if "OutOfMemoryError" in line and active:
                yield dict(**active, last_log_iteration=last_step, last_log_seconds=last_time,
                           min_from_prior_endpoint=max(0., (last_time or 0.) - preceding_run_time), exception=line)
                active = None
            continue
        if row.get("event") == "segment_start":
            if active and last_time is not None:
                yield dict(**active, last_log_iteration=last_step, last_log_seconds=last_time,
                           min_from_prior_endpoint=max(0., last_time - preceding_run_time),
                           exception="Segment stopped without completion and was resumed from its atomic checkpoint")
            active = row
            last_step, last_time = None, None
        elif row.get("event") == "segment_end":
            preceding_run_time = row["train_seconds"]
            active = None
        elif row.get("iteration"):
            last_step, last_time = row["iteration"], row["train_seconds"]


def birth(path):
    return float(subprocess.check_output(["stat", "--format=%W", str(path)], text=True))


def run(work, out):
    segments, renders, profiles, failures, scores = [], [], [], [], []
    formal_totals = {}
    formal_segment_active = defaultdict(float)
    replay_segment_active = 0.
    for path in sorted(work.rglob("segment_*.json")):
        row = read(path)
        trial = any(part in {"replay", "replay_warm"} for part in path.relative_to(work).parts)
        segments.append(dict(path=str(path), trial=trial, row=row))
        if trial:
            replay_segment_active += row["segment_train_seconds"]
        else:
            name = path.parent.name
            formal_totals[name] = max(formal_totals.get(name, 0.), row["train_seconds"])
            formal_segment_active[name] += row["segment_train_seconds"]
    for path in sorted(work.rglob("render_receipt.json")):
        row = read(path)
        renders.append(dict(path=str(path), arm=row["arm"], seconds=row["seconds"],
                            device="cpu" if row["arm"] == "T0" else "cuda",
                            peak_reserved_mib=row.get("peak_reserved_mib")))
    for path in sorted(work.rglob("evaluation.json")):
        row = read(path)
        if "equal_weight_joint" in row:
            scores.append(dict(path=str(path), arm=row["arm"], frames=row["equal_weight_joint"]["frames"],
                               seconds=row["seconds"], device=row["device"]))
    for path in sorted(work.glob("profile_*.json")):
        row = read(path)
        started = birth(path.with_suffix(".log"))
        interval = path.stat().st_mtime - started if started > 0 else None
        profiles.append(dict(path=str(path), gaussians=row["growth_limit"], approximate_wall_seconds=interval,
                             peak_reserved_mib=row["max_peak_reserved_mib"], lowest_free_mib=row["min_free_mib"]))
    for log in sorted(work.glob("*-seed*.log")):
        failures.extend(dict(path=str(log), **item) for item in failed_attempts(log))
    successful_wall = sum(item["row"]["segment_wall_seconds"] for item in segments)
    formal_active = sum(formal_totals.values())
    successful_process_active = sum(formal_segment_active.values()) + replay_segment_active
    recovered_active = {name: max(0., total - formal_segment_active[name])
                        for name, total in formal_totals.items()}
    failed_time_by_run = defaultdict(float)
    for item in failures:
        failed_time_by_run[Path(item["path"]).stem] += item["min_from_prior_endpoint"]
    failed_time_floor = sum(failed_time_by_run.values())
    # The restored prefix belongs to the interrupted process in wall-time accounting.
    interrupted_time_floor = sum(max(recovered_active.get(name, 0.), failed_time_by_run.get(name, 0.))
                                 for name in recovered_active.keys() | failed_time_by_run.keys())
    profile_wall = sum(item["approximate_wall_seconds"] or 0. for item in profiles)
    render_wall = sum(item["seconds"] for item in renders if item["device"] == "cuda")
    cuda_score_wall = sum(item["seconds"] for item in scores if item["device"] == "cuda")
    cpu_score_wall = sum(item["seconds"] for item in scores if item["device"] == "cpu")
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "cost.json", dict(
        updated=datetime.now(timezone.utc).isoformat(), successful_segment_wall_seconds=successful_wall,
        successful_segment_active_training_seconds=formal_active + replay_segment_active,
        successful_process_active_training_seconds=successful_process_active,
        formal_active_training_seconds=formal_active, formal_runs_train_seconds=formal_totals,
        replay_segment_active_training_seconds=replay_segment_active,
        recovered_active_training_seconds=sum(recovered_active.values()),
        recovered_active_training_seconds_by_run=recovered_active,
        failed_attempt_logged_lower_bound_seconds=failed_time_floor,
        interrupted_fit_active_training_lower_bound_seconds=interrupted_time_floor,
        profiling_approx_wall_seconds=profile_wall, gaussian_render_wall_seconds=render_wall,
        gpu_score_wall_seconds=cuda_score_wall, cpu_score_wall_seconds=cpu_score_wall,
        t0_cpu_render_wall_seconds=sum(item["seconds"] for item in renders if item["device"] == "cpu"),
        subtotal_gpu_process_wall_seconds=successful_wall + profile_wall + render_wall + cuda_score_wall + interrupted_time_floor,
        fit_segments=segments, memory_profiles=profiles, gaussian_renders=renders, failed_fit_attempts=failures,
        development_scores=scores,
        local_work_total_gib=int(subprocess.check_output(["du", "-s", "--block-size=1", str(work)], text=True).split()[0]) / 2**30,
        disk_free_gib=shutil.disk_usage(work).free / 2**30,
        scope="Reconstruction stages. Film and native display sessions have a separate accounting.",
        rule=("Formal active time is cumulative at the last successful endpoint of each run and includes restored work. "
              "Replay cost counts each successful process separately. The GPU wall subtotal adds successful process "
              "wall receipts and the interrupted-process lower bound once, with render, profile and score time."),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--work", type=Path, default=TRAINING)
    args = parser.parse_args()
    run(args.work, args.output)
