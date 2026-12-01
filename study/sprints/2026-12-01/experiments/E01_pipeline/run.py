"""Run the registered E01 Truck micro-pipeline once in a new work directory."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time

import numpy as np


REPO = Path(__file__).resolve().parents[5]
WORK = REPO.parent / "fly2twin_work"
SPRINT = WORK / "sprint_20261201"
SOURCE = WORK / "data/prepared/D"
WEIGHTS = WORK / "models/vggt-1b-860abec/model.safetensors"
VGGT = WORK / "environment/truck/depth/vggt-original-a288dd0"
LOCK = WORK / "environment/continuation/gpu.lock"
GPU_LIMIT_SECONDS = 30 * 60
BYTE_LIMIT = 4 * 2**30
EXPECTED_TRAIN = [*range(1, 8), *range(9, 16), 17, 18]
EXPECTED_DEV = [8, 16]


def read(path):
    return json.loads(path.read_text())


def write(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bytes_written(run):
    return sum(path.stat().st_size for path in run.rglob("*") if not path.is_symlink() and path.is_file())


def prepare(run):
    prepared = run / "prepared"
    prepared.mkdir()
    manifest = read(SOURCE / "manifest.json")
    frozen = read(SOURCE / "selection.json")
    train = frozen["train_frame_ids"][:16]
    dev = [fid for fid in frozen["holdout_frame_ids"] if min(train) <= fid <= max(train)]
    if train != EXPECTED_TRAIN or dev != EXPECTED_DEV:
        raise ValueError("The first D training window or inherited development holdout changed")
    ids = sorted(train + dev)
    frames = [frame for frame in manifest["frames"] if frame["frame_id"] in ids]
    for frame in frames:
        frame["path"] = str((SOURCE / frame["path"]).resolve(strict=True))
    if [frame["frame_id"] for frame in frames] != ids:
        raise ValueError("The manifest does not contain the ordered E01 selection")
    write(prepared / "manifest.json", dict(manifest, frames=frames))
    write(prepared / "selection.json", dict(
        train_indices=[ids.index(i) for i in train], test_indices=[ids.index(i) for i in dev],
        train_frame_ids=train, test_frame_ids=dev, holdout_frame_ids=dev,
        interpolation_frame_ids=[], purpose=frozen["purpose"]))
    with np.load(SOURCE / "cameras.npz", allow_pickle=False) as cameras:
        rows = np.flatnonzero(np.isin(cameras["frame_ids"], ids))
        np.testing.assert_array_equal(cameras["frame_ids"][rows], ids)
        arrays = {key: cameras[key][rows] for key in
                  ("frame_ids", "K", "c2w", "source_c2w", "timestamp_ns")}
        arrays.update({key: cameras[key] for key in ("resolution", "points", "colors", "source_point_ids")})
        np.savez(prepared / "cameras.npz", **arrays)
    config = dict(protocol="drone", manifest=str(prepared / "manifest.json"),
                  cameras=str(prepared / "cameras.npz"), selection=str(prepared / "selection.json"),
                  output=str(run / "intake"), pose=dict(provider="external", units="arbitrary", refine="none"),
                  keyframes=dict(enabled=False))
    write(run / "intake.json", config)
    status = subprocess.check_output(["git", "status", "--short"], cwd=REPO, text=True)
    write(run / "identity.json", dict(
        run_id=run.name, git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        git_status=status.splitlines(), worktree=str(REPO), source=str(SOURCE),
        inputs={str(path): sha(path) for path in [*(SOURCE / name for name in
                 ("manifest.json", "selection.json", "cameras.npz", "source_to_work.json")),
                 *(prepared / name for name in ("manifest.json", "selection.json", "cameras.npz")),
                 run / "intake.json"]},
        image_fingerprints=[dict(frame_id=frame["frame_id"], role="train" if frame["frame_id"] in train else "dev",
                                 path=frame["path"], sha256=sha(Path(frame["path"]))) for frame in frames],
        source_cameras="incremental COLMAP D, SfM saw all 251 RGBs; this run imports cameras by exact frame ID",
        source_sparse_points="full D SfM sparse cloud retained in intake for reference; appearance uses only fused points",
        image_access="CLI intake decodes all 18 grayscale images for validation; depth and optimizer use 16 training IDs",
        depth_width=518, depth_height=294, depth_window=[16, 12, 4], head_chunk=2,
        vggt_source=str(VGGT), vggt_weight=str(WEIGHTS), vggt_weight_sha256=sha(WEIGHTS),
        vggt_source_manifest_sha256=sha(VGGT / "_source.json"),
        vggt_python_overlay=str(VGGT.parent / "python"),
        optimizer_steps=500, optimizer_width=640, random_seed=42, seed_cap=40_000,
        budget_seconds=GPU_LIMIT_SECONDS, budget_output_bytes=BYTE_LIMIT,
        gpu_free_floor_mib=6293, gpu_free_reserve_fraction=0.20, project_gpu_lock=str(LOCK),
        python=sys.version, executable=sys.executable, runner_sha256=sha(Path(__file__))))


def gpu_status():
    raw = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=uuid,name,driver_version,memory.total,memory.used,memory.free",
                                   "--format=csv,noheader,nounits"], text=True, timeout=5)
    uuid, name, driver, total, used, free = (field.strip() for field in raw.strip().split(","))
    return dict(uuid=uuid, name=name, driver=driver, total_mib=int(total), used_mib=int(used), free_mib=int(free))


def stage(run, name, argv, gpu=False, env=None):
    info_path = run / "evidence" / f"{name}.json"
    if info_path.exists():
        record = read(info_path)
        if record["exit_code"] == 0:
            print(f"{name} already verified", flush=True)
            return
        raise RuntimeError(f"{name} failed in this run; preserve evidence and choose a new E01 run ID")
    argv = list(map(str, argv))
    print(shlex.join(argv), flush=True)
    locked = LOCK.open("a") if gpu else open(os.devnull)
    baseline = None
    with locked:
        previous = sum(read(path)["wall_seconds"] for path in info_path.parent.glob("*.json")
                       if read(path).get("gpu_requested"))
        if gpu:
            fcntl.flock(locked, fcntl.LOCK_EX | fcntl.LOCK_NB)
            baseline = gpu_status()
            stamp = time.strftime("%Y%m%dT%H%M%S")
            with (info_path.parent / "gpu-gates.jsonl").open("a") as out:
                row = dict(stage=name, utc=stamp, passed=baseline["free_mib"] >= 6293, **baseline)
                print(json.dumps(row), file=out)
            if baseline["free_mib"] < 6293:
                raise RuntimeError(f"GPU gate: {baseline['free_mib']} MiB free; need 6293 MiB")
            if previous >= GPU_LIMIT_SECONDS:
                raise RuntimeError("GPU time budget is exhausted")
        minimum_free = baseline["free_mib"] if baseline else None
        reserve = math.ceil(minimum_free * 0.20) if baseline else None
        samples = 0
        before = bytes_written(run)
        started = time.monotonic()
        issue = None
        timing = info_path.with_suffix(".time")
        with info_path.with_suffix(".log").open("x") as log:
            print(shlex.join(argv), file=log, flush=True)
            proc = subprocess.Popen(["/usr/bin/time", "-v", "-o", str(timing), *argv],
                                    stdout=log, stderr=subprocess.STDOUT, cwd=REPO, start_new_session=True, env=env)
            while proc.poll() is None:
                if gpu:
                    sample = gpu_status()["free_mib"]
                    minimum_free = min(sample, minimum_free)
                    samples += 1
                    with info_path.with_suffix(".gpu.csv").open("a") as history:
                        print(f"{time.monotonic() - started:.3f},{sample}", file=history)
                    if sample < reserve:
                        issue = f"Device free memory {sample} MiB below the reserved {reserve} MiB"
                    elif previous + time.monotonic() - started >= GPU_LIMIT_SECONDS:
                        issue = "GPU time budget exhausted"
                if bytes_written(run) > BYTE_LIMIT:
                    issue = "Output byte budget exhausted"
                if issue:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                    break
                try:
                    proc.wait(timeout=0.4)
                except subprocess.TimeoutExpired:
                    pass
        wall = time.monotonic() - started
        rss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", timing.read_text()) if timing.exists() else None
        after = bytes_written(run)
        write(info_path, dict(stage=name, command=argv, exit_code=proc.returncode, failure=issue,
                              wall_seconds=wall, peak_cpu_rss_kib=int(rss[1]) if rss else None,
                              output_bytes_delta=after-before, run_bytes_total=after, gpu_requested=gpu,
                              gpu_initial=baseline, minimum_free_mib=minimum_free, reserve_mib=reserve,
                              gpu_device_usage_delta_peak_mib=baseline["free_mib"]-minimum_free if gpu else None,
                              gpu_samples=samples))
        if proc.returncode or issue:
            raise RuntimeError(f"{name} failed; see {info_path.with_suffix('.log')}")
        print(f"{name} complete in {wall:.2f}s ({after-before:,} bytes)", flush=True)


def run_pipeline(run, action):
    here = Path(__file__).resolve().parent
    py = sys.executable
    if action == "intake":
        run.mkdir(parents=True)
        (run / "evidence").mkdir()
        stage(run, "01-freeze", [py, here / "run.py", run, "freeze"])
        stage(run, "02-intake", [py, "-m", "recon.cli", "run", "--config", run / "intake.json", "--through", "pose"])
        return
    if action == "freeze":
        prepare(run)
        return
    if not (run / "evidence/02-intake.json").is_file():
        raise ValueError("Run intake first")
    p, depth, fuse = (run / name for name in ("prepared", "depth", "geometry"))
    if action == "historical":
        stage(run, "10-historical-D", [py, here / "historical.py", run], gpu=True)
        return
    depth_env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(REPO), str(VGGT.parent / "python"), os.environ.get("PYTHONPATH", "")]))
    stage(run, "03-depth", [py, "-u", "scripts/truck/depth_vggt.py", "--input", p, "--output", depth,
                              "--source", VGGT, "--weights", WEIGHTS, "--width", 518, "--first", 16, "--new", 12,
                              "--overlap", 4, "--precision", "bf16", "--head-chunk", 2], gpu=True, env=depth_env)
    stage(run, "04-fuse", [py, "-u", "scripts/truck/depth_fuse.py", "--input", p, "--depth", depth, "--output", fuse])
    for number, op in [(5, "train"), (6, "export"), (7, "reload")]:
        stage(run, f"0{number}-{op}", [py, "-u", "-m", "scripts.truck.appearance", op, p, fuse, run,
                                      "--width", 640, "--steps", 500, "--seed-cap", 40000], gpu=True)
    stage(run, "08-video", [py, "-u", "-m", "scripts.truck.walkthrough", run,
                           "--width", 640, "--fps", 12, "--seconds", 8], gpu=True)
    stage(run, "09-teaching", [py, here / "teaching.py", run])
    stage(run, "11-showcase", [py, here / "package.py", run])
    stage(run, "12-browser", ["node", here / "browser.cjs", run, py])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("action", choices=("intake", "run", "historical", "freeze"))
    args = parser.parse_args()
    run = args.run.resolve()
    if run.parent != SPRINT or not run.name.startswith("E01"):
        parser.error(f"Use an E01-named run directory below {SPRINT}")
    run_pipeline(run, args.action)
