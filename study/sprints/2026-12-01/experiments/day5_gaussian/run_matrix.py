"""Run the D40 Gaussian matrix serially under the Fly2Twin GPU lock."""

import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
WORK = REPO.parent / "fly2twin_work"
SPRINT = WORK / "sprint_20261201"
LOCK = WORK / "environment/continuation/gpu.lock"
CUDA_SECONDS = 60 * 60
SPRINT_BYTES = 12 * 2**30
FREE_FLOOR_MIB = 6293
RESERVE_FRACTION = 0.20


def read(path):
    return json.loads(path.read_text())


def append(path, record):
    with path.open("a") as stream:
        print(json.dumps(record, allow_nan=False), file=stream)


def gpu_status():
    query = "uuid,driver_version,memory.free,temperature.gpu,utilization.gpu"
    raw = subprocess.check_output(["nvidia-smi", "-i", "0", f"--query-gpu={query}",
                                   "--format=csv,noheader,nounits"], text=True, timeout=10)
    device, driver, free, temp, utilization = next(csv.reader([raw.strip()], skipinitialspace=True))
    return dict(uuid=device, driver=driver, free_mib=int(free), temperature_c=int(temp),
                utilization_pct=int(utilization))


def sprint_bytes():
    return int(subprocess.check_output(["du", "-sB1", SPRINT], text=True).split()[0])


def run_stage(root, arm, stage):
    directory = root / arm
    directory.mkdir(exist_ok=True)
    done = directory / f"{stage}-resource.json"
    if done.is_file():
        record = read(done)
        if record["exit_code"] == 0 and record["failure"] is None:
            return
        raise RuntimeError(f"Failed stage already recorded at {done}; preserve this run and assign a fresh ID")
    budget_used = sum(read(record)["wall_seconds"]
                      for run in SPRINT.glob("d5_gaussian*") for record in run.glob("*/*-resource.json"))
    argv = [sys.executable, str(HERE / "run_arm.py"), stage, str(directory), str(SPRINT / "d4_d40/prepared"),
            str(SPRINT / "d5_fusion_d40"), str(root / "geometry")]
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        deadline = time.monotonic() + 30
        while True:
            first = gpu_status()
            append(root / "gpu-gates.jsonl", dict(arm=arm, stage=stage, gpu=first, unix=time.time()))
            if first["free_mib"] >= FREE_FLOOR_MIB and first["temperature_c"] <= 78 and first["utilization_pct"] <= 20:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f"GPU start gate failed: {first}")
            time.sleep(1)
        reserve = math.ceil(first["free_mib"] * RESERVE_FRACTION)
        if budget_used >= CUDA_SECONDS or sprint_bytes() >= SPRINT_BYTES:
            raise RuntimeError("Day 5 GPU time or sprint storage budget exhausted")
        print(f"{arm} {stage}: {first['free_mib']} MiB free", flush=True)
        low, hot = first["free_mib"], first["temperature_c"]
        failure, samples = None, 0
        with (directory / f"{stage}.log").open("x") as logs:
            start = time.monotonic()
            proc = subprocess.Popen(["/usr/bin/time", "-v", "-o", str(directory / f"{stage}.time"), *argv],
                                    stdout=logs, stderr=subprocess.STDOUT, cwd=REPO, start_new_session=True)
            try:
                while proc.poll() is None:
                    sample = gpu_status()
                    samples += 1
                    elapsed = time.monotonic() - start
                    append(directory / f"{stage}-gpu.jsonl", dict(seconds=elapsed, **sample))
                    low, hot = min(low, sample["free_mib"]), max(hot, sample["temperature_c"])
                    if low < reserve:
                        failure = f"Device free memory fell below {reserve} MiB reserved"
                    elif hot > 78:
                        failure = "GPU exceeded 78 Celsius"
                    elif elapsed + budget_used >= CUDA_SECONDS:
                        failure = "Day 5 GPU time budget exhausted"
                    elif samples % 10 == 1 and sprint_bytes() >= SPRINT_BYTES:
                        failure = "Sprint disk budget exhausted"
                    if failure:
                        break
                    try:
                        proc.wait(timeout=.4)
                    except subprocess.TimeoutExpired:
                        pass
            except Exception as exc:
                failure = f"Resource monitor failed: {exc}"
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                wall = time.monotonic() - start
                done.write_text(json.dumps(dict(arm=arm, operation=stage, argv=argv,
                    budget_seconds=CUDA_SECONDS, sprint_budget_bytes=SPRINT_BYTES, wall_seconds=wall,
                    exit_code=proc.returncode, failure=failure, first=first,
                    reserve_mib=reserve, minimum_free_mib=low, maximum_temperature_c=hot,
                    device_used_delta_mib=first["free_mib"] - low, samples=samples), indent=2) + "\n")
        if proc.returncode or failure:
            raise RuntimeError(f"{arm} {stage} failed; see {directory}")
        print(f"{arm} {stage} complete in {wall:.2f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--arm", action="append", dest="arms")
    args = parser.parse_args()
    choices = read(HERE / "matrix.json")["arms"]
    if not args.run.is_absolute() or args.run.parent != SPRINT or not args.run.name.startswith("d5_gaussian"):
        parser.error("Use a named absolute run under the shared sprint directory")
    if not (args.run / "geometry/fixed-laser-depth.npz").is_file():
        parser.error("Prepare the frozen laser comparison domain before entering the GPU queue")
    for arm in (args.arms or choices):
        if arm not in choices:
            parser.error(f"Unregistered Gaussian arm: {arm}")
        for stage in ("train", "reopen"):
            run_stage(args.run, arm, stage)
