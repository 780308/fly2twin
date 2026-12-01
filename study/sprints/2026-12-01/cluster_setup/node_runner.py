#!/usr/bin/env python3
"""Execute a staged E00 task in an isolated, detached node process."""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from datetime import datetime, timezone


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def write_atomic(path, content):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(content)
    temporary.replace(path)


def write_json(path, value):
    write_atomic(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def process_stat(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        return {"state": fields[0], "session": int(fields[3]), "start_ticks": int(fields[19])}
    except OSError:
        return None


def live_state(record, normal):
    pid = record["pid"]
    observed = process_stat(pid)
    if observed and observed["state"] != "Z" and record.get("start_ticks", observed["start_ticks"]) == observed["start_ticks"]:
        return normal
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit() and int(entry.name) != pid:
            member = process_stat(entry.name)
            if member and member["state"] != "Z" and member["session"] == pid:
                return "ORPHANED_ACTIVE"
    return "LOST"


def status(attempt):
    state_file = attempt / "result" / "status.json"
    if state_file.exists():
        state = json.loads(state_file.read_text())
        if state["state"] == "RUNNING":
            state["state"] = live_state(state, "RUNNING")
        return state
    launch_file = attempt / "launch.json"
    if launch_file.exists():
        record = json.loads(launch_file.read_text())
        return {**record, "state": live_state(record, "STARTING")}
    return {"state": "STAGED"}


def launch(attempt):
    with (attempt / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        observed = status(attempt)
        if observed["state"] != "STAGED":
            return observed
        result = attempt / "result"
        result.mkdir(exist_ok=True)
        with (result / "supervisor.log").open("ab") as log:
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "run", str(attempt)],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
        started = {"pid": process.pid, "launched_at": utc_now()}
        observed = process_stat(process.pid)
        if observed:
            started["start_ticks"] = observed["start_ticks"]
        write_json(attempt / "launch.json", started)
        return {**started, "state": "STARTING"}


def query_gpu(index):
    fields = "uuid,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,driver_version,power.draw"
    completed = subprocess.run(
        ["nvidia-smi", "-i", str(index), f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=10,
    )
    row = next(csv.reader(io.StringIO(completed.stdout), skipinitialspace=True))
    gpu = dict(zip(fields.split(","), row, strict=True))
    for key in ("memory.total", "memory.used", "memory.free", "utilization.gpu", "temperature.gpu"):
        gpu[key] = int(gpu[key])
    return gpu


def compute_users(uuid):
    completed = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=10,
    )
    return [
        {"pid": int(pid), "process_name": name, "memory_mib": memory}
        for device, pid, name, memory in csv.reader(io.StringIO(completed.stdout), skipinitialspace=True)
        if device == uuid
    ]


class AdmissionError(Exception):
    pass


def acquire_lock(stack, path, existing=False):
    lock = stack.enter_context(path.open("r+b" if existing else "a"))
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise AdmissionError(f"lock busy: {path}") from error
    return lock.fileno()


def check_input_manifests(task, attempt):
    for filename, identity in (("input.manifest", "input_manifest_sha256"),
                               ("weights.manifest", "weights_manifest_sha256")):
        expected = task[identity]
        if expected is None:
            continue
        manifest = attempt / filename
        if file_digest(manifest) != expected:
            raise AdmissionError(f"manifest checksum differs for {filename}")
        if not manifest.stat().st_size:
            continue
        result = subprocess.run(
            ["sha256sum", "--strict", "-c", str(manifest)],
            cwd=task["checkout"] or attempt,
            check=False, capture_output=True, text=True,
        )
        if result.returncode:
            raise AdmissionError(f"{filename} failed SHA-256 verification: {result.stdout.strip()} {result.stderr.strip()}")


def admit(task, attempt, result, stack, state):
    minimum_free = task["minimum_storage_mib"]
    free_disk = shutil.disk_usage(result).free // (1024 * 1024)
    state["disk_free_mib"] = free_disk
    if free_disk < minimum_free:
        raise AdmissionError(f"disk free {free_disk} MiB; requires {minimum_free} MiB")
    memory = next(line for line in Path("/proc/meminfo").read_text().splitlines()
                  if line.startswith("MemAvailable:"))
    free_ram = int(memory.split()[1]) // 1024
    state["ram_available_mib"] = free_ram
    if free_ram < task["minimum_ram_mib"]:
        raise AdmissionError(f"RAM available {free_ram} MiB; requires {task['minimum_ram_mib']} MiB")
    if task["checkout"]:
        head = subprocess.check_output(
            ["git", "-C", task["checkout"], "rev-parse", "HEAD"], text=True, timeout=10,
        ).strip()
        if head != task["git_sha"]:
            raise AdmissionError(f"checkout HEAD {head}; requires {task['git_sha']}")
        dirty = subprocess.run(
            ["git", "-C", task["checkout"], "diff", "--quiet", "HEAD", "--"], check=False, timeout=10,
        )
        if dirty.returncode:
            raise AdmissionError("checkout has tracked changes or git diff failed")
    for name, expected in task["staged_sha256"].items():
        observed = file_digest(attempt / name)
        if observed != expected:
            raise AdmissionError(f"staged checksum differs for {name}")
    check_input_manifests(task, attempt)
    index = task["gpu_index"]
    if index is None:
        return None, ()
    locks = attempt.parents[2] / "locks"
    locks.mkdir(exist_ok=True)
    lease = []
    project_lock = task.get("project_gpu_lock")
    if project_lock:
        lease.append(acquire_lock(stack, Path(project_lock), existing=True))
    gpu = query_gpu(index)
    lease.extend((acquire_lock(stack, locks / f'{gpu["uuid"]}.lock'),
                  acquire_lock(stack, locks / "node-gpu-slot.lock")))
    gpu = query_gpu(index)
    gpu.update({"compute_processes": compute_users(gpu["uuid"]), "index": index})
    state["gpu_preflight"] = gpu
    reserve = math.ceil(task["estimated_peak_mib"] / 0.8)
    if gpu["memory.free"] < reserve:
        raise AdmissionError(f"GPU free {gpu['memory.free']} MiB; estimated peak with 20% free headroom requires {reserve} MiB")
    if gpu["compute_processes"] and not task["allow_shared_gpu"]:
        raise AdmissionError("GPU has active compute processes")
    if gpu["utilization.gpu"] > 20 or gpu["temperature.gpu"] > 78:
        raise AdmissionError("GPU exceeds 20 percent utilization or 78 degrees Celsius")
    return gpu, tuple(lease)


def execute(task, attempt, result, gpu, lease):
    env = {
        **os.environ,
        "E00_TASK_DIR": str(attempt),
        "E00_ARTIFACT_DIR": str(result / "artifacts"),
        "E00_GIT_SHA": task["git_sha"],
        "CUDA_VISIBLE_DEVICES": gpu["uuid"] if gpu else "",
    }
    timings = []
    with (result / "stdout.log").open("wb") as stdout, (result / "stderr.log").open("wb") as stderr:
        process = subprocess.Popen(
            ["bash", str(attempt / "command.sh")],
            cwd=task["checkout"] or attempt,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            pass_fds=lease,
        )
        while True:
            if gpu:
                try:
                    timings.append({"time": utc_now(), **query_gpu(gpu["index"])})
                except (ValueError, subprocess.SubprocessError) as error:
                    timings.append({"time": utc_now(), "error": str(error)})
            try:
                exit_code = process.wait(timeout=0.5 if gpu else None)
                break
            except subprocess.TimeoutExpired:
                pass
    if gpu:
        write_json(result / "gpu_samples.json", timings)
    return exit_code if exit_code >= 0 else 128 - exit_code


def artifact_manifest(result):
    artifacts = result / "artifacts"
    records = []
    for path in sorted(artifacts.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"artifact is a symlink: {path.relative_to(result)}")
        if path.is_dir():
            continue
        name = path.relative_to(result).as_posix()
        if not path.is_file() or "\n" in name or "\r" in name or "\\" in name:
            raise ValueError(f"unsupported artifact file: {name!r}")
        records.append((file_digest(path), name))
    write_atomic(result / "artifacts.sha256", "".join(f"{digest}  {name}\n" for digest, name in records))
    return len(records)


def run(attempt):
    result = attempt / "result"
    (result / "artifacts").mkdir()
    started = time.monotonic()
    state = {
        "state": "RUNNING", "hostname": socket.getfqdn(), "pid": os.getpid(),
        "started_at": utc_now(), "start_ticks": process_stat(os.getpid())["start_ticks"],
    }
    write_json(result / "status.json", state)
    exit_code = 70
    try:
        task = json.loads((attempt / "task.json").read_text())
        state.update({
            "task_id": task["task_id"], "attempt": task["attempt"], "git_sha": task["git_sha"],
            "task_sha256": file_digest(attempt / "task.json"),
        })
        shutil.copyfile(attempt / "task.json", result / "task.json")
        with ExitStack() as stack:
            gpu, lease = admit(task, attempt, result, stack, state)
            write_json(result / "status.json", state)
            exit_code = execute(task, attempt, result, gpu, lease)
    except AdmissionError as error:
        exit_code = 75
        state["error"] = str(error)
    except Exception as error:
        state["error"] = f"{type(error).__name__}: {error}"
    try:
        state["artifact_count"] = artifact_manifest(result)
        state["manifest_sha256"] = file_digest(result / "artifacts.sha256")
    except (OSError, ValueError) as error:
        exit_code = 70
        state["artifact_error"] = str(error)
    write_atomic(result / "exit_code", f"{exit_code}\n")
    state.update({
        "state": "SUCCESS" if exit_code == 0 else "FAILED", "exit_code": exit_code,
        "finished_at": utc_now(), "elapsed_seconds": round(time.monotonic() - started, 3),
    })
    write_json(result / "status.json", state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["launch", "run", "status", "logs"])
    parser.add_argument("attempt", type=Path)
    parser.add_argument("--lines", type=int, default=20)
    args = parser.parse_args()
    attempt = args.attempt.resolve()
    if args.action == "launch":
        print(json.dumps(launch(attempt)))
    elif args.action == "run":
        run(attempt)
    elif args.action == "status":
        print(json.dumps(status(attempt)))
    else:
        for name in ("supervisor.log", "stdout.log", "stderr.log"):
            path = attempt / "result" / name
            if path.is_file():
                print(f"--- {name} ---", flush=True)
                subprocess.run(["tail", "-n", str(args.lines), str(path)], check=True)


if __name__ == "__main__":
    main()
