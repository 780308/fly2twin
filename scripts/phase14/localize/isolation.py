"""Execute a worker with unnamed data streams and a read-only software allowlist."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from scripts.phase12.runtime import now, read, sha, write

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PHASE13 = REPO / "scripts/phase13"
WEIGHT_NAME = "alexnet-owt-7be5be79.pth"
THREAD_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
}


def checkpoint():
    cfg = read(REPO / "scripts/phase12/server.json")
    home = Path(os.environ.get("TORCH_HOME", REPO / cfg["torch_home"]))
    return (home / "hub/checkpoints" / WEIGHT_NAME).resolve(strict=True)


def worker_command(kind, info_fd, weight):
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        raise RuntimeError("bubblewrap is required for isolated localization")
    executable = Path(sys.executable).resolve(strict=True)
    prefix = Path(sys.base_prefix).resolve(strict=True)
    if not executable.is_relative_to(prefix):
        raise RuntimeError("Use a self-contained CPU Python environment for localization")
    entry = {"rank": PHASE13 / "blind.py", "pnp": HERE / "pnp.py"}[kind]
    mounts = {"/usr": "/usr", str(prefix): "/opt/python", str(entry): "/app/worker.py"}
    if weight:
        mounts[str(weight)] = "/model/hub/checkpoints/" + WEIGHT_NAME
    command = [
        bwrap, "--unshare-all", "--as-pid-1", "--new-session", "--die-with-parent",
        "--clearenv", "--info-fd", str(info_fd), "--dev", "/dev", "--proc", "/proc",
        "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64", "--chdir", "/app",
    ]
    for source, destination in mounts.items():
        command.extend(("--ro-bind", source, destination))
    environment = {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8", **THREAD_ENV}
    if weight:
        environment["TORCH_HOME"] = "/model"
    for key, value in environment.items():
        command.extend(("--setenv", key, value))
    command.extend(("/opt/python/" + str(executable.relative_to(prefix)), "-B", "-I", "/app/worker.py"))
    return command, mounts, environment


def run_worker(kind, out, source, reply, audit, *, weight=None):
    source.flush()
    source.seek(0)
    with tempfile.TemporaryFile(dir=out) as info, (out / f"{kind}.stderr.log").open("xb") as stderr:
        command, mounts, environment = worker_command(kind, info.fileno(), weight)
        for protected in audit["inputs"].values():
            if any(Path(protected).is_relative_to(Path(root)) for root in mounts):
                raise ValueError(f"Input is inside a worker software mount: {protected}")
        stage = {
            "command": command, "mounts_read_only": mounts, "environment": environment,
            "start_utc": now(), "input_bytes": os.fstat(source.fileno()).st_size,
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "worker_sha256": sha(PHASE13 / "blind.py" if kind == "rank" else HERE / "pnp.py"),
        }
        if weight:
            stage["weight_sha256"] = sha(weight)
        audit["workers"][kind] = stage
        start = time.monotonic()
        with subprocess.Popen(command, stdin=source, stdout=reply, stderr=stderr,
                              close_fds=True, pass_fds=(info.fileno(),)) as child:
            stage["supervisor_pid"] = child.pid
            write(out / "audit.json", audit)
            stage["returncode"] = child.wait()
        info.seek(0)
        info_bytes = info.read()
        stage["sandbox"] = json.loads(info_bytes) if info_bytes else None
        stage.update(end_utc=now(), elapsed_s=time.monotonic() - start,
                     output_bytes=os.fstat(reply.fileno()).st_size)
        write(out / "audit.json", audit)
        if stage["returncode"] != 0 or not stage["sandbox"]:
            raise RuntimeError(f"Isolated {kind} worker failed. See {out / (kind + '.stderr.log')}")
    reply.seek(0)
