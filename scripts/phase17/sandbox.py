"""Nested CPU worker for a deploy tree without any of the server's other environments."""

from pathlib import Path
from time import perf_counter
import subprocess
import sys

from scripts.phase12.runtime import DEFAULT, REPO, read, sha, write
from scripts.phase16.deploy import namespace, ro_bind, opened_data
from scripts.phase16.gallery_sandbox import require_file, SYSTEM_OPEN


def isolated(out, entry, args, mounts):
    if entry not in ("scripts.phase17.support", "scripts.phase17.worker"):
        raise ValueError("Unexpected worker")
    out.mkdir(parents=True, exist_ok=False)
    cmd = namespace()
    for path in ("/usr", "/etc/ld.so.cache", Path(sys.prefix), Path(sys.base_prefix)):
        ro_bind(cmd, path)
    ro_bind(cmd, (REPO / read(DEFAULT)["usd"]).resolve(), "/usd")
    for name in ("scripts", "recon", "recon_core"):
        ro_bind(cmd, REPO / name, "/app/" + name)
    for name, source in mounts.items():
        if not name.startswith("/input/") or ".." in Path(name).parts:
            raise ValueError(name)
        ro_bind(cmd, require_file(source), name)
    for k, v in dict(
        HOME="/tmp",
        PATH="/usr/bin:/bin",
        LC_ALL="C.UTF-8",
        PYTHONNOUSERSITE="1",
        PYTHONPATH="/app:/usd",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="4",
        OMP_NUM_THREADS="4",
        PXR_WORK_THREAD_LIMIT="4",
        NUMEXPR_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
    ).items():
        cmd += ["--setenv", k, v]
    cmd += [
        "--bind",
        str(out),
        "/output",
        "--chdir",
        "/app",
        "--",
        "strace",
        "-f",
        "-qq",
        "-yy",
        "-z",
        "-s",
        "1024",
        "-e",
        "trace=open,openat,openat2",
        "-o",
        "/output/open.trace",
        "/usr/bin/time",
        "-v",
        "-o",
        "/output/time",
        sys.executable,
        "-B",
        "-s",
        "-m",
        entry,
        *args,
    ]
    t = perf_counter()
    with (out / "worker.log").open("xb") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
    trace = out / "open.trace"
    if set(opened_data(trace)) != set(mounts):
        raise RuntimeError(("Read set mismatch", opened_data(trace), list(mounts)))
    code = {}
    for line in trace.read_text(errors="replace").splitlines():
        m = SYSTEM_OPEN.search(line.strip())
        if m and m[1].startswith("/app/") and m[1].endswith(".py"):
            path = m[1][5:]
            code[path] = sha(REPO / path)
    if not code:
        raise RuntimeError("No worker code recorded")
    write(
        out / "reads.json",
        dict(
            seconds_in_worker=perf_counter() - t,
            opened_code_sha256=code,
            data_read_only={
                k: dict(source=str(v), sha256=sha(v)) for k, v in mounts.items()
            },
            trace_sha256=sha(trace),
        ),
    )
