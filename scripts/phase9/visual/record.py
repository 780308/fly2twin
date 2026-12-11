"""Capture one immutable experiment command, inputs, environment and outputs."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from time import perf_counter


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def query(*command):
    return subprocess.check_output(command, text=True).strip()


def now():
    return datetime.now(timezone.utc).isoformat()


def record(args):
    config = args.config.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    log = output.parent / f"{output.name}_record"
    log.mkdir(parents=True)
    versions = {}
    for package in ("numpy", "scipy", "opencv-python", "open3d", "torch", "gsplat", "torchmetrics"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    paths = sorted({*Path("scripts/phase9/visual").glob("*.*"), *Path("recon/gaussian").glob("*.py"),
                    Path("recon/io/export.py"), Path("recon/geometry/transforms.py"), Path("scripts/truck/env.sh")})
    gpu = query("nvidia-smi", "--query-gpu=timestamp,name,driver_version,memory.free,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits").split(",")
    argv = args.command[1:] if args.command[0] == "--" else args.command
    receipt = dict(run_id=output.name, source_head=query("git", "rev-parse", "HEAD"),
                   source_sha256={str(path): sha(path) for path in paths},
                   config=str(config), config_sha256=sha(config),
                   input_sha256={str(path.resolve()): sha(path) for path in args.input},
                   environment=dict(python=sys.executable, python_version=sys.version, libraries=versions,
                                    variables={key: os.environ.get(key) for key in ("PYTHONPATH", "CUDA_HOME", "CUDA_VISIBLE_DEVICES",
                                                                                   "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_HOME")}),
                   output=str(output), cwd=str(Path.cwd()), argv=argv, command=shlex.join(argv),
                   started_at_utc=now(), disk_free_bytes=shutil.disk_usage(output.parent).free,
                   gpu_before=dict(zip(("time_local", "name", "driver", "free_mib", "temperature_c", "utilization_pct"),
                                       [value.strip() for value in gpu])))
    (log / "gpu_processes_before.txt").write_text(query("nvidia-smi") + "\n")
    start = perf_counter()
    try:
        if args.min_gpu_mib and int(gpu[3]) < args.min_gpu_mib:
            raise RuntimeError(f"GPU has {gpu[3]} MiB free; needs {args.min_gpu_mib} MiB before launch")
        with (log / "run.log").open("w") as out:
            status = subprocess.run(argv, stdout=out, stderr=subprocess.STDOUT, check=False).returncode
        receipt["exit_code"] = status
    except Exception as error:
        receipt["error"] = str(error)
        receipt["exit_code"] = 1
        raise
    finally:
        receipt["finished_at_utc"] = now()
        receipt["elapsed_seconds"] = perf_counter() - start
        (log / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input", type=Path, action="append", default=[])
    parser.add_argument("--min-gpu-mib", type=int, default=0)
    parser.add_argument("output", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    sys.exit(record(parser.parse_args()))
