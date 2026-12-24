"""Give each physical-test worker only its declared software and data files."""

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from .common import digest, load, read_manifest, write_frozen


REPO = Path(__file__).resolve().parents[3]
WORK = REPO.parent / "fly2twin_work"
LEGACY = WORK / "phase13_real2sim"
CONFIG = REPO / "scripts/phase12/server.json"
PHYSICAL = Path("scripts/phase14/physical")
PYTHON_SITE = Path("lib/python3.11/site-packages")
BUILD_SOFTWARE = (
    "scripts/phase6/dynamics/model.json", "scripts/phase6/dynamics/safety.py",
    "scripts/phase8/scene/build_room.py", "scripts/phase9/engineering/projective_map.py",
    "scripts/phase9/navigation/tum_map.py", "scripts/phase9/navigation/tum_map.json",
    "scripts/phase9/navigation/package.py", "scripts/phase12/navigation_assets.py",
    "scripts/phase12/navigation.py", "study/phase2/2026-12-01/M6_navigation/build_occupancy.py",
    "recon/__init__.py", "recon/io/__init__.py", "recon/io/common.py", "recon_core/io.py",
    "recon_core/__init__.py",
)
BASE_SOFTWARE = ("scripts/phase13/physical/freeze.py", "scripts/phase13/physical/grid.py",
                 "scripts/phase13/physical/geometry.py")
REFERENCE_SOFTWARE = ("scripts/phase13/physical/reference.py", "scripts/phase13/physical/evaluate.py")


def software(kind):
    config = load(CONFIG)
    base = (REPO / config["cpu_python"]).resolve(strict=True).parents[1]
    cpu = (REPO / config["cpu_python"]).parent.parent.resolve(strict=True)
    paths = ["/app", "/opt/base/lib/python3.11/site-packages"]
    mounts = {str(base / "lib"): "/opt/base/lib", str(base / "bin/python3.11"): "/opt/base/bin/python3.11",
              "/usr/lib": "/usr/lib", "/usr/lib64": "/usr/lib64", "/etc/ld.so.cache": "/etc/ld.so.cache"}
    code = [*BASE_SOFTWARE, *(str(path.relative_to(REPO)) for path in (REPO / PHYSICAL).glob("*.py"))]
    if kind == "build":
        code.extend(BUILD_SOFTWARE)
        native = (REPO / config["native_python"]).parent.parent.resolve(strict=True) / PYTHON_SITE
        for package in ("numba", "llvmlite"):
            mounts[str(native / package)] = "/opt/native/" + package
        paths.insert(1, "/opt/native")
    if kind in ("reference", "witness-reference"):
        code.extend(REFERENCE_SOFTWARE)
    if kind in ("reference", "trace-witness"):
        mounts[str(cpu / PYTHON_SITE)] = "/opt/cpu"
        paths.insert(1, "/opt/cpu")
    if kind == "trace-witness":
        code.extend(("scripts/phase8/scene/build_room.py", "scripts/phase13/support_audit.py", "scripts/phase12/runtime.py"))
    if kind in ("build", "predict", "trace-witness"):
        mounts[str((REPO / config["usd"]).resolve(strict=True))] = "/opt/usd"
        paths.insert(1, "/opt/usd")
    if kind in ("freeze", "predict", "reference", "witness-reference", "trace-witness"):
        shapely = LEGACY / "physical/run_001/site"
        if os.environ.get("PHASE14_PHYSICAL_SHAPELY"):
            shapely = Path(os.environ["PHASE14_PHYSICAL_SHAPELY"]).resolve(strict=True)
        for name in ("shapely", "shapely.libs", "shapely-2.1.2.dist-info"):
            mounts[str(shapely / name)] = "/opt/geometry/" + name
        paths.insert(1, "/opt/geometry")
    checksums = {}
    for name in code:
        source = REPO / name
        mounts[str(source)] = "/app/" + name
        checksums[name] = digest(source)
    return mounts, paths, checksums


def add(mounts, path, destination):
    path = path.absolute()
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected an immutable file input: {path}")
    if destination in mounts.values():
        raise ValueError(f"Repeated isolated input target: {destination}")
    mounts[str(path)] = destination


def committed_protocol(path, commit):
    actual = subprocess.check_output(["git", "show", f"{commit}:study/phase14/protocol.md"], cwd=REPO)
    if path.read_bytes() != actual:
        raise ValueError("Candidate rules must have the same bytes as the committed study/phase14/protocol.md")
    return subprocess.check_output(["git", "rev-parse", f"{commit}^{{commit}}"], cwd=REPO, text=True).strip()


def calibration_inputs(mounts, run, staging):
    raw = Path(load(run / "run.json")["raw"]).resolve(strict=True)
    with (run / "survey/frames.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with np.load(run / "survey/survey.npz", allow_pickle=False) as arrays:
        train = arrays["train"]
        if train.dtype == bool:
            train = np.flatnonzero(train)
        if len(train) < 3:
            raise ValueError("Need three disjoint published calibration cameras")
        selected = train[np.linspace(0, len(train) - 1, 3, dtype=int)]
        p = staging / "survey.npz"
        np.savez_compressed(p, K=arrays["K"], depth_c2w=arrays["depth_c2w"][selected], train=np.arange(3))
    originals = []
    p = staging / "frames.csv"
    with p.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["depth"])
        for index in selected:
            depth = rows[index]["depth"]
            image = (raw / depth).resolve(strict=True)
            if not image.is_relative_to(raw):
                raise ValueError("Published calibration depth path escaped its input root")
            writer.writerow([depth])
            add(mounts, image, f"/published-depth/{depth}")
            originals.append({"construction_row": int(index), "depth": depth, "sha256": digest(image)})
    write_frozen(staging / "run.json", {"raw": "/published-depth"})
    write_frozen(staging / "source.json", {"run": str(run), "frames": originals})
    for name in ("run.json", "source.json", "frames.csv", "survey.npz"):
        folder = "/calibration" if name.endswith("json") else "/calibration/survey"
        add(mounts, staging / name, f"{folder}/{name}")


def inputs(args, out):
    kind = args.action
    mounts = {}
    argv = []
    if kind == "build":
        manifest, _, _ = read_manifest(args.manifest)
        add(mounts, args.manifest, "/inputs/manifest.json")
        for row in manifest["frames"]:
            for role in ("depth", "rgb"):
                name = row[role]
                add(mounts, args.manifest.parent / name, "/inputs/" + name)
        for name in ("survey.npz", "protocol.json", "registered_rgbd_tsdf.ply"):
            add(mounts, args.survey / name, "/survey/" + name)
        argv = ["--manifest", "/inputs/manifest.json", "--survey", "/survey", "--arm", args.arm]
    elif kind == "freeze":
        commit = committed_protocol(args.protocol, args.protocol_commit)
        add(mounts, args.map, "/legacy/observed.npz")
        add(mounts, args.legacy_paths, "/legacy/paths.json")
        add(mounts, args.protocol, "/protocol.md")
        argv = ["--map", "/legacy/observed.npz", "--legacy-paths", "/legacy/paths.json", "--protocol",
                "/protocol.md", "--protocol-commit", commit]
    elif kind == "predict":
        add(mounts, args.paths, "/paths.json")
        for name in ("build.json", "map/observed_free_map.npz", "measured_collision.usdc"):
            add(mounts, args.asset / name, "/asset/" + name)
        argv = ["--paths", "/paths.json", "--asset", "/asset", "--split", args.split]
    elif kind == "reference":
        for arg in ("candidates", "obj", "world", "basis"):
            destination = "/reference/" + arg
            add(mounts, getattr(args, arg), destination)
            argv.extend(["--" + arg, destination])
        staging = out / "calibration_inputs"
        staging.mkdir()
        calibration_inputs(mounts, args.calibration_run, staging)
        argv.extend(["--calibration-run", "/calibration", "--split", args.split])
    elif kind == "score":
        for arg in ("paths", "reference", "h", "m90"):
            destination = "/join/" + arg
            add(mounts, getattr(args, arg), destination)
            argv.extend(["--" + arg, destination])
        argv.extend(["--split", args.split])
    elif kind == "witness-reference":
        for arg in ("reference", "obj", "world", "basis"):
            destination = "/reference/" + arg
            add(mounts, getattr(args, arg), destination)
            argv.extend(["--" + arg, destination])
        argv.extend(["--path-id", args.path_id])
    elif kind == "trace-witness":
        manifest, _, _ = read_manifest(args.manifest)
        for row in manifest["frames"]:
            name = row["depth"]
            add(mounts, args.manifest.parent / name, "/inputs/" + name)
        for name in ("build.json", "map/observed_free_map.npz", "strict/observed_free_map.npz", "measured_collision.usdc"):
            add(mounts, args.asset / name, "/asset/" + name)
        for arg, dest in (("witness", "/witness.json"), ("manifest", "/inputs/manifest.json"), ("tsdf", "/tsdf.ply")):
            add(mounts, getattr(args, arg), dest)
            argv.extend(["--" + arg, dest])
        argv.extend(["--asset", "/asset"])
    return mounts, argv


def run(args, *, authorization=None):
    sandbox = shutil.which("bwrap")
    tracer = shutil.which("strace")
    if not sandbox or not tracer:
        raise RuntimeError("bubblewrap and strace are required for the independent physical experiment")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    output = out / "result"
    output.mkdir()
    data_mounts, argv = inputs(args, out)
    mounts, python, code_hashes = software(args.action)
    if authorization is not None:
        from .confirmation import verify_mounts
        verify_mounts(authorization, data_mounts, code_hashes)
    environment = {"PATH": "/usr/bin", "LC_ALL": "C.UTF-8", "PYTHONPATH": ":".join(python), "HOME": "/tmp",
                   "OMP_NUM_THREADS": "3", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                   "NUMBA_NUM_THREADS": "3", "PXR_WORK_THREAD_LIMIT": "2", "CUDA_VISIBLE_DEVICES": ""}
    with tempfile.TemporaryFile(dir=out) as info, (out / "worker.log").open("xb") as log:
        command = [sandbox, "--unshare-all", "--as-pid-1", "--new-session", "--die-with-parent", "--clearenv",
                   "--info-fd", str(info.fileno()), "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                   "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--chdir", "/app"]
        for source, destination in (mounts | data_mounts).items():
            command.extend(("--ro-bind", source, destination))
        for key, value in environment.items():
            command.extend(("--setenv", key, value))
        command.extend(("--bind", str(output), "/output", "--", "/opt/base/bin/python3.11", "-B", "-S", "-u",
                        "-m", "scripts.phase14.physical", "--worker", args.action, *argv, "--out", "/output"))
        launch = ["/usr/bin/time", "-v", "-o", str(out / "resources.txt"), tracer, "-f", "-qq", "-s", "4096",
                  "-e", "trace=open,openat,openat2", "-o", str(out / "opens.log"), *command]
        audit = {"action": args.action, "command": launch, "software_read_only": mounts, "data_read_only": data_mounts,
                 "source_sha256": code_hashes, "environment": environment, "writable_host_paths": [str(output)],
                 "git_HEAD": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                 "start_utc": datetime.now(timezone.utc).isoformat()}
        if authorization is not None:
            audit["confirmation"] = authorization
        began = perf_counter()
        with subprocess.Popen(launch, stdout=log, stderr=subprocess.STDOUT, close_fds=True,
                              pass_fds=(info.fileno(),)) as process:
            audit["supervisor_pid"] = process.pid
            write_frozen(out / "launch.json", audit)
            code = process.wait()
        info.seek(0)
        record = info.read()
        audit.update(returncode=code, elapsed_s=perf_counter() - began, end_utc=datetime.now(timezone.utc).isoformat(),
                     bubblewrap=json.loads(record) if record else None)
    stage_status = "FAILED" if code else "EXECUTED"
    if args.action == "reference" and (output / "reference.json").is_file():
        stage_status = load(output / "reference.json")["status"]
    audit["stage_status"] = stage_status
    try:
        if authorization is not None and code == 0 and audit["bubblewrap"]:
            from .confirmation import confirm_outputs
            audit["confirmation_outputs"] = confirm_outputs(authorization, output)
    finally:
        write_frozen(out / "audit.json", audit)
    if code or not audit["bubblewrap"]:
        raise RuntimeError(f"{args.action} worker failed; {out / 'worker.log'}")
    print(json.dumps({"action": args.action, "status": stage_status, "output": str(output),
                      "seconds": audit["elapsed_s"]}))
