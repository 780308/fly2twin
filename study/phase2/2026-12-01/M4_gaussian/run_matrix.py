"""Freeze one M3 candidate and run the six registered Truck D experiments serially."""

import argparse
from contextlib import nullcontext
import fcntl
from importlib import import_module
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from recon.io.common import digest, dump, load_json


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
WORK = REPO.parent / "fly2twin_work"
PHASE = WORK / "phase2_20261201"
PREPARED = WORK / "data/prepared/D"
GPU = import_module("study.sprints.2026-12-01.experiments.day5_gaussian.run_matrix")
CASES = tuple((arm, seed) for seed in (42, 43) for arm in ("G0", "G1", "G2"))


def freeze(root, baseline, reference):
    base_report = load_json(baseline / "report.json")
    production = dict(confidence_quantile=.5, edge_rel=.03, min_support=2, support_log_ratio=.03,
                      base_voxel_work=.02, scale_mode="shared", revisit=False)
    params = base_report.get("fusion_parameters", production)
    if (params["min_support"] != 2 or base_report["training_depth_slots"] != 220
            or base_report["evaluation_rgb_in_depth"] or base_report["resolution"] not in ([392, 224], [518, 294])):
        raise ValueError("The candidate must be a complete D220 support-2 fusion on a registered grid")
    depth = Path(base_report["depth_source"])
    if "fusion_parameters" not in base_report and baseline != WORK / "truck/D/fuse/vggt-1b":
        raise ValueError("The production defaults require the archived D baseline identity")
    support3 = root / "support3"
    command = [sys.executable, "-u", str(REPO / "scripts/truck/depth_fuse.py"), "--input", str(PREPARED),
               "--depth", str(depth), "--output", str(support3), "--cap", "300000", "--study-diagnostics",
               "--scale-mode", params["scale_mode"], "--confidence-quantile", str(params["confidence_quantile"]),
               "--support-log-ratio", str(params["support_log_ratio"]), "--voxel-size", str(params["base_voxel_work"]),
               "--min-support", "3"]
    if params["revisit"]:
        command.append("--revisit")
    with (root / "support3.log").open("x") as log:
        print(command, file=log, flush=True)
        subprocess.run(["/usr/bin/time", "-v", "-o", str(root / "support3.time"), *command],
                       cwd=REPO, check=True, stdout=log, stderr=subprocess.STDOUT)
    strict = load_json(support3 / "report.json")
    if strict["fusion_parameters"] != dict(params, min_support=3):
        raise ValueError("Strict fusion changed an additional control")
    for key in ("input_identity", "window_prediction_sha256", "train_frame_ids", "evaluation_frame_ids", "resolution"):
        if strict[key] != base_report[key]:
            raise ValueError(f"Strict fusion changed its frozen input {key}")
    for name in ("scales.npz", "cache/frames.npz", "cache/depth_m.npy", "cache/good.npy"):
        if digest(baseline / name) != digest(support3 / name):
            raise ValueError(f"Strict fusion changed the common scale or training prior: {name}")
    for path, report in ((baseline, base_report), (support3, strict)):
        if path == WORK / "truck/D/fuse/vggt-1b":
            expected = load_json(WORK / "truck/runs/D-vggt-15000/train/identity.json")["initial_sha256"]
        else:
            expected = report["initial_sha256"]
        if digest(path / "initial.npz") != expected or report["points"] < 40000:
            raise ValueError(f"Invalid Gaussian initialization: {path}")
    laser = load_json(reference / "geometry.json")
    if laser["resolution"] != [640, 357] or laser["cameras_sha256"] != digest(PREPARED / "cameras.npz"):
        raise ValueError("The fixed laser reference differs from the training cameras")

    files = [HERE / "run_arm.py", HERE / "run_matrix.py", REPO / "recon/gaussian/train.py",
             REPO / "recon/gaussian/strategy.py", REPO / "recon/gaussian/render.py", REPO / "recon/gaussian/schedule.py",
             REPO / "scripts/truck/appearance.py", REPO / "scripts/truck/depth_fuse.py", REPO / "scripts/truck/walkthrough.py",
             depth / "windows.json", reference / "geometry.json", reference / "fixed-laser-depth.npz"]
    files.extend(PREPARED / name for name in ("manifest.json", "selection.json", "cameras.npz", "frame_map.csv"))
    files.extend(path / name for path in (baseline, support3) for name in ("initial.npz", "report.json", "scale.json",
                  "scales.npz", "cache/frames.npz", "cache/depth_m.npy", "cache/good.npy"))
    dump(root / "frozen.json", dict(git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
         baseline=str(baseline), support3=str(support3), candidate=baseline.name, prepared=str(PREPARED),
         reference=str(reference), initial_cap=40000, width=640, depth_resolution=base_report["resolution"], seeds=[42, 43],
         optimizer_updates=15000, initial_sampling_seed=42, train_ids=base_report["train_frame_ids"],
         dev_ids=base_report["evaluation_frame_ids"], variant_arms={"G0": {"depth_lambda": .1, "min_support": 2},
         "G1": {"depth_lambda": 0., "min_support": 2}, "G2": {"depth_lambda": .1, "min_support": 3}},
         files={str(path): digest(path) for path in files}))


def wait_for_gpu(root, run, stage):
    while True:
        status = GPU.gpu_status()
        GPU.append(root / "gpu-admission.jsonl", dict(run=run.name, stage=stage, unix=time.time(), **status))
        if status["free_mib"] >= GPU.FREE_FLOOR_MIB and status["temperature_c"] <= 78 and status["utilization_pct"] <= 20:
            return status
        print(f"{run.name} {stage} awaiting GPU admission: {status}", flush=True)
        time.sleep(10)


def run_stage(root, run, stage, argv, gpu):
    result_path = run / f"{stage}-resource.json"
    if result_path.is_file():
        receipt = load_json(result_path)
        if receipt["exit_code"] == 0 and receipt["failure"] is None:
            return
        raise RuntimeError(f"A prior attempt failed: {result_path}")
    with (GPU.LOCK.open("a") if gpu else nullcontext()) as lock:
        initial = None
        if gpu:
            fcntl.flock(lock, fcntl.LOCK_EX)
            initial = wait_for_gpu(root, run, stage)
        reserve = math.ceil(initial["free_mib"] * GPU.RESERVE_FRACTION) if initial else None
        minimum, max_temp = (initial["free_mib"], initial["temperature_c"]) if initial else (None, None)
        print(f"{run.name} {stage} started, GPU admission {initial}", flush=True)
        start = time.monotonic()
        failure = None
        with (run / f"{stage}.log").open("x") as log:
            proc = subprocess.Popen(["/usr/bin/time", "-v", "-o", str(run / f"{stage}.time"), *argv],
                                    stdout=log, stderr=subprocess.STDOUT, cwd=REPO, start_new_session=True)
            try:
                if not gpu:
                    proc.wait()
                while proc.poll() is None:
                    status = GPU.gpu_status()
                    GPU.append(run / f"{stage}-gpu.jsonl", dict(seconds=time.monotonic()-start, **status))
                    minimum = min(minimum, status["free_mib"])
                    max_temp = max(max_temp, status["temperature_c"])
                    if minimum < reserve or max_temp > 78:
                        failure = f"GPU reserve/temperature limit: {minimum} MiB free, {max_temp} C"
                        break
                    try:
                        proc.wait(timeout=.4)
                    except subprocess.TimeoutExpired:
                        continue
            except BaseException as exc:
                failure = f"{type(exc).__name__}: {exc}"
            finally:
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=.1)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
        wall = time.monotonic() - start
        dump(result_path, dict(run=run.name, stage=stage, argv=argv, exit_code=proc.returncode, failure=failure,
             wall_seconds=wall, gpu_admission=initial, reserve_mib=reserve,
             minimum_free_mib=minimum, maximum_temperature_c=max_temp))
        if proc.returncode != 0 or failure:
            raise RuntimeError(f"{run.name} {stage} failed: {failure}; see {run / (stage + '.log')}")
        print(f"{run.name} {stage} complete in {wall:.2f} seconds", flush=True)


def execute(root):
    matrix = load_json(root / "frozen.json")
    for path, recorded in matrix["files"].items():
        if digest(Path(path)) != recorded:
            raise ValueError(f"Registered input or implementation changed: {path}")
    for arm, seed in CASES:
        run = root / f"{arm}-seed{seed}"
        run.mkdir(exist_ok=True)
        for stage in ("train", "export", "checkpoint", "reopen"):
            argv = [sys.executable, "-u", str(HERE / "run_arm.py"), stage, str(run), arm, str(seed)]
            run_stage(root, run, stage, argv, gpu=stage != "export")
        video = [sys.executable, "-u", "-m", "scripts.truck.walkthrough", str(run),
                 "--width", "640", "--fps", "24", "--seconds", "30"]
        run_stage(root, run, "video", video, gpu=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if root.parent != PHASE or not root.name.startswith("m4_"):
        parser.error("Use an isolated m4_ run directory under fly2twin_work/phase2_20261201")
    if not (root / "frozen.json").is_file():
        root.mkdir(exist_ok=True)
        if args.baseline is None or args.reference is None:
            parser.error("A new M4 matrix needs --baseline and --reference")
        freeze(root, args.baseline.resolve(strict=True), args.reference.resolve(strict=True))
    if not args.prepare_only:
        execute(root)
