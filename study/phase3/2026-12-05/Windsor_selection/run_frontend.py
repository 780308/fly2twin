#!/usr/bin/env python3
"""Run Windsor B selection and the frozen COLMAP frontend in a fresh P2 directory."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import pycolmap

from recon.io.common import digest, dump, load_json

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
M7 = Path("study/phase2/2026-12-01/M7_raw_video")
PLOT_PYTHON = REPO.parent / "s20_work/method_baselines/environments/pgsr_r0/bin/python"


def utc():
    return datetime.now(timezone.utc).isoformat()


def log_run(root, stage, args, environment):
    logs = root / "logs"
    start, timer = utc(), time.monotonic()
    command = ["/usr/bin/time", "-v", "-o", str(logs / f"{stage}.time"), *map(str, args)]
    print(f"{start} {stage}", flush=True)
    with (logs / f"{stage}.stdout").open("w") as stdout, (logs / f"{stage}.stderr").open("w") as stderr:
        run = subprocess.run(command, stdout=stdout, stderr=stderr, env=environment, cwd=REPO)
    receipt = {"id": stage, "command": command, "start_utc": start, "end_utc": utc(), "wall_s": time.monotonic() - timer,
               "exit_code": run.returncode, "stdout_sha256": digest(logs / f"{stage}.stdout"),
               "stderr_sha256": digest(logs / f"{stage}.stderr")}
    dump(logs / f"{stage}.json", receipt)
    run.check_returncode()
    return receipt


def verify_sfm_compatibility(a, b):
    baseline = load_json(a / "camera/sfm.json")
    candidate = load_json(b / "camera/sfm.json")
    keys = ("input_frames", "keep_frames", "camera_model", "focal_factor", "sequential_overlap", "max_features",
            "max_image_size", "cpu_mapping", "model_only", "peak_threshold", "loop_keyframes", "loop_max_pairs",
            "pycolmap_version", "mapping", "reused_database")
    mismatch = [key for key in keys if baseline[key] != candidate[key]]
    if mismatch:
        raise ValueError(f"A/B SfM configuration mismatch: {mismatch}")
    return {key: candidate[key] for key in keys}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    a, root = args.baseline.resolve(strict=True), args.output.resolve()
    root.parent.resolve(strict=True)
    if not root.name.startswith("p2_") or root.parent.name != "phase3_20261205" or root == a:
        raise ValueError("Use a fresh phase3_20261205/p2_* output directory")
    if pycolmap.__version__ != "4.2.0" or not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise ValueError("Source scripts/truck/env.sh and use the Phase II native SfM environment")
    root.mkdir()
    (root / "logs").mkdir()
    initial = {"task_id": root.name, "start_utc": utc(), "baseline": str(a), "executable": sys.executable,
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=REPO).strip(),
               "source_sha256": {str(p.relative_to(REPO)): digest(p) for p in [*sorted(HERE.glob("*.py")),
                    HERE / "method.md", HERE.parent / "decision_protocol.md", REPO / M7 / "extract.py",
                    REPO / "recon/video/extract_frames.py", REPO / "recon/video/sfm.py", REPO / "scripts/truck/frontend_video.py"]},
               "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
               "pycolmap": pycolmap.__version__, "opencv": cv2.__version__, "numpy": np.__version__,
               "plot_executable": str(PLOT_PYTHON),
               "cpu_affinity": list(sorted(os.sched_getaffinity(0))), "nvidia_used": False,
               "phase2_artifacts_read_only": True}
    dump(root / "run_identity.json", initial)
    cpu_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="6",
                   MKL_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(root / "mpl"),
                   PYTHONPATH=f"{a / 'video_packages'}:{REPO}:{os.environ.get('PYTHONPATH', '')}")
    stages = []
    exit_code = 1
    try:
        selector = [sys.executable, "-B", "-u", HERE / "select_windsor.py"]
        stages.append(log_run(root, "verify-inputs", [*selector, "verify", "--baseline", a, "--output", root], cpu_env))
        stages.append(log_run(root, "select-B", [*selector, "select", "--baseline", a, "--output", root], cpu_env))
        b = root / "B"
        images = b / "extract/frames_sfm"
        stages.append(log_run(root, "sfm-B", ["timeout", "1400", sys.executable, "-B", "-u", "-m", "recon.video.sfm",
             "--out", b / "camera", "--images", images, "--keep", images, "--sfm-mode", "incremental", "--camera-model", "SIMPLE_RADIAL",
             "--cpu-mapping", "--fix-principal-point", "--model-only", "--max-features", "3072", "--max-image-size", "1152",
             "--overlap", "12", "--loop-keyframes", "48", "--loop-max-pairs", "160", "--threads", "8", "--timeout", "600"], cpu_env))
        dump(root / "sfm_config_a_b.json", verify_sfm_compatibility(a, b))
        stages.append(log_run(root, "compare-cameras", [sys.executable, "-B", "-u", HERE / "compare_cameras.py",
             "--baseline", a, "--candidate", b, "--output", root / "comparison"], cpu_env))
        stages.append(log_run(root, "plot-cameras", [PLOT_PYTHON, "-B", "-u", HERE / "compare_cameras.py",
             "--plot-only", "--output", root / "comparison"], cpu_env))
        exit_code = 0
    finally:
        provenance = [root / name for name in ("run_identity.json", "frozen_input_receipt.json", "ffprobe_packets.json",
            "candidate_extraction.json", "training_selection.json", "selection_resource.json", "B/selected_source_frames.json",
            "B/extract/timestamps.json", "sfm_config_a_b.json", "candidate_manifest.csv", "candidate_pairs.csv",
            "selection_scores.csv", "frozen_development_pts.csv", "verified_match_tracks.npz",
            "candidate_rgb/selected-showinfo.log", "B/camera/sfm.json", "B/camera/health.json", "B/camera/database.db",
            "comparison/camera_gate.json", "comparison/adjacent_ab.png")]
        provenance += list((root / "B/camera/shared").glob("*.bin"))
        provenance += list((root / "comparison").glob("*/*.csv")) + list((root / "comparison").glob("*/*.json"))
        provenance += list((root / "logs").glob("*"))
        (root / "artifacts.sha256").write_text("".join(f"{digest(p)}  {p.relative_to(root)}\n"
            for p in sorted(provenance) if p.is_file()))
        dump(root / "status.json", {"exit_code": exit_code, "start_utc": initial["start_utc"], "end_utc": utc(),
             "stages": stages, "artifacts_sha256": digest(root / "artifacts.sha256")})
        print(f"{utc()} frontend exit {exit_code}, evidence in {root}", flush=True)


if __name__ == "__main__":
    main()
