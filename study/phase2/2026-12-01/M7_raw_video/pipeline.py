#!/usr/bin/env python3
"""Run the registered Windsor depth, fusion, training, reopen, and export stages."""

import argparse
from importlib import import_module
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from recon.io.common import dump


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
WORK = REPO.parent / "fly2twin_work"
PGSR = REPO.parent / "s20_work/method_baselines/environments/pgsr_r0/bin/python"
VGGT = WORK / "environment/truck/depth/vggt-original-a288dd0"
WEIGHTS = WORK / "models/vggt-1b-860abec/model.safetensors"
WIDTH = 512
STEPS = 2000


def depth_fusion(root, depth):
    sys.path.insert(0, str(REPO / "scripts/truck"))
    import depth_fuse

    raw_write = depth_fuse.write_ply

    def write_windsor(path, points, colors, comment=None):
        raw_write(path, points, colors, comment=comment.replace("Truck", "Windsor silo") if comment else None)

    depth_fuse.write_ply = write_windsor
    depth_fuse.fuse(SimpleNamespace(input=root / "prepared", depth=depth, output=root / "fusion", cap=300_000,
                    prefix=False, pilot_min_extent=None, revisit=False, scale_mode="shared", confidence_quantile=.5,
                    min_support=2, support_log_ratio=.03, voxel_size=.02, study_diagnostics=True))


def appearance_stage(root, operation):
    from scripts.truck import appearance

    interface = appearance.inputs

    def tag_input(*args, **kwargs):
        result = interface(*args, **kwargs)
        result[0]["group"] = "Windsor silo"
        result[0]["camera_group"] = "Windsor video SfM"
        return result

    appearance.inputs = tag_input
    run = root / "asset"
    argv = sys.argv
    try:
        sys.argv = ["appearance", operation, str(root / "prepared"), str(root / "fusion"), str(run)]
        if operation == "train":
            sys.argv += ["--steps", str(STEPS), "--width", str(WIDTH), "--seed-cap", "40000", "--source", "VGGT-1B"]
        appearance.main()
    finally:
        sys.argv = argv
    if operation == "train":
        return
    scene_file = run / "export/scene.json"
    scene = json.loads(scene_file.read_text())
    scene["name"] = "Windsor silo"
    scene["id"] = "windsor-silo"
    scene["subtitle"] = "原始无人机视频 · 增量 COLMAP · VGGT-1B · 2,000 步 Gaussian"
    if scene["units"] != "arbitrary":
        raise ValueError("Windsor lacks an external metric anchor")
    dump(scene_file, scene)


def run(root, depth_mode, only):
    stage_runner = import_module("study.phase2.2026-12-01.M4_gaussian.run_matrix").run_stage
    prepared, result, logs = root / "prepared", root / "asset", root / "asset_logs"
    result.mkdir(exist_ok=True)
    logs.mkdir(exist_ok=True)
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Cannot locate official pinned checkpoint at {WEIGHTS}")
    py = sys.executable
    depth = root / ("depth_bf16" if depth_mode == "cuda" else "depth_fp32")
    portable_env = ["env", "OPENBLAS_NUM_THREADS=2", "OMP_NUM_THREADS=6", "MKL_NUM_THREADS=2", "PYTHONDONTWRITEBYTECODE=1"]
    cpu = [*portable_env, "CUDA_VISIBLE_DEVICES="]
    gpu = [*portable_env]
    self_script = str(Path(__file__).resolve())
    def python(module, *args, binary=py):
        return [str(binary), "-B", "-u", "-m", module, *map(str, args)]

    configuration = [
        ("depth-" + depth_mode, [*(gpu if depth_mode == "cuda" else cpu),
         f"PYTHONPATH={REPO}:{WORK / 'environment/truck/depth/python'}", py, "-B", "-u", str(REPO / "scripts/truck/depth_vggt.py"),
         "--input", str(prepared), "--output", str(depth), "--source", str(VGGT), "--weights", str(WEIGHTS),
         "--width", "392", "--first", "16", "--new", "12", "--overlap", "4", "--head-chunk", "2", "--threads", "8",
         "--device", depth_mode, "--precision", "bf16" if depth_mode == "cuda" else "fp32"], depth_mode == "cuda"),
        ("fusion", [*cpu, str(PGSR), "-B", "-u", self_script, "fusion", str(root), "--depth-path", str(depth)], False),
        ("train", [*gpu, py, "-B", "-u", self_script, "train", str(root)], True),
        ("export", [*gpu, py, "-B", "-u", self_script, "export", str(root)], True),
        ("reopen", [*gpu, *python("scripts.truck.appearance", "reload", prepared, root / "fusion", result)], True),
        ("walkthrough", [*gpu, *python("scripts.truck.walkthrough", result, "--width", 640, "--fps", 24, "--seconds", 30, "--pts")], True),
        ("surface", [*cpu, *python("scripts.truck.surface_asset", result, binary=PGSR)], False),
        ("web", [*cpu, *python("viewer.tools.prepare_web", "--scene", result / "export/scene.json")], False),
    ]
    if only and only not in {name for name, *_ in configuration}:
        raise ValueError(f"Unknown stage {only}")
    for name, command, needs_gpu in configuration:
        if only is None or name == only:
            stage_runner(root, logs, name, command, gpu=needs_gpu)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["run", "fusion", "train", "export"])
    p.add_argument("root", type=Path)
    p.add_argument("--depth", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--depth-path", type=Path)
    p.add_argument("--only")
    a = p.parse_args()
    root = a.root.resolve(strict=True)
    if a.stage == "run":
        run(root, a.depth, a.only)
    elif a.stage == "fusion":
        depth_fusion(root, a.depth_path.resolve(strict=True))
    else:
        appearance_stage(root, a.stage)


if __name__ == "__main__":
    main()
