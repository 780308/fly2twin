"""Seed, train and independently verify the Phase XIV H2 classic Gaussian arm."""

import argparse
from pathlib import Path
import sys

import numpy as np

from scripts.phase12.runtime import sha, write, read
from . import sensor
from .inputs import CALIBRATION, HEIGHT, WIDTH, build_seed, check_seed, open_training, verify_raw
from .model import PILOT, STEPS, run_segment, train, verify_model


def verify(survey, raw_files, args):
    model = args.train / "model"
    spec = read(args.train / "training_spec.json")
    steps = spec["steps"] if args.steps is None else args.steps
    if steps not in STEPS or spec["steps"] != steps:
        raise ValueError("Verification requested a different training budget")
    if (spec["inputs"]["survey_protocol_sha256"] != sha(survey.path / "protocol.json")
            or spec["inputs"]["raw_manifest_sha256"] != survey.config["raw_manifest_sha256"]):
        raise ValueError("Training spec and verify inputs are different builds")
    verify_raw(survey, raw_files)
    if args.seed is not None:
        _, seed_identity = check_seed(survey, args.seed)
        if spec["inputs"] != seed_identity:
            raise ValueError("Verification requested a different initializer/cache")
    output = args.out
    if any(output.iterdir()):
        raise ValueError("Verification output must be an empty, dedicated directory")
    result = verify_model(model, args.train / "fit/restart.pt", survey, steps)
    if sha(model / "fuse/initial.npz") != spec["inputs"]["initializer_sha256"]:
        raise ValueError("Exported initializer differs from the training spec")
    archive = {"K": CALIBRATION, "resolution": [WIDTH, HEIGHT]}
    witness = [0, len(survey.train) // 2, len(survey.train) - 1]
    reader, backend, depth_source, renderer = None, None, None, None
    if args.render_check:
        reader, backend, depth_source, renderer = sensor(
            args.train, args.build, args.raw, {"K": CALIBRATION, "width": WIDTH, "height": HEIGHT},
            {"near_m": args.near, "far_m": args.far, "engineering_pilot": steps == PILOT},
        )
    rows = []
    for frame in witness:
        pose = survey.rgb_poses[frame]
        pixels = survey.rgb(frame, WIDTH, HEIGHT)
        z, valid = survey.registered_depth(frame, WIDTH, HEIGHT)
        items = {"target_rgb": pixels, "target_z": z, "target_valid": valid, "c2w": pose, **archive}
        row = {"frame_id": frame, "target_valid_pixels": int(valid.sum()),
               "source_rgb": survey.rows[frame]["rgb"], "source_depth": survey.rows[frame]["depth"]}
        if reader:
            rgb, predicted, alpha = reader(pose, CALIBRATION, WIDTH, HEIGHT)
            rendered = (alpha >= .6) & (predicted > 0)
            paired = valid & rendered
            if not np.any((alpha > 0) & (predicted > 0)):
                raise ValueError(f"No depth at verified training camera {frame}")
            row.update(rendered_valid_pixels=int(rendered.sum()), paired_pixels=int(paired.sum()),
                       depth_mae_m=float(np.abs(predicted[paired] - z[paired]).mean()) if paired.any() else None)
            items.update(pred_rgb=rgb, pred_z=predicted, pred_alpha=alpha)
        path = output / f"witness_{frame:03d}.npz"
        np.savez_compressed(path, **items)
        rows.append({**row, "file": path.name, "sha256": sha(path)})
    write(output / "receipt.json", {
        **result, "status": "PASS", "training_spec_sha256": sha(args.train / "training_spec.json"),
        "verify_mode": "same_training_cameras_with_cuda_render" if reader else "cpu_archive_and_training_inputs",
        "backend": backend, "depth_source": depth_source, "renderer": renderer, "witnesses": rows,
    })


def main():
    if sys.argv[1:2] == ["_segment"]:
        build, raw, seed, output, staging = map(Path, sys.argv[2:7])
        run_segment(build, raw, seed, output, staging, int(sys.argv[7]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("seed", "train", "verify"))
    for name in ("build", "raw", "seed", "train", "out"):
        parser.add_argument("--" + name, type=Path, required=name in ("build", "raw", "out"))
    parser.add_argument("--steps", type=int, choices=STEPS)
    parser.add_argument("--render-check", action="store_true", help="GPU-only optional same-training-frame readback")
    parser.add_argument("--near", type=float, default=.05)
    parser.add_argument("--far", type=float, default=10.)
    args = parser.parse_args()
    if args.action == "train" and (args.seed is None or args.steps is None):
        parser.error("train requires --seed and --steps")
    if args.action == "verify" and args.train is None:
        parser.error("verify requires --train")
    if args.render_check and args.action != "verify":
        parser.error("--render-check is a verify option")
    for name in ("build", "raw", "seed", "train", "out"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.resolve(strict=True))
    if not args.out.is_dir():
        parser.error("--out must be an existing dedicated directory")
    if any(args.out.is_relative_to(path) or path.is_relative_to(args.out)
           for path in (args.build, args.raw, args.seed, args.train) if path is not None):
        parser.error("Keep outputs separate from every input mount")
    survey, raw_files = open_training(args.build, args.raw)
    if args.action == "seed":
        build_seed(survey, raw_files, args.out)
    elif args.action == "train":
        train(survey, raw_files, args.build, args.raw, args.seed, args.out, args.steps)
    else:
        verify(survey, raw_files, args)


if __name__ == "__main__":
    main()
