"""Run the archived H2 optimizer with Phase XIV input checks and export."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from recon.io.ply import read_ply
from scripts.phase10.training import uniform_seed
from scripts.phase12.model_training import CAP, END_DECAY, END_TRAIN, INIT_SEED, TRAIN_SEED, last_iter
from scripts.phase12.runtime import REPO, read, sha, write
from .inputs import check_seed, open_training, verify_raw

PILOT = 2_000
STEPS = (PILOT, END_TRAIN)
EXPORT_FILES = {"cameras.npz", "cloud.ply", "gaussians.ply", "preview.splat", "scene.json"}
PLY_COLUMNS = ("x", "y", "z", "nx", "ny", "nz", *(f"f_dc_{i}" for i in range(3)),
               *(f"f_rest_{i}" for i in range(45)), "opacity", *(f"scale_{i}" for i in range(3)),
               *(f"rot_{i}" for i in range(4)))


def present_commit():
    commit = os.environ.get("PHASE14_COMMIT")
    if commit is None:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("PHASE14_COMMIT must be the Git commit supplied by the host")
    return commit


def source_identity():
    sources = [path for path in Path(__file__).resolve().parent.glob("*.py") if not path.stem.startswith("test_")]
    sources.extend((REPO / "recon/gaussian").glob("*.py"))
    sources.extend(REPO / name for name in (
        "scripts/phase10/training/fit.py", "scripts/phase10/training/uniform_seed.py",
        "scripts/phase10/training/inputs.py", "scripts/phase9/visual/input_data.py",
        "scripts/phase9/visual/render_views.py", "recon/io/export.py",
    ))
    return {str(path.relative_to(REPO)): sha(path) for path in sorted(sources)}


def endpoint_sequence(steps, first):
    if steps not in STEPS or not 0 <= first <= steps or first % 500:
        raise ValueError(f"Invalid H2 endpoint or recovery iteration: {steps}, {first}")
    stops = (PILOT,) if steps == PILOT else (END_DECAY, END_TRAIN)
    return [stop for stop in stops if first < stop]


@contextmanager
def staged_inputs(survey, seed, output):
    # The legacy optimizer records paths relative to the survey's parent.
    # Copy only its small camera archive and initializer into that layout.
    with TemporaryDirectory(prefix=".fit-inputs-", dir=output) as directory:
        staging = Path(directory)
        camera_dir, init_dir = staging / "survey", staging / "seed"
        camera_dir.mkdir()
        init_dir.mkdir()
        shutil.copyfile(survey.path / "survey.npz", camera_dir / "survey.npz")
        for name in ("H2.npz", "H2.json"):
            shutil.copyfile(seed / name, init_dir / name)
        original = survey.path
        survey.path = camera_dir
        try:
            yield staging
        finally:
            survey.path = original


def color_and_sparse_depth(fit, prediction, target, z, mask, weight, supported):
    rgb = prediction[..., :3]
    color = fit.torch.lerp(fit.F.l1_loss(rgb, target), 1 - fit.fused_ssim(
        rgb.permute(0, 3, 1, 2), target.permute(0, 3, 1, 2), padding="valid"), .2)
    zero = color.new_zeros(())
    absolute = fit.F.smooth_l1_loss(prediction[0, ..., 3][mask], z[mask], beta=.05) if supported else zero
    return color + .10 * ((weight / .10) * absolute), color, zero, absolute


def training_step(fit, support):
    baseline, baseline_loss = fit.step_update, fit.losses

    def update(splats, optimizers, strategy, state, scheduler, idx, pose, k,
               arrays, local, degree, metric_weight, decay=True):
        count = support[local]
        if count < 2:
            def sparse_loss(prediction, target, z, mask, weight):
                return color_and_sparse_depth(fit, prediction, target, z, mask, weight, count)

            fit.losses = sparse_loss
        try:
            return baseline(splats, optimizers, strategy, state, scheduler, idx, pose, k,
                            arrays, local, degree, metric_weight, decay=decay)
        finally:
            fit.losses = baseline_loss

    return update


def run_segment(build, raw, seed, output, staging, endpoint):
    from scripts.phase10.training import fit

    survey, _ = open_training(build, raw)
    support = read(seed / "cache/receipt.json")["registered_depth_pixels"]
    survey.path = staging / "survey"
    fit.step_update = training_step(fit, support)

    commit = present_commit()

    def command_output(command, **kwargs):
        if command == ["git", "rev-parse", "HEAD"] and kwargs == {"cwd": REPO, "text": True}:
            return commit + "\n"
        return subprocess.check_output(command, **kwargs)

    # Resolve the existing fitter's version query without mounting the Git database.
    fit.subprocess = SimpleNamespace(check_output=command_output, run=subprocess.run)
    restart = output / "fit/restart.pt"
    fit.run("H2", output / "fit", seed / "cache", CAP, TRAIN_SEED, until=endpoint,
            resume=restart if restart.is_file() else None, seed_path=staging / "seed/H2.npz",
            extend=endpoint > END_DECAY, survey=survey)


def patch_scene(model, steps):
    export = model / "export"
    scene = read(export / "scene.json")
    scene["subtitle"] = "ICL-NUIM Living Room · fixed Phase XIV metric world and cameras"
    scene["coordinates"]["gravity_alignment"] = "Input world is fixed, metric and Z-up."
    scene["phase14_status"] = "ENGINEERING_PILOT" if steps == PILOT else "FORMAL"
    write(export / "scene.json", scene)
    identity = read(model / "identity.json")
    identity["checkpoint"] = "../fit/restart.pt"
    identity["export_sha256"]["scene.json"] = sha(export / "scene.json")
    write(model / "identity.json", identity)


def verify_model(model, restart, survey, steps):
    import torch

    identity = read(model / "identity.json")
    export = model / "export"
    scene = read(export / "scene.json")
    active = 1 if steps == PILOT else 3
    if (identity["arm"] != "H2" or identity["iteration"] != steps or identity["active_sh_degree"] != active
            or identity["full_coefficient_count"] != 16 or set(identity["export_sha256"]) != EXPORT_FILES
            or identity["checkpoint_sha256"] != sha(restart)
            or identity["portable_checkpoint_sha256"] != sha(model / "train/final.pt")):
        raise ValueError("Trained checkpoint and export identity differ")
    for name, expected in identity["export_sha256"].items():
        if sha(export / name) != expected:
            raise ValueError(f"Export digest differs: {name}")
    if (scene["preferred_model"] != {"path": "gaussians.ply", "format": "INRIA Gaussian PLY",
                                     "sh_degree": 3, "full_sh": True}
            or scene["world_from_normalized"] != {"center": [0., 0., 0.], "meters_per_unit": 1.}
            or scene["world_up"] != [0, 0, 1] or scene["units"] != "meters"):
        raise ValueError("The asset lost its metric frame or full-SH contract")

    from scripts.phase10.training.inputs import camera_export_data

    cameras = camera_export_data(survey)
    with np.load(export / "cameras.npz", allow_pickle=False) as saved:
        for key, value in {"frame_ids": cameras["frame_ids"], "c2w": cameras["c2w_m"],
                           "K": cameras["K_native"], "timestamp_ns": cameras["timestamp_ns"],
                           "resolution": cameras["manifest"]["resolution"]}.items():
            if not np.array_equal(saved[key], value):
                raise ValueError(f"Export camera array differs from the locked training input: {key}")
    point = read_ply(export / "gaussians.ply")
    if (point.dtype.names != PLY_COLUMNS or len(point) != scene["gaussian_count"]
            or not 0 < len(point) <= CAP or any(point[name].dtype != np.float32 for name in PLY_COLUMNS)):
        raise ValueError("Missing or invalid full-SH Gaussian PLY fields")
    with np.load(model / "fuse/initial.npz", allow_pickle=False) as initial:
        if initial["points"].shape != (uniform_seed.COUNT, 3) or not np.isfinite(initial["points"]).all():
            raise ValueError("Export initializer has wrong dimensions or nonfinite values")
    snapshot = torch.load(restart, map_location="cpu", weights_only=False, mmap=True)
    state, config = snapshot["splats"], snapshot["config"]
    if (snapshot["iteration"] != steps or snapshot["active_sh_degree"] != active
            or config["source_cameras_sha256"] != survey.config["frozen_survey_sha256"]["survey.npz"]
            or config["planned_iterations"] != END_DECAY or config["rasterize_mode"] != "classic"
            or config["seed"] != TRAIN_SEED or config["max_gaussians"] != CAP
            or config["init_sha256"] != sha(model / "fuse/initial.npz")):
        raise ValueError("Unexpected checkpoint iteration, pose table, optimizer recipe or initializer")
    exact_columns = {
        **dict(zip(("x", "y", "z"), state["means"].numpy().T, strict=True)),
        **{f"scale_{i}": value for i, value in enumerate(state["scales"].numpy().T)},
        **{f"f_dc_{i}": value for i, value in enumerate(state["sh0"].numpy()[:, 0, :].T)},
        **{f"f_rest_{i}": value for i, value in enumerate(state["shN"].numpy().transpose(2, 1, 0).reshape(45, -1))},
        "opacity": state["opacities"].numpy(),
    }
    for key, expected in exact_columns.items():
        if not np.isfinite(point[key]).all() or not np.array_equal(point[key], expected):
            raise ValueError(f"PLY values differ from training checkpoint: {key}")
    rotations = state["quats"].numpy()
    rotations = rotations / np.linalg.norm(rotations, axis=1, keepdims=True)
    for i, column in enumerate(rotations.T):
        if not np.isfinite(point[f"rot_{i}"]).all() or not np.allclose(point[f"rot_{i}"], column, atol=1e-7, rtol=0):
            raise ValueError(f"Invalid quaternion field rot_{i}")
    if any(point[name].any() for name in ("nx", "ny", "nz")):
        raise ValueError("Unexpected materialized normals")
    return {"iteration": steps, "active_sh_degree": active, "stored_sh_degree": 3,
            "coefficient_count": 16, "gaussian_count": len(point), "training_cameras": len(survey.train),
            "checkpoint_sha256": identity["checkpoint_sha256"], "export_sha256": identity["export_sha256"]}


def train(survey, raw_files, build, raw, seed, output, steps):
    start = perf_counter()
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_raw(survey, raw_files)
        cache, inputs = check_seed(survey, seed)
        spec = {"schema": "fly2twin.phase14.h2.v1", "arm": "H2", "steps": steps,
                "kind": "ENGINEERING_PILOT" if steps == PILOT else "FORMAL",
                "rasterize_mode": "classic", "planned_decay_updates": END_DECAY,
                "training_seed": TRAIN_SEED, "initialization_seed": INIT_SEED,
                "max_gaussians": CAP, "depth_support": {"rgb_only_frames": cache["rgb_only_frames"],
                "single_depth_pixel_frames": cache["single_depth_pixel_frames"]},
                "inputs": inputs, "source_sha256": source_identity()}
        frozen, restart = output / "training_spec.json", output / "fit/restart.pt"
        if frozen.is_file():
            if read(frozen) != spec:
                raise ValueError("Existing run is bound to another recipe, step budget or input group")
        else:
            if any(path.name != "run.lock" for path in output.iterdir()):
                raise ValueError("Initial training output must be empty")
            write(frozen, spec)
        first = last_iter(restart)
        endpoints = endpoint_sequence(steps, first)
        model = output / "model"
        with staged_inputs(survey, seed, output) as staging:
            for goal in endpoints:
                subprocess.run([sys.executable, "-B", "-u", "-m", "scripts.phase14.gaussian", "_segment",
                                str(build), str(raw), str(seed), str(output), str(staging), str(goal)],
                               check=True, pass_fds=(lock.fileno(),))
                if last_iter(restart) != goal:
                    raise RuntimeError(f"Training did not publish the restart at {goal}")
            if not model.exists():
                from scripts.phase10.training import fit

                with TemporaryDirectory(prefix=".export-", dir=output) as scratch:
                    staged_model = Path(scratch) / "model"
                    fit.export(restart, staged_model, survey=survey)
                    patch_scene(staged_model, steps)
                    verify_model(staged_model, restart, survey, steps)
                    staged_model.rename(model)
        verified = verify_model(model, restart, survey, steps)
        write(output / "receipt.json", {
            **verified, "kind": spec["kind"], "first_iteration_this_invocation": first,
            "source_commit_this_invocation": present_commit(), "training_spec_sha256": sha(frozen),
            "segments": [read(path) for path in sorted((output / "fit").glob("segment_*.json"))],
            "seconds_this_invocation": perf_counter() - start,
        })
