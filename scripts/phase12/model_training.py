"""Build the H2 training arrays, initialize, train, and export with restart support."""

import fcntl
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from recon.io.common import dump
from scripts.phase9.visual.input_data import digest
from scripts.phase10.training import cache_train, uniform_seed
from scripts.phase10.training.inputs import read
from .model_survey import RAW_TABLES, open_surveys

INIT_SEED = 7331
TRAIN_SEED = 42
CAP = 1_500_000
END_DECAY = 30_000
END_TRAIN = 50_000


def verify_raw_observations(survey, *, training_only=False):
    manifest = survey.path / "raw_inputs.sha256"
    if digest(manifest) != survey.config["raw_manifest_sha256"]:
        raise ValueError("Raw observations manifest differs from the survey protocol")
    entries = [line.split("  ", 1) for line in manifest.read_text().splitlines()]
    hashes = {path: expected for expected, path in entries}
    paths = hashes
    if training_only:
        paths = (*survey.config.get("raw_tables", RAW_TABLES), *(survey.rows[i][stream] for i in survey.train for stream in ("rgb", "depth")))
    for path in paths:
        expected = hashes[path]
        if digest(survey.root / path) != expected:
            raise ValueError(f"Raw observation changed since survey: {path}")


def build_seed(run, raw):
    start = perf_counter()
    survey = open_surveys(run, raw)["legacy"]
    verify_raw_observations(survey, training_only=True)
    output = run / "seed"
    output.mkdir()
    cache = output / "cache"
    cache_train.build(cache, survey=survey)
    uniform_seed.run(cache, output / "H2.npz", INIT_SEED, survey=survey)
    dump(output / "receipt.json", {
        "training_count": len(survey.train),
        "cache_receipt_sha256": digest(cache / "receipt.json"),
        "initializer_receipt_sha256": digest(output / "H2.json"),
        "seconds": perf_counter() - start,
    })


def train_model(run, raw):
    from scripts.phase10.training import fit

    start = perf_counter()
    survey = open_surveys(run, raw)["legacy"]
    seed = run / "seed"
    cache = seed / "cache"
    cache_receipt = read(cache / "receipt.json")
    if cache_receipt["survey_protocol_sha256"] != digest(survey.path / "protocol.json"):
        raise ValueError("Training cache belongs to a different survey protocol")
    initializer = read(seed / "H2.json")
    if initializer["seed"] != INIT_SEED or initializer["voxel_width_m"] != uniform_seed.VOXEL_M:
        raise ValueError("The rebuilt H2 initializer differs from the frozen seed or voxel size")
    for name, expected in cache_receipt["arrays_sha256"].items():
        if digest(cache / name) != expected:
            raise ValueError(f"Training array changed since caching: {name}")

    output = run / "train"
    output.mkdir(exist_ok=True)
    fit_dir = output / "fit"
    restart = fit_dir / "restart.pt"
    model = output / "model"
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        first = last_iter(restart)
        if not 0 <= first <= END_TRAIN:
            raise ValueError(f"Unexpected resume iteration {first}")
        for stop in (END_DECAY, END_TRAIN):
            if last_iter(restart) < stop:
                # Preserve the production free-VRAM gate at both endpoints.
                subprocess.run([sys.executable, "-B", "-u", "-m", __name__,
                                str(run), str(raw), str(stop)],
                               check=True, pass_fds=(lock.fileno(),))
                if last_iter(restart) != stop:
                    raise RuntimeError(f"Training did not publish a valid endpoint at {stop}")

        if model.exists():
            verify_export(model, restart)
        else:
            # Publish the export only after every file is complete.
            from tempfile import TemporaryDirectory

            with TemporaryDirectory(prefix=".export-", dir=output) as staging:
                path = Path(staging) / "model"
                fit.export(restart, path, survey=survey)
                verify_export(path, restart)
                path.rename(model)
        scores = [read(path) for path in sorted(fit_dir.glob("segment_*.json"))]
        dump(output / "receipt.json", {
            "arm": "H2",
            "step": END_TRAIN,
            "first_iteration_this_invocation": first,
            "seed": TRAIN_SEED,
            "initialization_seed": INIT_SEED,
            "schedule": {"decay_until": END_DECAY, "hold_decay_endpoint_until": END_TRAIN},
            "checkpoint": "fit/restart.pt",
            "checkpoint_sha256": digest(restart),
            "model_identity_sha256": digest(model / "identity.json"),
            "segments": scores,
            "seconds_this_invocation": perf_counter() - start,
        })


def last_iter(path):
    import torch

    if not path.exists():
        return 0
    return int(torch.load(path, map_location="cpu", weights_only=False, mmap=True)["iteration"])


def train_segment(run, raw, stop):
    from scripts.phase10.training import fit

    if stop not in (END_DECAY, END_TRAIN):
        raise ValueError("Unknown endpoint for the fixed H2 schedule")
    survey = open_surveys(run, raw)["legacy"]
    fit_dir = run / "train/fit"
    restart = fit_dir / "restart.pt"
    fit.run("H2", fit_dir, run / "seed/cache", CAP, TRAIN_SEED, until=stop,
            resume=restart if restart.exists() else None, seed_path=run / "seed/H2.npz",
            extend=stop > END_DECAY, survey=survey)


def verify_export(output, checkpoint):
    identity = read(output / "identity.json")
    if (identity["checkpoint_sha256"] != digest(checkpoint) or identity["iteration"] != END_TRAIN
            or identity["active_sh_degree"] != 3 or identity["full_coefficient_count"] != 16):
        raise ValueError("Export identity differs from the complete trained checkpoint")
    if digest(output / "train/final.pt") != identity["portable_checkpoint_sha256"]:
        raise ValueError("The portable checkpoint hash differs from the export identity")
    for path, expected in identity["export_sha256"].items():
        if digest(output / "export" / path) != expected:
            raise ValueError(f"Export hash differs: {path}")
    with np.load(output / "fuse/initial.npz", allow_pickle=False) as initial:
        if initial["points"].shape != (uniform_seed.COUNT, 3):
            raise ValueError("Export did not include the expected initialization")


if __name__ == "__main__":
    train_segment(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
