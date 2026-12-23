"""Rebuild the metric Freiburg1 Room survey using only the source dataset."""

import csv
import importlib
from pathlib import Path
from time import perf_counter

from recon.io.common import dump
from scripts.phase9.t3.freeze_holdout import freeze
from scripts.phase9.t3.render_holdouts import ExtraHoldout
from scripts.phase9.visual.input_data import Survey, digest
from scripts.phase10.training.inputs import BASE, PROTOCOL, read
from .ground import FloorPlanes

DATASET = "rgbd_dataset_freiburg1_room"
ROSTER = PROTOCOL.with_name("extra_91_frames.csv")
RAW_TABLES = ("rgb.txt", "depth.txt", "groundtruth.txt", "accelerometer.txt")
SURVEY_FILES = ("frames.csv", "survey.npz", "survey.json", "registered_rgbd_tsdf.ply", "init_cloud.ply")
LEGACY_PROGRAM = "study.phase2.2026-12-01.M6_navigation.tum_rgbd"


def raw_input(run, raw):
    link = run / "input" / DATASET
    if not link.is_dir() or link.resolve() != raw.resolve(strict=True):
        raise ValueError(f"{link} must point to the declared raw dataset {raw}")
    return link


def validate_indices(root):
    resolved = root.resolve()
    for stream in ("rgb", "depth"):
        for line in (root / f"{stream}.txt").read_text().splitlines():
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            rel = Path(fields[1])
            if (rel.parts != (stream, rel.name) or rel.suffix != ".png" or
                    not (root / rel).resolve(strict=True).is_relative_to(resolved)):
                raise ValueError(f"Unexpected raw {stream} path: {rel}")
    for name in RAW_TABLES:
        if not (root / name).resolve(strict=True).is_relative_to(resolved):
            raise ValueError(f"Raw table escapes the dataset: {name}")


def open_surveys(run, raw=None):
    path = run / "survey"
    protocol_path = path / "protocol.json"
    spec = read(protocol_path)
    old = Survey(path, spec)
    if spec.get("schema") == "fly2twin.phase13.build.v1":
        if raw is not None and old.root.resolve(strict=True) != raw.resolve(strict=True):
            raise ValueError("Reconstruction uses different raw inputs")
        return {"legacy": old}
    if raw is not None:
        raw_input(run, raw)
        if Path(read(path / "survey.json")["dataset_root"]) != raw.resolve():
            raise ValueError("Survey was generated against a different raw dataset")
    extra = ExtraHoldout(old, path / "extra", protocol_path, rebuilt_roster=ROSTER)
    return {"legacy": old, "extra": extra}


def build_survey(run, raw):
    """Run the original integrator, then bind the regenerated cameras and inputs."""
    start = perf_counter()
    root = raw_input(run, raw)
    validate_indices(root)
    output = run / "survey"
    segment = FloorPlanes()
    importlib.import_module(LEGACY_PROGRAM).run(root, output, segmenter=segment)
    dump(output / "ransac.json", {"seed": 42, "blocks": 4, "threshold_m": .025,
                                 "max_samples_per_round": 3000, "rounds": segment.rounds})
    if read(output / "survey.json")["metric_registration_gate"] != "PASS":
        raise RuntimeError("New TSDF failed the frozen metric registration checks")

    # Its exact source paths and role column are the previously frozen 362/91 split.
    historical = read(BASE)
    if digest(output / "frames.csv") != historical["frozen_survey_sha256"]["frames.csv"]:
        raise ValueError("Regenerated 362/91 roster differs from the frozen association")
    extra = output / "extra"
    freeze(output, extra, relocatable=True)
    if digest(extra / "frames.csv") != digest(ROSTER):
        raise ValueError("Regenerated extra 91 roster differs from the checked-in list")
    survey_hashes = {name: digest(output / name) for name in SURVEY_FILES}
    with (output / "raw_inputs.sha256").open("x") as stream:
        paths = list(RAW_TABLES)
        for folder in (output, extra):
            with (folder / "frames.csv").open(newline="") as file:
                for row in csv.DictReader(file):
                    paths.extend((row["rgb"], row["depth"]))
        if len(paths) != 4 + 2 * (453 + 91) or len(set(paths)) != len(paths):
            raise ValueError("Raw association reused a file or did not bind all camera sources")
        for path in paths:
            stream.write(f"{digest(root / path)}  {path}\n")
    metric_config = {key: historical[key] for key in (
        "depth_range_m", "prediction_alpha_min", "normal_stencil_max_depth_jump_m",
        "witness_holdout_ordinals", "witness_training_ordinals", "formal",
    )}
    protocol_path = output / "protocol.json"
    dump(protocol_path, {
        **metric_config,
        "schema": "fly2twin.phase12.rebuilt_survey.v1",
        "frozen_survey_sha256": survey_hashes,
        "extra_freeze_receipt_sha256": digest(extra / "freeze_receipt.json"),
        "raw_manifest_sha256": digest(output / "raw_inputs.sha256"),
        "published_legacy_roster_sha256": historical["frozen_survey_sha256"]["frames.csv"],
        "published_extra_roster_sha256": digest(ROSTER),
        "evaluation": {"new_holdout_size": 91},
        "camera_convention": "OpenCV x right, y down, z forward. c2w in metres, +Z up.",
        "depth_png_units_per_m": 5000,
        "visual_tsdf_training_frames": 362,
    })
    open_surveys(run, raw)
    dump(output / "receipt.json", {
        "raw_dataset": str(raw.resolve()),
        "survey_protocol_sha256": digest(protocol_path),
        "seconds": perf_counter() - start,
    })
