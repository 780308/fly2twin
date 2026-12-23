"""Regenerate the frozen-source C0 UV atlas and the Phase XII appearance arms."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from recon.io.common import dump
from scripts.phase9.visual.input_data import Survey, digest


def read_json(path):
    return json.loads(path.read_text())


def open_survey(run, raw):
    folder = run / "survey"
    protocol = read_json(folder / "protocol.json")
    survey = Survey(folder, protocol)
    if Path(read_json(folder / "survey.json")["dataset_root"]).resolve() != raw:
        raise ValueError("Survey was generated from a different raw dataset")
    survey.root = raw
    mesh = folder / "registered_rgbd_tsdf.ply"
    if digest(mesh) != protocol["frozen_survey_sha256"][mesh.name]:
        raise ValueError("TSDF hash differs from this run's survey")
    return survey


def open_layout(run, survey=None):
    folder = run / "layout"
    report = read_json(folder / "layout.json")
    roster = report["selected"]
    frames = [row["frame"] for row in roster]
    expected = min(102, len(survey.train)) if survey is not None else min(102, report["views_considered"])
    if (len(set(frames)) != expected or [row["slot"] for row in roster] != list(range(expected))
            or (survey is not None and not set(frames) <= survey.train_set)):
        raise ValueError("Invalid training source roster")
    for name, key in (("layout.npz", "layout_sha256"), ("rgb.png", "atlas_sha256")):
        if digest(folder / name) != report[key]:
            raise ValueError(f"C0 layout evidence changed: {name}")
    return report


def build_layout(run, raw):
    from scripts.phase10.display import layout

    start = perf_counter()
    survey = open_survey(run, raw)
    output = run / "layout"
    output.mkdir()
    layout.run(survey.path, survey.path / "protocol.json", output, raw=raw)
    report = read_json(output / "layout.json")
    report.update(atlas_sha256=digest(output / "rgb.png"), raw_dataset=str(raw),
                  survey_sha256=digest(survey.path / "survey.npz"),
                  survey_protocol_sha256=digest(survey.path / "protocol.json"),
                  seconds=perf_counter() - start)
    dump(output / "layout.json", report)
    open_layout(run, survey)


def read_rgb(path, width=640, height=480):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.shape != (height, width, 3):
        raise ValueError(f"Invalid RGB image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_rgb(path, image):
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write RGB image: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("layout", "sources", "C0", "C1"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    raw = args.raw.resolve(strict=True)
    cv2.setNumThreads(1)
    if args.stage == "layout":
        build_layout(run, raw)
    elif args.stage == "sources":
        from .appearance_sources import build_sources

        build_sources(run, raw)
    else:
        from .appearance_package import build_arm

        build_arm(run, raw, args.stage)


def run_readback(run, variant):
    from .appearance_package import run_readback as reopen

    return reopen(run, variant)


if __name__ == "__main__":
    main()
