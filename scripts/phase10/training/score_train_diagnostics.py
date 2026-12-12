"""Measure the nine predeclared training views without affecting model selection."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from recon.io.common import dump
from scripts.phase9.visual.input_data import digest
from .inputs import RUN, old_survey, read
from .score_dev import DIAGNOSTICS, RGB_FIELDS, load, native_rgb_meter, roi_result, write

FIXED = [94, 95, 275]
RANDOM = [43, 64, 146, 199, 288, 356]


@torch.inference_mode()
def run(baseline, label, candidate, dev_score, output):
    started = perf_counter()
    torch.set_num_threads(3)
    survey = old_survey()
    rois = read(DIAGNOSTICS)
    ids = FIXED + RANDOM
    freeze_path = RUN / "decisions/train_diagnostic_random.json"
    freeze = read(freeze_path)
    if not set(ids) <= survey.train_set or freeze["ids"] != RANDOM or freeze["seed"] != 20261212:
        raise ValueError("Training diagnostic roster changed")
    for path in [baseline, candidate]:
        receipt = read(path / "render_receipt.json")
        if (receipt["K_opencv"] != survey.K.tolist() or receipt["resolution"] != [640, 480]
                or set(receipt["frames"]["train"]) != set(ids)):
            raise ValueError("Diagnostic training plates differ from the fixed cameras")
    net = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).eval()
    measure = native_rgb_meter(net, "cpu")
    rows, crop_rows = [], []
    for index in ids:
        truth = survey.rgb(index).astype(np.float32) / 255
        images = [load(path, "train", index)[0] for path in (baseline, candidate)]
        metrics = measure(truth, images)
        crops = []
        roi_result(crops, measure, truth, images, "train", index, rois)
        role = "fixed" if index in FIXED else "random"
        for n, model in enumerate(("R0", label)):
            rows.append(dict(arm=model, roster=role, frame_id=index, **metrics[n]))
            for crop, box, scores in crops:
                crop_rows.append(dict(arm=model, roster=role, frame_id=index, label=crop,
                                      xyxy=" ".join(map(str, box)), **scores[n]))
    summaries = {}
    dev = read(dev_score)["equal_weight_joint"]["metrics"]
    for model in ("R0", label):
        summaries[model] = {}
        for role, n in (("fixed", len(FIXED)), ("random", len(RANDOM)), ("all", len(ids))):
            scores = {key: float(np.mean([row[key] for row in rows if row["arm"] == model
                                          and (role == "all" or row["roster"] == role)])) for key in RGB_FIELDS}
            summaries[model][role] = {"frames": n, "train": scores, "dev": {k: dev[model][k] for k in RGB_FIELDS},
                                      "train_minus_dev": {k: scores[k] - dev[model][k] for k in RGB_FIELDS}}
    output.mkdir(parents=True, exist_ok=True)
    write(output / "per_frame.csv", rows)
    write(output / "roi.csv", crop_rows)
    dump(output / "diagnostics.json", {
        "selection": "Predeclared train-only diagnosis. Numbers do not enter dev ranking.",
        "fixed_ids": FIXED, "seeded_random_ids": RANDOM, "results": summaries,
        "roster_sha256": digest(freeze_path), "development_score_sha256": digest(dev_score), "seconds": perf_counter()-started,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("label")
    for name in ("candidate", "dev_score", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.baseline, args.label, args.candidate, args.dev_score, args.output)
