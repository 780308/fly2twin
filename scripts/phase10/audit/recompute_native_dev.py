"""Compare robot-hidden native render artifacts to the preregistered known photos."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from .recompute_visibility import camera_from_capture
from .recompute_views import read_json, require_hash, rgb_metrics, sha256


def image(path):
    value = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if value is None or value.shape != (480, 640, 3):
        raise ValueError(f"Expected native calibrated 640x480 RGB: {path}")
    return cv2.cvtColor(value, cv2.COLOR_BGR2RGB).astype(np.float32) / 255


def evaluate(audit, plan_path, runs, output):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    plan = read_json(plan_path)
    split = read_json(audit / "split.json")
    raw = Path(split["dataset_root"])
    frames = {}
    for group in ("train", "legacy", "extra"):
        list_path = audit / f"{group}.csv"
        require_hash(list_path, split["frozen_output_sha256"][list_path.name])
        with list_path.open(newline="") as stream:
            frames[group] = {int(row["frame_id"]): row["rgb"] for row in csv.DictReader(stream)}
    captures = {}
    expected_labels = {frame["label"] for frame in plan["frames"]}
    for name, run in runs.items():
        rec = read_json(run / "development_capture.json")
        if rec["dev_plan_sha256"] != sha256(plan_path):
            raise ValueError(f"{name} capture does not use the registered native plan")
        captures[name] = {frame["label"]: frame for frame in rec["frames"]}
        if captures[name].keys() != expected_labels:
            raise ValueError(f"{name} capture is missing registered native cameras")

    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).cpu().eval()
    results = []
    for row in plan["frames"]:
        key, group, ident = row["label"], row["split"], row["frame"]
        if frames[group][ident] != row["rgb"]:
            raise ValueError(f"Developer plan points to a different source image: {key}")
        truth = image(raw / row["rgb"])
        predicted = {}
        for name, run in runs.items():
            capture = captures[name][key]
            if capture["robot_hidden"] is not True:
                raise ValueError(f"Native development photograph can only pair with a hidden-robot scene: {key}")
            pose, K = camera_from_capture(capture, 640, 480)
            np.testing.assert_allclose(pose, row["pose_camera_to_world_optical"], atol=2e-5, rtol=0)
            np.testing.assert_allclose(K, row["intrinsic"], atol=.001, rtol=0)
            require_hash(run / capture["file"], capture["sha256"])
            predicted[name] = image(run / capture["file"])
        for name, raster in predicted.items():
            named = [("中心", plan["common_center_native_xyxy"])] + [
                (crop["label"], [2*v for v in crop["xyxy"]]) for crop in row["diagnostic_roi"]
            ]
            rois = []
            for label, (x0, y0, x1, y1) in named:
                patch = np.s_[y0:y1, x0:x1]
                rois.append(dict(label=label, xyxy=[x0, y0, x1, y1], **rgb_metrics(raster[patch], truth[patch], lpips)))
            results.append(dict(arm=name, frame=ident, split=group, label=key,
                                **rgb_metrics(raster, truth, lpips), regions=rois))

    group_scores = {}
    metrics = ("psnr_db", "lpips_alex", "ssim")
    for name in runs:
        group_scores[name] = {}
        for group in ("train", "legacy", "extra"):
            subset = [row for row in results if row["arm"] == name and row["split"] == group]
            if not subset:
                raise ValueError(f"Missing scoring group: {group}")
            group_scores[name][group] = dict(frames=len(subset), **{
                metric: float(np.mean([row[metric] for row in subset])) for metric in metrics
            })
        group_scores[name]["equal_weight_dev"] = {
            metric: (group_scores[name]["legacy"][metric] + group_scores[name]["extra"][metric]) / 2
            for metric in metrics
        }
    baseline = group_scores[next(iter(runs))]["equal_weight_dev"]
    deltas = {name: dict(psnr_db=values["equal_weight_dev"]["psnr_db"]-baseline["psnr_db"],
                         ssim=values["equal_weight_dev"]["ssim"]-baseline["ssim"],
                         lpips_percent=100*(values["equal_weight_dev"]["lpips_alex"]/baseline["lpips_alex"]-1))
              for name, values in group_scores.items()}
    report = dict(roles="Known native development views only, plus a separately reported train group",
                  plan_sha256=sha256(plan_path), group_scores=group_scores, comparison=deltas, per_frame=results)
    with output.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("audit", "plan", "output"):
        parser.add_argument(item, type=Path)
    parser.add_argument("--take", required=True, nargs=2, metavar=("LABEL", "CAPTURE"), action="append")
    args = parser.parse_args()
    evaluate(args.audit, args.plan, {label: Path(value) for label, value in args.take}, args.output)
