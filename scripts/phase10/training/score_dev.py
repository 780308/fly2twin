"""Compare a Phase X checkpoint with direct native R0 on frozen dev cameras."""

import argparse
from collections import defaultdict
import csv
from math import ceil
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torchmetrics.functional.image import structural_similarity_index_measure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from recon.io.common import dump
from scripts.phase9.visual.input_data import digest
from .inputs import CENTER, HEIGHT, REPO, RUN, TRAINING, WIDTH, dev_surveys, old_survey, read

RGB_FIELDS = ("psnr_db", "ssim", "lpips_alex")
DIAGNOSTICS = RUN / "audit/diagnostics.json"
TRAIN_VIEWS = [94, 95, 275]


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load(path, scope, frame):
    with np.load(path / scope / f"{frame:03d}.npz", allow_pickle=False) as data:
        return data["rgb"], data["depth"], data["alpha"]


def scalar_depth(prefix, errors):
    if not len(errors):
        return {f"{prefix}_{key}": None for key in ("p50_m", "p90_m", "mae_m")} | {f"{prefix}_pixels": 0}
    p50, p90 = np.percentile(errors, [50, 90])
    return {f"{prefix}_p50_m": float(p50), f"{prefix}_p90_m": float(p90),
            f"{prefix}_mae_m": float(errors.mean()), f"{prefix}_pixels": len(errors)}


def region(xyxy):
    x0, y0, x1, y1 = xyxy
    return np.s_[y0:y1, x0:x1]


def mean(rows, field):
    return float(np.mean([row[field] for row in rows]))


def summary(arm, split, block, frames, own_errors, pair_errors):
    n = sum(row["measured_pixels"] for row in frames)
    own = scalar_depth("own_z", own_errors)
    pair = scalar_depth("common_z", pair_errors)
    metrics = {stat: mean(frames, stat) for stat in (*RGB_FIELDS, *[f"center_{key}" for key in RGB_FIELDS])}
    worst_psnr = min(frames, key=lambda row: row["psnr_db"])
    worst_lpips = sorted(frames, key=lambda row: row["lpips_alex"], reverse=True)[:ceil(len(frames) * .20)]
    worst_depth = max(frames, key=lambda row: row["common_z_p90_m"] or -1)
    return dict(arm=arm, split=split, block=block, frames=len(frames), measured_pixels=n,
                coverage=own["own_z_pixels"]/n, common_coverage=pair["common_z_pixels"]/n, **metrics,
                worst_psnr_frame=worst_psnr["frame_id"], worst_psnr_db=worst_psnr["psnr_db"],
                worst_lpips_frame=worst_lpips[0]["frame_id"], worst_lpips=worst_lpips[0]["lpips_alex"],
                own_worst_fifth_frames=len(worst_lpips), own_worst_fifth_lpips=mean(worst_lpips, "lpips_alex"), worst_depth_p90_frame=worst_depth["frame_id"],
                **own, **pair)


def native_rgb_meter(metric, device):
    def apply(truth, images):
        images = np.ascontiguousarray(np.stack(images).transpose(0, 3, 1, 2))
        pred = torch.from_numpy(images).to(device)
        target = torch.from_numpy(np.ascontiguousarray(truth.transpose(2, 0, 1)[None])).to(device).repeat(len(images), 1, 1, 1)
        mse = (pred - target).square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
        psnr = (-10 * torch.log10(mse)).tolist()
        ssim = structural_similarity_index_measure(pred, target, data_range=1., reduction="none").tolist()
        lpips = metric.net(2 * pred - 1, 2 * target - 1).reshape(-1).tolist()
        return [dict(zip(RGB_FIELDS, values, strict=True)) for values in zip(psnr, ssim, lpips, strict=True)]
    return apply


def pairs(rows, base, candidate, summary_base, summary_candidate):
    half = {(row["arm"], row["frame_id"]): row for row in rows}
    baseline_tail = sorted((row for row in rows if row["arm"] == base),
                           key=lambda row: row["lpips_alex"], reverse=True)[:ceil(summary_base["frames"] * .20)]
    baseline_tail_ids = [row["frame_id"] for row in baseline_tail]
    r0, child = summary_base, summary_candidate
    delta_psnr = child["psnr_db"] - r0["psnr_db"]
    delta_lpips = child["lpips_alex"] / r0["lpips_alex"] - 1.
    coverage = child["coverage"] - r0["coverage"]
    p50 = child["common_z_p50_m"] / r0["common_z_p50_m"] - 1. if r0["common_z_p50_m"] else None
    p90 = child["common_z_p90_m"] / r0["common_z_p90_m"] - 1. if r0["common_z_p90_m"] else None
    baseline_tail_lpips = mean(baseline_tail, "lpips_alex")
    paired_tail_lpips = float(np.mean([half[candidate, i]["lpips_alex"] for i in baseline_tail_ids]))
    tail = paired_tail_lpips / baseline_tail_lpips - 1.
    lpips_delta = [(half[candidate, row["frame_id"]]["lpips_alex"] - row["lpips_alex"], row["frame_id"])
                   for row in rows if row["arm"] == base]
    return dict(split=r0["split"], block=r0["block"], base=base, candidate=candidate, frames=r0["frames"],
                psnr_delta_db=float(delta_psnr), lpips_rel_delta=float(delta_lpips),
                lpips_abs_delta=child["lpips_alex"] - r0["lpips_alex"], coverage_delta=float(coverage),
                common_p50_rel_delta=p50, common_p90_rel_delta=p90,
                baseline_tail_lpips=baseline_tail_lpips, paired_tail_lpips=paired_tail_lpips,
                worst_baseline_fifth_lpips_rel_delta=float(tail), worst_baseline_fifth_n=len(baseline_tail_ids),
                worst_baseline_fifth_frames=" ".join(map(str, baseline_tail_ids)),
                max_paired_lpips_increase=max(lpips_delta)[0], max_paired_lpips_increase_frame=max(lpips_delta)[1],
                color_pass=bool((delta_lpips <= -.10 and delta_psnr >= -.2) or
                                (delta_psnr >= 1. and delta_lpips <= .02)),
                tail_pass=bool(tail <= .05), coverage_pass=bool(coverage >= -.01),
                common_depth_pass=bool(p50 is not None and p90 is not None and p50 <= .10 and p90 <= .10))


def joint(summaries, deltas, base, candidate):
    groups = {arm: [row for row in summaries if row["arm"] == arm and row["block"] == 0]
              for arm in (base, candidate)}
    fields = (*RGB_FIELDS, *[f"center_{key}" for key in RGB_FIELDS],
              "coverage", "common_coverage", "common_z_p50_m", "common_z_p90_m", "own_worst_fifth_lpips")
    both = {arm: {key: mean(groups[arm], key) for key in fields} for arm in groups}
    r0, child = both[base], both[candidate]
    psnr = child["psnr_db"] - r0["psnr_db"]
    lpips = child["lpips_alex"] / r0["lpips_alex"] - 1
    coverage = child["coverage"] - r0["coverage"]
    p50 = child["common_z_p50_m"] / r0["common_z_p50_m"] - 1
    p90 = child["common_z_p90_m"] / r0["common_z_p90_m"] - 1
    tail = mean(deltas, "paired_tail_lpips") / mean(deltas, "baseline_tail_lpips") - 1
    gating = dict(color_pass=bool((lpips <= -.10 and psnr >= -.2) or (psnr >= 1. and lpips <= .02)),
                  tail_pass=bool(tail <= .05), coverage_pass=bool(coverage >= -.01),
                  common_depth_pass=bool(p50 <= .10 and p90 <= .10))
    comparison = dict(psnr_delta_db=psnr, lpips_rel_delta=lpips,
                      lpips_abs_delta=child["lpips_alex"] - r0["lpips_alex"],
                      coverage_delta=coverage, common_p50_rel_delta=p50, common_p90_rel_delta=p90,
                      worst_baseline_fifth_lpips_rel_delta=tail,
                      worst_baseline_fifth_n=sum(row["worst_baseline_fifth_n"] for row in deltas), **gating)
    return dict(weights={"legacy": .5, "extra": .5}, metrics=both, comparison=comparison,
                frames=sum(row["frames"] for row in deltas), gates_pass=all(gating.values()))


def registered(cache, survey, split, frame):
    path = cache / split / f"{frame:03d}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            return data["rgb"], data["depth"], data["mask"]
    truth = survey.rgb(frame, WIDTH, HEIGHT)
    depth, measured = survey.registered_depth(frame, WIDTH, HEIGHT)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Shared CPU cache can be populated by multiple evaluations.
    import os
    temp = path.with_suffix(f".{os.getpid()}.npz")
    np.savez_compressed(temp, rgb=truth, depth=depth, mask=measured)
    temp.replace(path)
    return truth, depth, measured


def roi_result(rois, measure, truth, images, role, frame, diagnostics):
    rois.append(("中心", CENTER, measure(truth[region(CENTER)], [image[region(CENTER)] for image in images])))
    for entry in diagnostics["known_views"].get(role, {}).get(f"{frame:03d}", {}).get("crops", []):
        bounds = tuple(2 * i for i in entry["xyxy"])
        crop = region(bounds)
        rois.append((entry["label"], bounds, measure(truth[crop], [image[crop] for image in images])))


@torch.inference_mode()
def run(arm, candidate, output, baseline, base_label, device, train_plates=None):
    started = perf_counter()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    old = old_survey()
    dev = dev_surveys(old)
    freeze_file = RUN / "audit/split.json"
    freeze = read(freeze_file)
    diagnostics = read(DIAGNOSTICS)
    if freeze["train_ids"] != old.train.tolist() or digest(DIAGNOSTICS) != freeze["diagnostics_sha256"]:
        raise ValueError("Finalized dev/ROI freeze changed")
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        if free < 2100 * 2**20:
            raise RuntimeError("LPIPS GPU score requires 2100 MiB after CUDA context")
        torch.cuda.set_per_process_memory_fraction(min(free - 550 * 2**20, 2800 * 2**20) / total)
    net = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).eval().to(device)
    measure = native_rgb_meter(net, device)
    output.mkdir(parents=True, exist_ok=True)
    render_records = [read(path / "render_receipt.json") for path in (baseline, candidate)]
    all_rows, roi_rows, summaries, deltas = [], [], [], []
    for split, survey in dev.items():
        camera_sha = digest(survey.path / "survey.npz")
        frame_blocks = {idx: int(block) for block, ids in freeze["dev"][split]["frame_ids"].items() for idx in ids}
        if set(frame_blocks) != set(survey.holdout.tolist()):
            raise ValueError("Time block roster differs from the historical dev roster")
        available = render_records[-1]["frames"][split]
        if not available or not set(available) <= set(frame_blocks):
            raise ValueError("Candidate render crossed frozen dev limit")
        for receipt in render_records:
            if (receipt["resolution"] != [WIDTH, HEIGHT] or
                    receipt["camera_sha256"][split] != camera_sha or
                    receipt["K_opencv"] != old.K.tolist() or not set(available) <= set(receipt["frames"][split])):
                raise ValueError("Mismatched dev renders")
        groups = {name: defaultdict(list) for name in (base_label, arm)}
        for frame in available:
            block = frame_blocks[frame]
            truth8, sensor_z, measured = registered(TRAINING / "dev_cache", survey, split, frame)
            truth = truth8.astype(np.float32) / 255
            rgb, z, alpha = zip(*(load(path, split, frame) for path in (baseline, candidate)), strict=True)
            own = [measured & (a >= .6) & (d > 0) for d, a in zip(z, alpha, strict=True)]
            common = own[0] & own[1]
            result = measure(truth, rgb)
            rois = []
            roi_result(rois, measure, truth, rgb, split, frame, diagnostics)
            for n, label in enumerate((base_label, arm)):
                own_z = np.abs(z[n][own[n]] - sensor_z[own[n]])
                common_z = np.abs(z[n][common] - sensor_z[common])
                row = dict(arm=label, split=split, frame_id=int(frame), block=block,
                           rgb_s=float(survey.rows[frame]["rgb_s"]), measured_pixels=int(measured.sum()),
                           **result[n], **{f"center_{key}": value for key, value in rois[0][2][n].items()},
                           coverage=int(own[n].sum())/int(measured.sum()),
                           common_coverage=int(common.sum())/int(measured.sum()),
                           **scalar_depth("own_z", own_z), **scalar_depth("common_z", common_z))
                groups[label][block].append((row, own_z, common_z))
                all_rows.append(row)
                for name, box, scores in rois:
                    roi_rows.append(dict(split=split, frame_id=frame, arm=label, label=name,
                                         xyxy=" ".join(map(str, box)), **scores[n]))
        for block in (0, *sorted(set(frame_blocks[i] for i in available))):
            pair_rows, aggregate = [], []
            for label in (base_label, arm):
                values = groups[label][block] if block else [sample for block_data in groups[label].values() for sample in block_data]
                rows, own_errors, pair_errors = zip(*values, strict=True)
                stat = summary(label, split, block, rows, np.concatenate(own_errors), np.concatenate(pair_errors))
                summaries.append(stat)
                pair_rows.extend(rows)
                aggregate.append(stat)
            deltas.append(pairs(pair_rows, base_label, arm, *aggregate))
        print(f"{arm} {split}: {len(available)} evaluated cameras, {perf_counter()-started:.1f}s", flush=True)

    if train_plates:
        for frame in TRAIN_VIEWS:
            if frame not in old.train_set:
                raise ValueError("A diagnostic training camera was outside the roster")
            truth = old.rgb(frame, WIDTH, HEIGHT).astype(np.float32) / 255
            images = [load(path, "train", frame)[0] for path in train_plates]
            rois = []
            roi_result(rois, measure, truth, images, "train", frame, diagnostics)
            for n, label in enumerate((base_label, arm)):
                for name, box, scores in rois:
                    roi_rows.append(dict(split="train", frame_id=frame, arm=label, label=name,
                                         xyxy=" ".join(map(str, box)), **scores[n]))
    write(output / "per_frame.csv", all_rows)
    write(output / "roi.csv", roi_rows)
    write(output / "summary.csv", summaries)
    write(output / "paired.csv", deltas)
    full = all(len(render_records[-1]["frames"][split]) == 91 for split in dev)
    split_deltas = [row for row in deltas if row["block"] == 0]
    gate = full and all(all(row[key] for key in ("color_pass", "tail_pass", "coverage_pass", "common_depth_pass"))
                        for row in split_deltas)
    joint_result = joint(summaries, split_deltas, base_label, arm)
    dump(output / "evaluation.json", {
        "arm": arm, "baseline": base_label, "full_development_evaluation": full,
        "passes_numeric_development_gate": full and joint_result["gates_pass"],
        "passes_all_splits_individually": gate, "deltas": split_deltas,
        "equal_weight_joint": joint_result,
        "resolution": [WIDTH, HEIGHT], "split_sha256": digest(freeze_file), "diagnostics_sha256": digest(DIAGNOSTICS),
        "model_selection_protocol_sha256": digest(REPO / "study/phase10/protocol.json"),
        "render_receipts_sha256": [digest(path / "render_receipt.json") for path in (baseline, candidate)],
        "lpips_alex_weights_sha256": digest(Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth"),
        "lpips_alex_learned_sha256": digest(Path(__import__("torchmetrics").__file__).parent /
                                           "functional/image/lpips_models/alex.pth"),
        "rgb": "Native sRGB without pose, alignment, crops or exposure correction except labeled crop metrics.",
        "common_depth": "Per comparison, sensor registration mask and both positive z with alpha >= 0.6. Pixels pooled by group.",
        "tail": "Mean candidate LPIPS on the baseline's highest LPIPS ceil(n*0.20) cameras in each group; output records the denominator and IDs.",
        "device": device, "seconds": perf_counter()-started,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, default=TRAINING / "references/R0")
    parser.add_argument("--base-label", default="R0")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--train-plates", type=Path, nargs=2)
    args = parser.parse_args()
    run(args.arm, args.candidate, args.output, args.baseline, args.base_label, args.device, args.train_plates)
