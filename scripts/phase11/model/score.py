"""Score paired Phase XI H2 native-resolution renders on CPU."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import torchmetrics
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from recon.io.common import dump
from scripts.phase9.visual.input_data import digest
from scripts.phase10.training.inputs import HEIGHT, REPO, WIDTH, dev_surveys, old_survey, read
from scripts.phase10.training.score_dev import RGB_FIELDS, load, mean, native_rgb_meter, region, scalar_depth, write
from scripts.phase10.training.verify_export import compare
from .render import MODES, PROTOCOL, verify


def open_receipt(path, mode, scope, model):
    receipt = read(path / "render_receipt.json")
    if (receipt["rasterize_mode"] != mode or receipt["model"] != model or
            receipt["scope"] != scope or receipt["sh_degree"] != 3):
        raise ValueError(f"Mismatched H2 render identity: {path}")
    return receipt


def read_frame(folder, receipt, split, idx):
    item = receipt["outputs"][f"{split}_{idx:03d}"]
    verify(folder / item["file"], item["sha256"])
    return load(folder, split, idx)


def reduce_arm(rows, own_errors, shared_errors, robust_tail):
    full_depth = scalar_depth("own_z", np.concatenate(own_errors))
    common_depth = scalar_depth("common_z", np.concatenate(shared_errors))
    measured = sum(row["measured_pixels"] for row in rows)
    tail_rows = [row for row in rows if row["frame"] in robust_tail]
    return {
        "frames": len(rows), "rgb_pixels": len(rows) * WIDTH * HEIGHT, "measured_pixels": measured,
        **{field: mean(rows, field) for field in (*RGB_FIELDS, *(f"center_{key}" for key in RGB_FIELDS))},
        **full_depth, **common_depth,
        "coverage": full_depth["own_z_pixels"] / measured,
        "common_coverage": common_depth["common_z_pixels"] / measured,
        "fixed_tail_lpips": mean(tail_rows, "lpips_alex"), "fixed_tail_n": len(tail_rows),
    }


def contrast(base, candidate):
    return {
        "psnr_delta_db": candidate["psnr_db"] - base["psnr_db"],
        "ssim_delta": candidate["ssim"] - base["ssim"],
        "lpips_rel_delta": candidate["lpips_alex"] / base["lpips_alex"] - 1,
        "center_lpips_rel_delta": candidate["center_lpips_alex"] / base["center_lpips_alex"] - 1,
        "coverage_delta_percentage_points": 100 * (candidate["coverage"] - base["coverage"]),
        "common_p50_rel_delta": candidate["common_z_p50_m"] / base["common_z_p50_m"] - 1,
        "common_p90_rel_delta": candidate["common_z_p90_m"] / base["common_z_p90_m"] - 1,
        "fixed_tail_lpips_rel_delta": candidate["fixed_tail_lpips"] / base["fixed_tail_lpips"] - 1,
    }


def sign_summary(rows, key):
    values = np.array([r[key] for r in rows])
    return {"positive": int((values > 0).sum()), "negative": int((values < 0).sum()),
            "equal": int((values == 0).sum()),
            "p05_p50_p95": np.percentile(values, [5, 50, 95]).tolist()}


def gate(delta, named_roi_relative, protocol):
    limits = protocol["model"]
    lp, ps = delta["lpips_rel_delta"], delta["psnr_delta_db"]
    first, second = limits["primary_any"]
    depth_limit = limits["common_depth_p50_p90_increase_relative_max"]
    return {
        "color": bool((lp <= -first["lpips_reduction_relative_min"] and ps >= first["psnr_change_db_min"]) or
                      (ps >= second["psnr_change_db_min"] and lp <= second["lpips_increase_relative_max"])),
        "p50": delta["common_p50_rel_delta"] <= depth_limit,
        "p90": delta["common_p90_rel_delta"] <= depth_limit,
        "coverage": delta["coverage_delta_percentage_points"] >= -limits["individual_coverage_drop_percentage_points_max"],
        "roi": named_roi_relative <= limits["named_roi_mean_lpips_increase_relative_max"],
    }


@torch.inference_mode()
def run(work, checkpoint, ply, output, classic_comparison=None):
    start = perf_counter()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    protocol = read(PROTOCOL)
    allowed = (work / protocol["run"] / "model").resolve()
    if not output.resolve().is_relative_to(allowed):
        raise ValueError(f"Score output must live below {allowed}")
    if classic_comparison:
        base, candidate = classic_comparison
        render_paths = [base.resolve(), candidate.resolve()]
        labels = tuple(read(path / "render_receipt.json")["model"] for path in render_paths)
        if len(set(labels)) != 2 or not set(labels) <= {"H2-50k", "H2+2k-control", "H2+2k-candidate"}:
            raise ValueError("Unrecognized Phase XI continuation arm identity")
        modes, models = ("classic", "classic"), labels
    else:
        labels = MODES
        render_paths = [checkpoint / mode for mode in MODES]
        modes, models = MODES, ("H2-50k", "H2-50k")
    roots = dict(zip(labels, render_paths, strict=True))
    print(f"Input work root: {work}; render inputs: {roots}; PLY readback: {ply}; output: {output}", flush=True)
    old = old_survey()
    net = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).eval().cpu()
    measure = native_rgb_meter(net, "cpu")
    source = protocol["sources"]["model_scorer"]
    verify(REPO / source["path"], source["sha256"])
    source = protocol["sources"]["split"]
    verify(work / source["path"], source["sha256"])
    source = protocol["sources"]["model_per_view"]
    verify(work / source["path"], source["sha256"])
    receipts = {label: open_receipt(path, mode, "dev", model)
                for label, path, mode, model in zip(labels, render_paths, modes, models, strict=True)}
    if not classic_comparison and len({receipt["asset_sha256"] for receipt in receipts.values()}) != 1:
        raise ValueError("M1 requires common checkpoint")
    output.mkdir(parents=True, exist_ok=True)
    if not classic_comparison:
        for mode in MODES:
            receipt = open_receipt(ply / mode, mode, "d1", "H2-50k")
            for split, roster in receipt["frames"].items():
                for idx in roster:
                    read_frame(ply / mode, receipt, split, idx)
                    if receipt["c2w"][split][str(idx)] != receipts[mode]["c2w"][split][str(idx)]:
                        raise ValueError(f"Checkpoint and PLY pose differ at {split}/{idx}")
            compare(checkpoint / mode, ply / mode, output / f"reopen_{mode}.json")

    all_rows = []
    all_pairs = []
    roi_rows = []
    reductions = {}
    diagnostics = protocol["diagnostic"]
    for split, survey in dev_surveys(old).items():
        block_map = {idx: int(block) for block, ids in protocol["data"]["dev_blocks"][split].items() for idx in ids}
        tail = diagnostics["model_tail_by_split"][split]
        camera_sha = digest(survey.path / "survey.npz")
        for receipt in receipts.values():
            if (list(block_map) != receipt["frames"][split] or receipt["camera_sha256"][split] != camera_sha or
                    receipt["K_opencv"] != old.K.tolist() or receipt["resolution"] != [WIDTH, HEIGHT]):
                raise ValueError(f"Render receipt does not match frozen {split} cameras")
        collected = {label: ([], [], []) for label in labels}
        split_pairs = []
        for idx in block_map:
            if any(receipt["c2w"][split][str(idx)] != survey.rgb_poses[idx].tolist() for receipt in receipts.values()):
                raise ValueError(f"Mismatched optical c2w at {split}/{idx}")
            truth = survey.rgb(idx, WIDTH, HEIGHT).astype(np.float32) / 255
            sensor_z, measured = survey.registered_depth(idx, WIDTH, HEIGHT)
            rgb, z, alpha = zip(*(read_frame(roots[label], receipts[label], split, idx) for label in labels), strict=True)
            own = [measured & (a >= .6) & (d > 0) for d, a in zip(z, alpha, strict=True)]
            shared = own[0] & own[1]
            base_fields = dict(split=split, frame=idx, block=block_map[idx],
                               measured_pixels=int(measured.sum()), fixed_h2_tail=idx in tail)
            crops = [("center", diagnostics["center_xyxy"])]
            if split == "extra":
                entry = diagnostics["regions_xyxy_320"].get(f"{idx:03d}", {})
                scale = diagnostics["named_roi_scale"]
                crops.extend((item["label"], [x * scale for x in item["xyxy"]]) for item in entry.get("crops", []))
            scored = measure(truth, rgb)
            center = None
            for label, box in crops:
                crop = region(box)
                scores = measure(truth[crop], [image[crop] for image in rgb])
                for mode, score in zip(labels, scores, strict=True):
                    roi_rows.append(dict(split=split, frame=idx, roi=label, xyxy=" ".join(map(str, box)), mode=mode,
                                         rgb_pixels=truth[crop].shape[0] * truth[crop].shape[1], **score))
                if label == "center":
                    center = scores
            rows = []
            for n, mode in enumerate(labels):
                err_own = np.abs(z[n][own[n]] - sensor_z[own[n]])
                err_shared = np.abs(z[n][shared] - sensor_z[shared])
                row = dict(**base_fields, mode=mode, rgb_pixels=WIDTH * HEIGHT, **scored[n],
                           **{f"center_{key}": value for key, value in center[n].items()},
                           **scalar_depth("own_z", err_own), **scalar_depth("common_z", err_shared),
                           coverage=own[n].sum().item() / measured.sum().item(),
                           common_coverage=shared.sum().item() / measured.sum().item())
                for values, item in zip(collected[mode], (row, err_own, err_shared), strict=True):
                    values.append(item)
                rows.append(row)
            all_rows.extend(rows)
            first, second = rows
            keys = (*RGB_FIELDS, "center_lpips_alex", "coverage", "common_z_p50_m", "common_z_p90_m")
            split_pairs.append(dict(**base_fields, common_pixels=first["common_z_pixels"],
                                    **{f"{key}_delta": second[key] - first[key] for key in keys}))

        reduced = {mode: reduce_arm(*collected[mode], tail) for mode in labels}
        blocks = {}
        for block in sorted(set(block_map.values())):
            block_rows = [row for row in split_pairs if row["block"] == block]
            blocks[str(block)] = {"n": len(block_rows), **{key: mean(block_rows, key)
                                 for key in ("psnr_db_delta", "ssim_delta", "lpips_alex_delta")}}
        reductions[split] = dict(metrics=reduced, contrast=contrast(*reduced.values()), blocks=blocks,
                                 per_view={key: sign_summary(split_pairs, key)
                                           for key in ("psnr_db_delta", "ssim_delta", "lpips_alex_delta")})
        all_pairs.extend(split_pairs)
        print(f"Scored {split} {len(block_map)} paired cameras at {perf_counter() - start:.1f}s", flush=True)

    average_fields = (*RGB_FIELDS, "center_lpips_alex", "coverage", "common_coverage",
                      "common_z_p50_m", "common_z_p90_m", "fixed_tail_lpips")
    joint = {mode: {key: mean([entry["metrics"][mode] for entry in reductions.values()], key)
                    for key in average_fields} for mode in labels}
    delta = contrast(*joint.values())
    named = {mode: [row for row in roi_rows if row["mode"] == mode and row["roi"] != "center"] for mode in labels}
    if any(len(rows) != 8 for rows in named.values()):
        raise ValueError("Expected eight frozen named crops per arm")
    named_average = {mode: mean(rows, "lpips_alex") for mode, rows in named.items()}
    roi_delta = named_average[labels[1]] / named_average[labels[0]] - 1
    gates = gate(delta, roi_delta, protocol)
    write(output / "per_frame.csv", all_rows)
    write(output / "paired.csv", all_pairs)
    write(output / "roi.csv", roi_rows)
    dump(output / "summary.json", {
        "candidate": labels[1], "baseline": labels[0], "model": "H2-50k",
        "pairs": len(all_pairs), "rgb_pixels_per_view": WIDTH * HEIGHT, "resolution": [WIDTH, HEIGHT],
        "splits": reductions, "weights": {"extra": .5, "legacy": .5},
        "joint": joint, "contrast": delta, "named_roi_mean_lpips": named_average, "named_roi_lpips_rel_delta": roi_delta,
        "numeric_gates": gates, "passes_numeric_gate": len(all_pairs) == 182 and all(gates.values()),
        "devices": {"score": "cpu", "torch_threads": 4}, "seconds": perf_counter() - start,
        "protocol_sha256": digest(PROTOCOL), "historical_scorer_sha256": protocol["sources"]["model_scorer"]["sha256"],
        "lpips_alex_weights_sha256": digest(Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth"),
        "lpips_alex_learned_sha256": digest(Path(torchmetrics.__file__).parent / "functional/image/lpips_models/alex.pth"),
        "render_receipts_sha256": {label: digest(path / "render_receipt.json") for label, path in roots.items()},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--ply", type=Path)
    parser.add_argument("--classic-pair", type=Path, nargs=2, metavar=("REFERENCE", "CANDIDATE"))
    args = parser.parse_args()
    if not args.classic_pair and not (args.checkpoint and args.ply):
        parser.error("Choose a classic continuation comparison or both M1 render directories")
    run(args.work.resolve(), args.checkpoint, args.ply, args.output.resolve(), args.classic_pair)
