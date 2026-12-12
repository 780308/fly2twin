"""Read historical optimizer state and assess frozen training source renders."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr

from recon.io.common import dump
from scripts.phase9.visual.input_data import digest
from scripts.phase10.training.inputs import HEIGHT, WIDTH, old_survey, read
from scripts.phase10.training.score_dev import write
from .render import BASELINE, PROTOCOL, verify


def percentiles(x):
    if len(x) == 0:
        return None
    return dict(zip(("p00", "p05", "p50", "p90", "p95", "p99", "p100"),
                    np.percentile(x, [0, 5, 50, 90, 95, 99, 100]).tolist(), strict=True))


def optimizer_statistics(checkpoint):
    splats = checkpoint["splats"]
    strategy = checkpoint["strategy_state"]
    count = strategy["count"].numpy()
    gradients = strategy["grad2d"].numpy()
    sampled = count > 0
    average = gradients[sampled] / count[sampled]
    scale = splats["scales"].exp().numpy()
    opacity = splats["opacities"].sigmoid().numpy()
    return {
        "iteration": checkpoint["iteration"], "gaussians": len(scale),
        "refine_stop_iter": checkpoint["config"]["strategy"]["refine_stop_iter"],
        "max_axis_sigma_m": percentiles(scale.max(axis=1)),
        "min_axis_sigma_m": percentiles(scale.min(axis=1)),
        "opacity": percentiles(opacity), "raster_projection_count": percentiles(count),
        "gaussians_with_projection_samples": int(sampled.sum()),
        "gaussians_above_classic_grow_grad2d_threshold_0p0002": int((average > .0002).sum()),
        "mean_projected_gradient_among_sampled": percentiles(average),
        "image_update_visits": percentiles(np.asarray(checkpoint["visits"])),
    }


def source_statistics(root, layout, atlas, old, output):
    rendered = read(root / "render_receipt.json")
    if rendered["rasterize_mode"] != "classic" or rendered["scope"] != "sources":
        raise ValueError("Training diagnostic requires the classic full resolution image set")
    layout_sha = digest(layout)
    if rendered["layout_sha256"] != layout_sha:
        raise ValueError("Source layout identity differs")
    proof = read(atlas.with_suffix(".json"))
    if proof["model_sha256"] != rendered["asset_sha256"]:
        raise ValueError("Historical atlas used another Gaussian model")
    verify(atlas, proof["atlas_sha256"])
    atlas_bgr = cv2.imread(str(atlas), cv2.IMREAD_COLOR)
    rows = []
    for source in read(layout)["selected"]:
        idx, slot = source["frame"], source["slot"]
        record = rendered["outputs"][f"train_{idx:03d}"]
        path = root / record["file"]
        verify(path, record["sha256"])
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image.shape != (HEIGHT, WIDTH, 3) or idx not in old.train_set:
            raise ValueError("Unexpected train RGB shape or frame")
        truth = old.rgb(idx, WIDTH, HEIGHT)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        residual = np.abs(image_rgb.astype(np.float32) - truth) / 255
        gray = cv2.cvtColor(truth, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        strength = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
        strong = strength >= np.quantile(strength, .9)
        if slot < 30:
            left, top, w, h = slot % 6 * 644, slot // 6 * 484, 640, 480
        else:
            i = slot - 30
            left, top, w, h = i % 12 * 324, 2420 + i // 12 * 244, 320, 240
        reference = atlas_bgr[top + 2:top + 2 + h, left + 2:left + 2 + w]
        scaled = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        difference = np.abs(scaled.astype(np.int16) - reference)
        rows.append({"frame": idx, "slot": slot, "historical_width": w,
                     "gsplat_projected_gaussians": record["positive_projection_radii"],
                     "low_alpha_fraction": record["low_alpha_pixels"] / (WIDTH * HEIGHT),
                     "rgb_mae": float(residual.mean()), "high_gradient_rgb_mae": float(residual[strong].mean()),
                     "high_gradient_threshold": float(np.quantile(strength, .9)),
                     "new_to_historical_slot_max_abs_u8": int(difference.max()),
                     "new_to_historical_slot_changed_pixels": int(np.any(difference != 0, axis=2).sum()),
                     "new_to_historical_slot_pixels": w * h})
    write(output, rows)
    return {
        "frames": len(rows), "full_resolution": [WIDTH, HEIGHT],
        "render_receipt_sha256": digest(root / "render_receipt.json"), "layout_sha256": layout_sha,
        "historical_atlas_sha256": proof["atlas_sha256"],
        "slot_roundtrip_max_abs_u8": max(row["new_to_historical_slot_max_abs_u8"] for row in rows),
        "slot_roundtrip_pixels": sum(row["new_to_historical_slot_pixels"] for row in rows),
        "slot_roundtrip_changed_pixels": sum(row["new_to_historical_slot_changed_pixels"] for row in rows),
        "worst_high_gradient_mae_frames": sorted(rows, key=lambda row: -row["high_gradient_rgb_mae"])[:5],
        "distributions": {key: percentiles(np.array([row[key] for row in rows])) for key in
                          ("gsplat_projected_gaussians", "low_alpha_fraction", "rgb_mae", "high_gradient_rgb_mae")},
        "descriptive_spearman": {
            key: float(spearmanr([row[key] for row in rows], [row["high_gradient_rgb_mae"] for row in rows]).statistic)
            for key in ("gsplat_projected_gaussians", "low_alpha_fraction") if
            len({row[key] for row in rows}) > 1
        },
    }


def run(work, source_root, output, r0_sources):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    protocol = read(PROTOCOL)
    allowed = (work / protocol["run"] / "model").resolve()
    if not output.resolve().is_relative_to(allowed):
        raise ValueError(f"Output must live below {allowed}")
    baseline = read(BASELINE)["models"]["H2-50k"]["checkpoint"]
    last = work / baseline["path"]
    history = last.parent.parent.parent
    early = last.with_name("checkpoint_014000.pt")
    layout = work / protocol["sources"]["source_assignment"]["path"]
    atlas = history / "display/M-GS-new.png"
    print(f"Input work root: {work}; model state: {early}, {last}; sources: {source_root}; output: {output}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    verify(last, baseline["sha256"])
    checkpoints = {}
    for path in (early, last):
        ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        checkpoints[path.name] = optimizer_statistics(ckpt) | {"sha256": digest(path)}
    topology = read(last.with_name("topology.json"))
    hits = [row for row in topology if row.get("growth_skipped_at_cap", 0) > 0]
    cost = read(history / "training/summary/cost.json")
    segments = [row["row"] for row in cost["fit_segments"] if "/H2-seed42/" in row["path"] and not row["trial"]]
    source_summary = source_statistics(source_root, layout, atlas, old_survey(), output / "train_sources.csv")
    historical_control = None
    if r0_sources:
        diagnostic = source_statistics(r0_sources, layout, atlas.with_name("M-GS-old.png"),
                                       old_survey(), output / "train_sources_R0.csv")
        keys = ("frames", "full_resolution", "render_receipt_sha256", "layout_sha256", "historical_atlas_sha256",
                "slot_roundtrip_max_abs_u8", "slot_roundtrip_pixels", "slot_roundtrip_changed_pixels")
        historical_control = {key: diagnostic[key] for key in keys}
    dump(output / "train_diagnostic.json", {
        "trained_candidate_started": False,
        "checkpoints": checkpoints,
        "historical_topology": {
            "sha256": digest(last.with_name("topology.json")), "events": len(topology),
            "events_with_skipped_growth": len(hits), "first_skipped_growth_iteration": hits[0]["iteration"],
            "last_refinement_event": topology[-1]["iteration"],
            "growth_candidate_events_skipped_sum": sum(row["growth_skipped_at_cap"] for row in hits),
            "growth_candidate_events_sum": sum(row.get("growth_candidates", 0) for row in topology),
            "note": "Candidate-events can count the same Gaussian more than once.",
        },
        "source_camera_diagnostic": source_summary,
        "r0_source_roundtrip": historical_control,
        "historical_torch_peak_reserved_mib": max(row["peak_reserved_mib"] for row in segments),
        "historical_metric_smooth_l1_weight": read(last.with_name("config.json"))["metric_smooth_l1_weight"],
        "measurement_scope": "Strategy accumulators are updated only before refine_stop_iter; the state saved at 50000 retains "
                             "earlier accumulators while its fitted 3D scales and opacities are current. Projection counts precede "
                             "occlusion. The 102 atlas sources are a selected training subset.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "sources", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--r0-sources", type=Path)
    args = parser.parse_args()
    run(args.work.resolve(), args.sources.resolve(), args.output.resolve(), args.r0_sources)
