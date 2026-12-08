"""Summarize registered paired Windsor holdouts and continuity from real reopen receipts."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from functools import lru_cache

import cv2
import matplotlib.pyplot as plt
import numpy as np
from diagnose import BOXES, label as panel_label, metric_rows


HERE = Path(__file__).resolve().parent
WORK = HERE.parents[3].parent / "fly2twin_work"
PHASE = WORK / "phase4_20261208"
M7 = WORK / "phase2_20261201/m7_video_01"
KEYS = ("psnr", "ssim", "lpips_alex")
HIST_TAIL = [2623, 908, 1541, 1389, 1068]


ARMS = {
    "M7 historical 512 2k": (PHASE / "w_m7_reopen", M7 / "asset", M7 / "asset", 2_000, 42, 512),
    "512 2k seed42": (PHASE / "w1_windsor_512_s42_r2/checkpoints/step-02000", None,
                      PHASE / "w1_windsor_512_s42_r2", 2_000, 42, 512),
    "512 8k seed42": (PHASE / "w1_windsor_512_s42_r2/checkpoints/step-08000", None,
                      PHASE / "w1_windsor_512_s42_r2", 8_000, 42, 512),
    "512 15k seed42": (PHASE / "w1_windsor_512_s42_r2", None, PHASE / "w1_windsor_512_s42_r2", 15_000, 42, 512),
    "1024 15k seed42": (PHASE / "w2_windsor_1024_s42", None, PHASE / "w2_windsor_1024_s42", 15_000, 42, 1024),
    "512 15k seed43": (PHASE / "w2_windsor_512_s43", None, PHASE / "w2_windsor_512_s43", 15_000, 43, 512),
    "1024 15k seed43": (PHASE / "w2_windsor_1024_s43", None, PHASE / "w2_windsor_1024_s43", 15_000, 43, 1024),
    "M7 strict 512 2k": (PHASE / "w_m7_strict_replay", PHASE / "w_m7_strict_replay/asset",
                          PHASE / "w_m7_strict_replay/asset", 2_000, 42, 512),
    "512 2k seed43 steps": (PHASE / "w1_windsor_512_s43_steps/checkpoints/step-02000", None,
                            PHASE / "w1_windsor_512_s43_steps", 2_000, 43, 512),
    "512 8k seed43 steps": (PHASE / "w1_windsor_512_s43_steps/checkpoints/step-08000", None,
                            PHASE / "w1_windsor_512_s43_steps", 8_000, 43, 512),
    "512 15k seed43 steps": (PHASE / "w1_windsor_512_s43_steps", None,
                             PHASE / "w1_windsor_512_s43_steps", 15_000, 43, 512),
    "512 2k seed43 clean": (PHASE / "w1_windsor_512_s43_steps_clean/checkpoints/step-02000", None,
                            PHASE / "w1_windsor_512_s43_steps_clean", 2_000, 43, 512),
    "512 8k seed43 clean": (PHASE / "w1_windsor_512_s43_steps_clean/checkpoints/step-08000", None,
                            PHASE / "w1_windsor_512_s43_steps_clean", 8_000, 43, 512),
    "512 15k seed43 clean": (PHASE / "w1_windsor_512_s43_steps_clean", None,
                             PHASE / "w1_windsor_512_s43_steps_clean", 15_000, 43, 512),
}
PAIRS = [
    ("M7 historical 512 2k", "512 2k seed42", "2k replay minus historical"),
    ("M7 historical 512 2k", "M7 strict 512 2k", "strict 2k minus historical"),
    ("512 2k seed42", "M7 strict 512 2k", "strict 2k minus 15k prefix"),
    ("512 2k seed42", "512 8k seed42", "8k minus 2k"),
    ("512 8k seed42", "512 15k seed42", "15k minus 8k"),
    ("512 2k seed42", "512 15k seed42", "15k minus 2k"),
    ("M7 historical 512 2k", "512 15k seed42", "512 15k minus historical"),
    ("M7 historical 512 2k", "1024 15k seed42", "1024 15k minus historical"),
    ("512 15k seed42", "1024 15k seed42", "1024 minus 512 seed42"),
    ("512 15k seed43", "1024 15k seed43", "1024 minus 512 seed43"),
    ("512 2k seed43 steps", "512 8k seed43 steps", "seed43 steps 8k minus 2k"),
    ("512 8k seed43 steps", "512 15k seed43 steps", "seed43 steps 15k minus 8k"),
    ("512 2k seed43 steps", "512 15k seed43 steps", "seed43 steps 15k minus 2k"),
    ("512 15k seed43", "512 15k seed43 steps", "seed43 extra minus official 15k"),
    ("512 2k seed43 clean", "512 8k seed43 clean", "seed43 clean 8k minus 2k"),
    ("512 8k seed43 clean", "512 15k seed43 clean", "seed43 clean 15k minus 8k"),
    ("512 2k seed43 clean", "512 15k seed43 clean", "seed43 clean 15k minus 2k"),
    ("512 15k seed43", "512 15k seed43 clean", "seed43 clean minus official 15k"),
]


def rows(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def json_read(path):
    return json.loads(path.read_text())


def table(path, content):
    if not content:
        return
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=content[0])
        writer.writeheader()
        writer.writerows(content)


def record_resources(out):
    stages = []
    for run in sorted(PHASE.glob("w*")):
        for receipt in sorted(run.rglob("*-resource.json")):
            record = json_read(receipt)
            admission = record["gpu_admission"] or {}
            if "wall_seconds" not in record:
                continue
            ended = record.get("ended_unix", receipt.stat().st_mtime)
            began = record.get("started_unix", ended-record["wall_seconds"])
            def date(timestamp):
                return datetime.fromtimestamp(timestamp, timezone.utc).isoformat(timespec="milliseconds")
            logfile = receipt.with_name(receipt.name.replace("-resource.json", ".log"))
            stages.append(dict(run=str(receipt.parent.relative_to(PHASE)), stage=record["stage"],
                estimated_started_utc=date(began), receipt_written_utc=date(ended),
                wall_seconds=record["wall_seconds"], exit_code=record["exit_code"], failure=record["failure"],
                supervisor_exit_code=record.get("supervisor_exit_code"),
                last_gpu_sample_seconds=record.get("resource_sampled_until_seconds"),
                gpu_uuid=admission.get("uuid"), driver=admission.get("driver"),
                temperature_start_c=admission.get("temperature_c"), temperature_max_c=record["maximum_temperature_c"],
                free_start_mib=admission.get("free_mib"), free_min_mib=record["minimum_free_mib"],
                command_json=json.dumps(record["argv"]), log=str(logfile), receipt=str(receipt)))
    table(out, stages)


@lru_cache(maxsize=32)
def quality(label, width):
    folder = ARMS[label][0] / f"evaluation/ply-{width}"
    summary = json_read(folder / "quality.json")
    by_id = {int(row["frame_id"]): {key: float(row[key]) for key in KEYS} for row in rows(folder / "views.csv")}
    if len(by_id) != 22 or summary["evaluation_resolution"] != [width, {512: 288, 1024: 576}[width]]:
        raise ValueError(f"Unregistered evaluation grid or split: {folder}")
    return summary, by_id


def series(label):
    root, historical, run, steps, seed, train_w = ARMS[label]
    curve = rows(run / "train/curve.csv")
    first_update_seconds = float(curve[0]["seconds"])
    if historical is None:
        timing = next(row for row in curve if int(row["step"]) == steps)
    else:
        stats = json_read(run / "train/train_stats.json")
        timing = dict(seconds=stats["train_seconds"], gaussians=stats["final_gaussians"],
                      peak_allocated_gib=stats["peak_allocated_gib"], peak_reserved_gib=stats["peak_reserved_gib"])
    summary = []
    views = []
    for eval_w in (512, 1024):
        receipt, by_id = quality(label, eval_w)
        meta = dict(model=label, training_width=train_w, seed=seed, steps=steps, evaluation_width=eval_w)
        summary.append(dict(
            **meta, **{f"{metric}_{stat}": receipt["metrics"][metric][stat]
                       for metric in KEYS for stat in ("mean", "median", "p10", "p90", "worst_5_mean")},
            worst_psnr_frame=receipt["worst_5_psnr"][0]["frame_id"],
            worst_psnr=receipt["worst_5_psnr"][0]["psnr"],
            frame2623_psnr=by_id[2623]["psnr"], frame2623_ssim=by_id[2623]["ssim"], frame2623_lpips=by_id[2623]["lpips_alex"],
            gaussians=receipt["gaussians"], training_curve_seconds=float(timing["seconds"]),
            first_update_seconds=first_update_seconds,
            optimization_after_first_update_seconds=float(timing["seconds"])-first_update_seconds,
            peak_train_allocated_gib=float(timing["peak_allocated_gib"]),
            peak_train_reserved_gib=float(timing["peak_reserved_gib"]),
            ply_bytes=receipt["gaussian_ply_bytes"], ply_load_gpu_upload_seconds=receipt["load_seconds"],
            ply_sha256=receipt["source_sha256"]))
        views.extend(dict(**meta, rank=i+1, frame_id=fid, **by_id[fid])
                     for i, fid in enumerate(sorted(by_id, key=lambda f: by_id[f]["psnr"])))
    return summary, views


def paired(baseline, candidate, description, evaluation_width):
    _, old = quality(baseline, evaluation_width)
    _, new = quality(candidate, evaluation_width)
    if old.keys() != new.keys():
        raise ValueError("Paired comparison keys differ")
    metrics = dict(pair=description, baseline=baseline, candidate=candidate, evaluation_width=evaluation_width,
                   view_count=len(old))
    per_view = [dict(pair=description, evaluation_width=evaluation_width, frame_id=fid,
                     **{f"delta_{key}": new[fid][key]-old[fid][key] for key in KEYS}) for fid in old]
    for key in KEYS:
        delta = np.array([r[f"delta_{key}"] for r in per_view])
        metrics.update({f"{key}_mean_delta": delta.mean(), f"{key}_median_delta": np.median(delta),
                        f"{key}_p10_delta": np.percentile(delta, 10), f"{key}_p90_delta": np.percentile(delta, 90),
                        f"{key}_improved_views": int(((delta < 0) if key == "lpips_alex" else (delta > 0)).sum()),
                        f"{key}_frame2623_delta": new[2623][key]-old[2623][key],
                        f"{key}_mean_delta_without_2623": np.mean([new[f][key]-old[f][key] for f in old if f != 2623]),
                        f"{key}_historical_tail5_mean_delta": np.mean([new[f][key]-old[f][key] for f in HIST_TAIL])})
    return metrics, per_view


def video_params(label):
    evaluated, historical, *_ = ARMS[label]
    video = (historical or evaluated) / "video"
    report_path = video / "report.json"
    if not report_path.is_file():
        return []
    reported = json_read(report_path)
    video_rows = rows(video / "per-frame.csv")
    with np.load(M7 / "asset/video/frames.npz") as old, np.load(video / "frames.npz") as new:
        if set(old.files) != set(new.files) or any(not np.array_equal(old[k], new[k]) for k in old.files):
            raise ValueError(f"Historical camera path differs for {label}")
    if len(video_rows) != 720 or reported["decoded_frames"] != 720:
        raise ValueError(f"Could not read all 720 video frames for {label}")
    summaries = []
    for segment in ("capture", "exploration"):
        subset = [row for row in video_rows if row["segment"] == segment]
        alpha = np.array([float(r["alpha_lt_01"]) for r in subset])
        delta = np.array([float(r["adjacent_rgb_mae"]) for r in subset if r["adjacent_rgb_mae"]])
        summaries.append(dict(
            model=label, segment=segment, frames=len(subset), adjacent_pairs=len(delta),
            mean_alpha_below_01=alpha.mean(), max_alpha_below_01=alpha.max(),
            median_adjacent_rgb_mae=np.median(delta), p90_adjacent_rgb_mae=np.percentile(delta, 90),
            max_adjacent_rgb_mae=delta.max(), path_arrays_equal_M7=True,
            turning_frame480_rgb_mae=(float(video_rows[480]["adjacent_rgb_mae"]) if segment == "capture" else None),
            video_sha256=reported["video_sha256"], source_ply_sha256=reported["source_sha256"],
            video=str(video / "walkthrough.mp4")))
    return summaries


def plot_curves(dest, summaries, curve_labels):
    if not all(any(row["model"] == lab for row in summaries) for lab in curve_labels):
        return
    figure, axes = plt.subplots(1, 3, figsize=(10.4, 3.2), constrained_layout=True)
    for axis, key, pretty in zip(axes, KEYS, ("PSNR (dB)", "SSIM", "LPIPS (AlexNet)")):
        for w, color in [(512, "#24548e"), (1024, "#a54624")]:
            same = [r for r in summaries if r["model"] in curve_labels and r["evaluation_width"] == w]
            xs = np.array([r["steps"] for r in same])/1000
            axis.plot(xs, [r[f"{key}_mean"] for r in same], color=color, marker="o", label=f"{w}-wide test grid")
            for q in ("p10", "p90"):
                axis.plot(xs, [r[f"{key}_{q}"] for r in same], color=color, linewidth=.8, alpha=.45)
        axis.set_xlabel("Optimizer updates (thousands)")
        axis.set_title(pretty)
        axis.grid(alpha=.20)
    axes[0].legend(fontsize=8)
    figure.savefig(dest, dpi=150)
    plt.close(figure)


def plot_resolution(figures, per_view):
    data = [row for row in per_view if row["pair"].startswith("1024 minus") and row["evaluation_width"] == 1024]
    if not data:
        return
    figure, axes = plt.subplots(3, 1, figsize=(11, 6.5), sharex=True, constrained_layout=True)
    ordered = sorted({row["frame_id"] for row in data})
    for ax, key, title in zip(axes, KEYS, ["PSNR gain (dB)", "SSIM gain", "LPIPS change (lower is better)"]):
        for seed, color in [(42, "#24548e"), (43, "#a54624")]:
            ref = {row["frame_id"]: row[f"delta_{key}"] for row in data if row["pair"].endswith(str(seed))}
            if ref:
                ax.plot(ordered, [ref[i] for i in ordered], "o-", ms=3, lw=1, color=color, label=f"seed {seed}")
        for fid in HIST_TAIL:
            ax.axvline(fid, color="grey", alpha=.25, lw=1)
        ax.axhline(0, color="black", alpha=.5, lw=.7)
        ax.set_ylabel(title)
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("Source video frame index")
    figure.savefig(figures / "w2-resolution-paired.png", dpi=150)
    plt.close(figure)


def audit_pair(run_low, run_high):
    low = json_read(run_low / "train/identity.json")
    high = json_read(run_high / "train/identity.json")
    for key in ("source_sha256", "prepared_rgb_sha256", "initial_sampling_seed", "schedule", "init_indices_sha256",
                "settings", "depth_weights_sha256", "train_ids", "dev_ids", "depth_method", "normalization"):
        if low[key] != high[key]:
            raise ValueError(f"Unexpected control change for key {key}")
    for code_file in low["code_sha256"]:
        if code_file.endswith("train_windsor.py"):
            snapshot = run_low / "train/train_windsor-at-execution.py"
            if snapshot.is_file():
                if hashlib.sha256(snapshot.read_bytes()).hexdigest() != low["code_sha256"][code_file]:
                    raise ValueError("The 512 adapter snapshot differs from the audited execution")
                continue
        if low["code_sha256"][code_file] != high["code_sha256"][code_file]:
            raise ValueError(f"The paired core implementation differs: {code_file}")
    low_initial = json_read(run_low / "train/initial-model.json")
    high_initial = json_read(run_high / "train/initial-model.json")
    if low_initial != high_initial:
        raise ValueError("Paired initial Gaussian parameter tensors differ")
    lo = np.load(run_low / "train/frame_sequence.npy", allow_pickle=False)
    hi = np.load(run_high / "train/frame_sequence.npy", allow_pickle=False)
    np.testing.assert_array_equal(lo, hi)
    counts_lo = json_read(run_low / "train/prior_pixels.json")
    counts_hi = json_read(run_high / "train/prior_pixels.json")
    depth_cache = M7 / "fusion/cache"
    good = np.load(depth_cache / "good.npy", mmap_mode="r")
    depth = np.load(depth_cache / "depth_m.npy", mmap_mode="r")
    with np.load(depth_cache / "frames.npz") as camera:
        index = {str(fid): i for i, fid in enumerate(camera["frame_ids"])}
    for counts, identity in [(counts_lo, low), (counts_hi, high)]:
        if set(counts) != {str(fid) for fid in identity["train_ids"]}:
            raise ValueError("The same frozen 154 priors must be used at each resolution")
        for fid, observed in counts.items():
            i = index[fid]
            shape = tuple(identity["resolution"])
            d = cv2.resize(depth[i], shape, interpolation=cv2.INTER_NEAREST)
            mask = cv2.resize(good[i].astype("u1"), shape, interpolation=cv2.INTER_NEAREST).astype(bool)
            if int((mask & np.isfinite(d) & (d > 0)).sum()) != observed:
                raise ValueError(f"The recorded depth validity mask disagrees for {fid} on {shape}")
    lo_k, hi_k = np.array(low["raster_K_reference"]), np.array(high["raster_K_reference"])
    np.testing.assert_allclose(hi_k[:2], 2*lo_k[:2], atol=1e-12)
    return dict(seed=low["settings"]["seed"], total_ordered_updates=len(lo), identical_init_tensors=True,
                identical_train_ids=True, identical_holdout_ids=True, native_K_twice_in_first_two_rows=True,
                same_frozen_prior_and_mask=True, native_prior_count_independently_recomputed_per_grid=len(counts_lo),
                low_resolution=low["resolution"], high_resolution=high["resolution"],
                depth_valid_pixels_low=sum(counts_lo.values()), depth_valid_pixels_high=sum(counts_hi.values()))


def replay_seed43_controls(formal, replay):
    original = json_read(formal / "train/identity.json")
    repeated = json_read(replay / "train/identity.json")
    for key in ("source_sha256", "prepared_rgb_sha256", "schedule", "init_indices_sha256", "settings", "resolution",
                "train_ids", "dev_ids", "depth_method", "normalization", "raster_K_reference"):
        if original[key] != repeated[key]:
            raise ValueError(f"The seed43 snapshot continuation changed {key}")
    for file in ("initial-model.json", "prior_pixels.json"):
        if json_read(formal / "train" / file) != json_read(replay / "train" / file):
            raise ValueError(f"The seed43 snapshot continuation changed {file}")
    original_order = np.load(formal / "train/frame_sequence.npy", allow_pickle=False)
    repeat_order = np.load(replay / "train/frame_sequence.npy", allow_pickle=False)
    np.testing.assert_array_equal(original_order, repeat_order)
    topology = [json_read(run / "train/topology_events.json") for run in (formal, replay)]
    updates = [[(row["optimizer_iteration"], row["refined"], row["opacity_reset"]) for row in data]
               for data in topology]
    if updates[0] != updates[1]:
        raise ValueError("Seed43 topology event schedule changed when adding checkpoints")
    orig_stats = json_read(formal / "train/train_stats.json")
    run_stats = json_read(replay / "train/train_stats.json")
    return dict(seed=43, same_seed_initial_parameters=True, same_frame_order=True, total_updates=len(original_order),
                same_prior_pixels=True, same_topology_event_schedule=True, actual_topology_event_data_equal=topology[0] == topology[1],
                formal_final_count=orig_stats["final_gaussians"], replay_final_count=run_stats["final_gaussians"],
                formal_git=original["git"], replay_git=repeated["git"],
                formal_code_sha256=original["code_sha256"], replay_code_sha256=repeated["code_sha256"],
                repeat_retained_steps=repeated["retained_update_steps"],
                official_512_run=str(formal), incremental_512_run=str(replay))


def final_panels(figures, chosen):
    historical = "M7 historical 512 2k"
    low = "512 15k seed42"
    high = "1024 15k seed42"
    review = [("M7 original 2k", historical), (low, low), (high, high)]
    rows_overview, rows_local, coordinates = {}, {}, []
    training_width = ARMS[chosen][5]
    candidate_tail = [row["frame_id"] for row in quality(chosen, training_width)[0]["worst_5_psnr"]]
    for fid in dict.fromkeys(HIST_TAIL + candidate_tail):
        gt = cv2.imread(str(M7 / f"camera/undistorted/images/{fid:05d}.jpg"))
        gt = cv2.resize(gt, (1024, 576), interpolation=cv2.INTER_AREA)
        renders = {name: cv2.imread(str(ARMS[label][0] / f"evaluation/ply-1024/{fid}.png"))
                   for name, label in review}
        if any(image is None or image.shape != gt.shape for image in renders.values()):
            raise ValueError(f"Need native 1024×576 reopen images for {fid}")
        winner = renders[chosen]
        err = np.abs(gt.astype("f4")-winner).mean(2)
        error_img = cv2.applyColorMap(np.minimum(err*4, 255).astype("u1"), cv2.COLORMAP_INFERNO)
        pack = [(f"Frame {fid} | 1024 RGB target", gt), *renders.items(), ("Winner error x4", error_img)]
        over = [panel_label(cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_AREA), name) for name, rgb in pack]
        rows_overview[fid] = np.hstack(over)
        hist_error = np.square(gt.astype("f4")-renders["M7 original 2k"]).mean(2)
        crop_w, crop_h = 224, 128
        local = cv2.boxFilter(hist_error, -1, (crop_w, crop_h))
        interior = local[crop_h//2:gt.shape[0]-crop_h//2, crop_w//2:gt.shape[1]-crop_w//2]
        y0, x0 = np.unravel_index(np.argmax(interior), interior.shape)
        coordinates.append(dict(frame_id=fid, x0=x0, y0=y0, x1=x0+crop_w, y1=y0+crop_h))
        detail_standard = [(f"{fid} | historical peak error region", gt), *renders.items(), ("Winner error x4", error_img)]
        rows_local[fid] = np.hstack([panel_label(cv2.resize(rgb[y0:y0+crop_h, x0:x0+crop_w], (320, 180)), name)
                                     for name, rgb in detail_standard])
        if fid == 2623:
            sizes = {name: tuple(np.rint(np.array(b)*(1024/1253, 576/704, 1024/1253, 576/704)).astype(int))
                     for name, b in BOXES.items()}
            local_rows = metric_rows(dict(renders), sizes, gt)
            table(figures / "w3-2623-paired-local.csv", local_rows)
            detail = []
            for name, (x0, y0, x1, y1) in sizes.items():
                zoom = (300, round(300*(y1-y0)/(x1-x0)))
                zoomed = (panel_label(cv2.resize(rgb[y0:y1, x0:x1], zoom), tag)
                          for tag, rgb in [(name+" | target", gt), *renders.items()])
                detail.append(np.hstack(list(zoomed)))
            cv2.imwrite(str(figures / "w3-2623-paired-detail.jpg"), np.vstack(detail))
    for name, order in [("historical", HIST_TAIL), ("candidate", candidate_tail)]:
        cv2.imwrite(str(figures / f"w3-{name}-tail5.jpg"), np.vstack([rows_overview[fid] for fid in order]))
        cv2.imwrite(str(figures / f"w3-{name}-tail5-local.jpg"), np.vstack([rows_local[fid] for fid in order]))
    table(figures / "w3-tail-local-boxes.csv", coordinates)


def replay_panel(figures, completed):
    models = ["M7 historical 512 2k", "M7 strict 512 2k", "512 2k seed42", "512 15k seed42"]
    if not all(label in completed for label in models):
        return
    source = cv2.imread(str(M7 / "camera/undistorted/images/02623.jpg"))
    gt = cv2.resize(source, (512, 288), interpolation=cv2.INTER_AREA)
    patches = [panel_label(gt, "2623 | held-out RGB target")]
    for name in models:
        image = cv2.imread(str(ARMS[name][0] / "evaluation/ply-512/2623.png"))
        psnr = quality(name, 512)[1][2623]["psnr"]
        patches.append(panel_label(image, f"{name} | {psnr:.2f} dB"))
    cv2.imwrite(str(figures / "w1-2623-2k-variability.jpg"), np.hstack(patches))


def seed43_tail_panel(figures, completed):
    models = ["M7 historical 512 2k", "512 15k seed43", "1024 15k seed43"]
    if not all(label in completed for label in models):
        return
    fid = quality(models[1], 512)[0]["worst_5_psnr"][0]["frame_id"]
    src = cv2.imread(str(M7 / f"camera/undistorted/images/{fid:05d}.jpg"))
    gt = cv2.resize(src, (512, 288), interpolation=cv2.INTER_AREA)
    panels = [panel_label(gt, f"Frame {fid} | 512 held-out target")]
    for lab in models:
        rendered = cv2.imread(str(ARMS[lab][0] / f"evaluation/ply-512/{fid}.png"))
        psnr = quality(lab, 512)[1][fid]["psnr"]
        panels.append(panel_label(rendered, f"{lab} | {psnr:.2f} dB"))
    cv2.imwrite(str(figures / "w2-seed43-worst-heldout.jpg"), np.hstack(panels))


def save_video_panel(path, movies, order, chosen_frames):
    if not all(model in movies for model, _ in order):
        return
    panels = []
    for model, title in order:
        capture = cv2.VideoCapture(movies[model])
        group = []
        try:
            for frame, tag in chosen_frames:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                available, image = capture.read()
                if not available or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame+1:
                    raise ValueError(f"Unable to seek exact rendered frame {frame} in {movies[model]}")
                group.append(panel_label(cv2.resize(image, (360, 203), interpolation=cv2.INTER_AREA),
                                         f"{title} | {frame/24:.3f}s | {tag}"))
        finally:
            capture.release()
        panels.append(np.hstack(group))
    cv2.imwrite(str(path), np.vstack(panels))


def video_panel(figures, video_rows):
    movies = {row["model"]: row["video"] for row in video_rows if row["segment"] == "capture"}
    save_video_panel(figures / "w3-route-comparison.jpg", movies,
        [("M7 historical 512 2k", "M7 512 2k"), ("512 15k seed42", "512 15k"), ("1024 15k seed42", "1024 15k")],
        [(96, "acquisition"), (477, "turn begins"), (480, "turn sample"), (648, "peak side shift")])
    save_video_panel(figures / "w2-seed43-route-tail.jpg", movies,
        [("M7 historical 512 2k", "M7 512 2k"), ("512 15k seed43", "512 15k seed43"), ("1024 15k seed43", "1024 15k seed43")],
        [(166, "before high peak"), (167, "1024 peak"), (170, "before low peak"), (171, "512 peak")])


def main(figures, w1, w2):
    summaries, views, pairs, per_view, video = [], [], [], [], []
    completed = [label for label, (root, *_) in ARMS.items()
                 if all((root / f"evaluation/ply-{width}/quality.json").is_file() for width in (512, 1024))]
    for label in completed:
        summary, current_views = series(label)
        summaries.extend(summary)
        views.extend(current_views)
        video.extend(video_params(label))
    for baseline, candidate, description in PAIRS:
        if baseline in completed and candidate in completed:
            for w in (512, 1024):
                aggregate, deltas = paired(baseline, candidate, description, w)
                pairs.append(aggregate)
                per_view.extend(deltas)
    table(w1 / "fixed_view_summary.csv", summaries)
    table(w1 / "all_reopened_views.csv", views)
    table(w2 / "paired_summary.csv", pairs)
    table(w2 / "paired_per_view.csv", per_view)
    table(w2 / "route_continuity.csv", video)
    record_resources(w1 / "stage_resources.csv")
    audits = [audit_pair(ARMS[f"512 15k seed{seed}"][2], ARMS[f"1024 15k seed{seed}"][2])
              for seed in (42, 43) if f"512 15k seed{seed}" in completed and f"1024 15k seed{seed}" in completed]
    if audits:
        (w2 / "paired_input_audit.json").write_text(json.dumps(audits, indent=2)+"\n")
    extra = {}
    for label, registration in [("512 15k seed43 steps", "sensitivity_overlap"),
                                ("512 15k seed43 clean", "formal_exclusive")]:
        if label in completed:
            extra[registration] = replay_seed43_controls(ARMS["512 15k seed43"][2], ARMS[label][2])
    if extra:
        (w1 / "seed43_replay_controls.json").write_text(json.dumps(extra, indent=2)+"\n")
    plot_curves(figures / "w1-fixed-view-curves.png", summaries,
                ["512 2k seed42", "512 8k seed42", "512 15k seed42"])
    plot_curves(figures / "w1-seed43-sensitivity-curves.png", summaries,
                ["512 2k seed43 steps", "512 8k seed43 steps", "512 15k seed43 steps"])
    plot_curves(figures / "w1-seed43-fixed-view-curves.png", summaries,
                ["512 2k seed43 clean", "512 8k seed43 clean", "512 15k seed43 clean"])
    plot_resolution(figures, per_view)
    replay_panel(figures, completed)
    seed43_tail_panel(figures, completed)
    video_panel(figures, video)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chosen", choices=("512 15k seed42", "1024 15k seed42"))
    choice = parser.parse_args().chosen
    main(HERE / "figures", HERE / "W1_training_steps", HERE / "W2_resolution")
    if choice:
        final_panels(HERE / "figures", choice)
