"""Draw the paired development score and fixed photographic crops."""

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib as mpl
import numpy as np

from recon.io.common import dump
from scripts.phase9.visual.input_data import digest
from scripts.phase10.training.inputs import REPO, dev_surveys, old_survey, read

mpl.use("Agg")
from matplotlib import pyplot as plt

PROTOCOL = REPO / "study/phase11/protocol.json"
COLORS = {"legacy": "#2a5a83", "extra": "#bb5e2a"}


def paired_plot(score, output, title="Fixed SH3 H2 · antialiased minus classic", name="m1_paired.png"):
    with (score / "paired.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.edgecolor": "#657489"})
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 6.5), sharex="col", layout="constrained")
    fields = (("psnr_db_delta", 1, "PSNR change (dB)"),
              ("lpips_alex_delta", 1, "LPIPS change"),
              ("common_z_p90_m_delta", 1000, "Depth P90 change (mm)"))
    for col, split in enumerate(("legacy", "extra")):
        subset = [row for row in rows if row["split"] == split]
        for ax, (key, multiplier, label) in zip(axes[:, col], fields, strict=True):
            values = [float(row[key]) * multiplier for row in subset]
            for n, row in enumerate(subset[1:], start=1):
                if row["block"] != subset[n-1]["block"]:
                    ax.axvline(n + .5, linewidth=.7, color="#cdd4db")
            ax.axhline(0, linewidth=.75, color="#6b7280")
            ax.scatter(range(1, len(subset) + 1), values, s=13, color=COLORS[split], alpha=.85)
            ax.set_ylabel(label)
            ax.set_xlim(0, 92)
        axes[0, col].set_title(f"{split.capitalize()} · {len(subset)} paired views", loc="left", fontweight="bold")
        axes[-1, col].set_xlabel("Frozen camera order")
    for first, second in axes:
        low = min(first.get_ylim()[0], second.get_ylim()[0])
        high = max(first.get_ylim()[1], second.get_ylim()[1])
        first.set_ylim(low, high)
        second.set_ylim(low, high)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.savefig(output / name, dpi=165)
    plt.close(fig)


def load_rgb(folder, split, frame):
    with np.load(folder / split / f"{frame:03d}.npz", allow_pickle=False) as data:
        return np.rint(data["rgb"] * 255).astype(np.uint8)


def comparison(work, ply, diagnostic, output, d1):
    plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    old = old_survey()
    dev = dev_surveys(old)
    r0 = work / "phase10_tum_quality_20261212/run_001/training/references/R0"
    baseline = read(REPO / "study/phase11/baseline.json")["models"]
    hist = read(r0 / "render_receipt.json")
    if hist["reopened_sha256"]["gaussians.ply"] != baseline["R0"]["model"]["sha256"]:
        raise ValueError("R0 reference is not the frozen full PLY")
    receipts = {mode: read(ply / mode / "render_receipt.json") for mode in ("classic", "antialiased")}
    records = {}
    images = {}
    d1.mkdir(parents=True, exist_ok=True)
    for view in diagnostic["default_views"]:
        split, idx = view.split("_")
        frame = int(idx)
        survey = dev[split]
        camera_sha = digest(survey.path / "survey.npz")
        if (hist["camera_sha256"][split] != camera_sha or hist["K_opencv"] != survey.K.tolist() or
                frame not in hist["frames"][split]):
            raise ValueError(f"Historical R0 view does not agree with frozen camera {view}")
        for receipt in receipts.values():
            if receipt["camera_sha256"][split] != camera_sha or receipt["c2w"][split][str(frame)] != survey.rgb_poses[frame].tolist():
                raise ValueError(f"PLY render does not agree with frozen camera {view}")
        images[view] = [survey.rgb(frame), load_rgb(r0, split, frame),
                        *(load_rgb(ply / mode, split, frame) for mode in receipts)]
        truth = survey.root / survey.rows[frame]["rgb"]
        paths = [r0 / split / f"{idx}.npz", *(ply / mode / split / f"{idx}.npz" for mode in receipts)]
        label_names = ("TUM", "R0", "H2_classic", "H2_antialiased")
        pngs = {}
        for label, image in zip(label_names, images[view], strict=True):
            name = f"{view}_{label}.png"
            if not cv2.imwrite(str(d1 / name), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                raise IOError(name)
            pngs[label] = {"file": name, "sha256": digest(d1 / name)}
        records[view] = {
            "K_opencv": survey.K.tolist(), "c2w": survey.rgb_poses[frame].tolist(),
            "observed_rgb": {"path": str(truth.relative_to(work)), "sha256": digest(truth)},
            "direct_float_renders": {label: {"path": str(path.relative_to(work)), "sha256": digest(path)}
                                     for label, path in zip(label_names[1:], paths, strict=True)},
            "png_rgb": pngs,
        }
    dump(d1 / "receipt.json", {
        "resolution": [640, 480], "convention": "optical camera, with gsplat half-pixel principal point offset",
        "display": "8-bit PNG from rounded, clipped encoded RGB",
        "model_shas": {key: row["model"]["sha256"] for key, row in baseline.items()},
        "views": records,
    })
    fig, axes = plt.subplots(6, 4, figsize=(9.2, 10.3), layout="constrained")
    titles = ("TUM 原图", "R0 · classic", "H2 · classic", "H2 · antialiased")
    for row, (label, values) in enumerate(images.items()):
        for col, (ax, image) in enumerate(zip(axes[row], values, strict=True)):
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(titles[col], fontsize=11)
            if col == 0:
                ax.set_ylabel(label, fontsize=10, rotation=0, labelpad=33, va="center")
    fig.savefig(output / "direct_six_views.jpg", dpi=160, pil_kwargs={"quality": 92})
    plt.close(fig)

    named = [(idx, entry) for idx, definition in diagnostic["regions_xyxy_320"].items()
             for entry in definition["crops"]]
    for group in range(2):
        fig, axes = plt.subplots(4, 4, figsize=(9.4, 7.1), layout="constrained")
        for row, (idx, roi) in enumerate(named[group * 4:group * 4 + 4]):
            x0, y0, x1, y1 = (value * diagnostic["named_roi_scale"] for value in roi["xyxy"])
            values = images[f"extra_{idx}"]
            for col, (ax, image) in enumerate(zip(axes[row], values, strict=True)):
                ax.imshow(image[y0:y1, x0:x1], interpolation="nearest")
                ax.set_axis_off()
                ax.set_title((titles[col] + "\n" if row == 0 else "") +
                             (f"{idx} · {roi['label']}" if col == 0 else ""), fontsize=8)
        fig.savefig(output / f"m1_roi_{group + 1}.jpg", dpi=180, pil_kwargs={"quality": 92})
        plt.close(fig)


def training_witnesses(model_run, output):
    old = old_survey()
    diagnostic = model_run / "M2_diagnostic"
    with (diagnostic / "train_sources.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    worst_edges = sorted(rows, key=lambda row: -float(row["high_gradient_rgb_mae"]))[:2]
    lowest_coverage = max(rows, key=lambda row: float(row["low_alpha_fraction"]))
    source = model_run / "C-res_H2_classic/train"
    fig, axes = plt.subplots(3, 3, figsize=(8.7, 7), layout="constrained")
    for row, entry in enumerate((*worst_edges, lowest_coverage)):
        idx = int(entry["frame"])
        if idx not in old.train_set:
            raise ValueError(f"Frame {idx} escaped the source split")
        truth = old.rgb(idx)
        image = cv2.cvtColor(cv2.imread(str(source / f"{idx:03d}_rgb.png")), cv2.COLOR_BGR2RGB)
        error = np.abs(image.astype(np.float32) - truth).mean(axis=2) / 255
        axes[row, 0].imshow(truth)
        axes[row, 1].imshow(image)
        heatmap = axes[row, 2].imshow(error, vmin=0, vmax=.35, cmap="magma", interpolation="nearest")
        for ax in axes[row]:
            ax.set_axis_off()
        axes[row, 0].set_title(f"训练原图 {idx:03d}", fontsize=10)
        low = float(entry["low_alpha_fraction"])
        axes[row, 1].set_title(f"H2 classic · 低 alpha {low:.2%}", fontsize=10)
        mae = float(entry["high_gradient_rgb_mae"])
        axes[row, 2].set_title(f"高梯度像素 MAE {mae:.3f}", fontsize=10)
    fig.colorbar(heatmap, ax=axes[:, 2], label="RGB 平均绝对误差", fraction=.05)
    fig.savefig(output / "m2_training_witnesses.jpg", dpi=155, pil_kwargs={"quality": 91})
    plt.close(fig)


def continuation_crops(pair, baseline_render, diagnostic, output):
    older = old_survey()
    survey = dev_surveys(older)["extra"]
    folders = (baseline_render, pair / "render_control", pair / "render_candidate")
    labels = ("原图", "H2 · 50k", "原配方 · 52k", "定向采样 · 52k")
    plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    fig, axes = plt.subplots(4, 4, figsize=(9.3, 7.2), layout="constrained")
    for i, (key, value) in enumerate(diagnostic["regions_xyxy_320"].items()):
        frame = int(key)
        region = value["crops"][0]
        x0, y0, x1, y1 = (coord * diagnostic["named_roi_scale"] for coord in region["xyxy"])
        images = [survey.rgb(frame), *(load_rgb(folder, "extra", frame) for folder in folders)]
        for col, (ax, pixels) in enumerate(zip(axes[i], images, strict=True)):
            ax.set_axis_off()
            ax.imshow(pixels[y0:y1, x0:x1], interpolation="nearest")
            ax.set_title((labels[col] + "\n" if i == 0 else "") +
                         (f"{key} · {region['label']}" if col == 0 else ""), fontsize=8)
    fig.savefig(output / "m2_fixed_rois.jpg", dpi=180, pil_kwargs={"quality": 92})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "score", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ply", type=Path)
    parser.add_argument("--d1", type=Path)
    parser.add_argument("--m2", type=Path, help="M2 paired complete run directory")
    args = parser.parse_args()
    protocol = read(PROTOCOL)
    allowed = (args.work.resolve() / protocol["run"] / "model").resolve()
    if args.output.resolve() != REPO / "study/phase11/evidence/model":
        raise ValueError("Figure output outside Phase XI model evidence")
    print(f"Input work root: {args.work}; paired scores: {args.score}; "
          f"PLY renders: {args.ply}; M2: {args.m2}; figure output: {args.output}; D1 output: {args.d1}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.m2:
        paired_plot(args.score, args.output, "Fixed SH3 H2 · directed sampling minus equal-step control", "m2_paired.png")
        classic = args.m2.resolve().parent / "M1_checkpoint/classic"
        continuation_crops(args.m2.resolve(), classic, protocol["diagnostic"], args.output)
    else:
        if not (args.ply and args.d1 and args.d1.resolve().is_relative_to(allowed)):
            parser.error("Choose M1 PLY and its D1 output, or the M2 run directory")
        paired_plot(args.score, args.output)
        comparison(args.work.resolve(), args.ply.resolve(), protocol["diagnostic"], args.output, args.d1.resolve())
        training_witnesses(args.score.resolve().parent, args.output)
