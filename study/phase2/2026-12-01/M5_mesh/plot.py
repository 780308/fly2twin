#!/usr/bin/env python3
"""Plot sampling convergence, resource use, and paired ranking uncertainty."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {"base_60k": "#2166ac", "base_120k": "#b74724"}
LABELS = {"base_60k": "60,000 triangles", "base_120k": "119,999 triangles"}
TICKS = (250_000, 500_000, 1_000_000, 2_000_000, 4_000_000)


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def axes_baseline(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(TICKS, ["250k", "500k", "1M", "2M", "4M"])
    ax.grid(axis="y", alpha=.18)
    ax.spines[["right", "top"]].set_visible(False)


def convergence(out, summaries, arms):
    figure, axes = plt.subplots(2, 3, figsize=(11.2, 6.6), layout="constrained")
    for ax in axes.flat:
        axes_baseline(ax)
    for j, threshold in enumerate((5, 10, 20)):
        ax = axes[0, j]
        for mesh, color in COLORS.items():
            group = [r for r in summaries if r["mesh"] == mesh and r["sampling"] == "area"
                     and r["metric"] == f"fscore_{threshold}mm"]
            x, y = [[float(r[k]) for r in group] for k in ("budget", "mean")]
            ax.plot(x, 100 * np.array(y), "o-", color=color, label=LABELS[mesh], markersize=4,
                    alpha=0.83, linewidth=1.6)
        ax.set_title(f"F-score at {threshold} mm", loc="left")
        ax.set_ylabel("F-score (%)")
        if j == 0:
            ax.legend(fontsize=8, loc="upper left", frameon=False)
    for j, (direction, title) in enumerate((("prediction_to_scan", "Mesh samples to scan"),
                                            ("scan_to_prediction", "Scan to mesh samples"))):
        ax = axes[1, j]
        for mesh, color in COLORS.items():
            for q, line in (("p50", "-"), ("p90", "--")):
                group = [r for r in summaries if r["mesh"] == mesh and r["sampling"] == "area"
                         and r["metric"] == f"{direction}_{q}_mm"]
                x, y = [[float(r[k]) for r in group] for k in ("budget", "mean")]
                ax.plot(x, y, line, color=color, linewidth=1.5, alpha=.82,
                        label=q.upper() if mesh == "base_60k" else "")
        ax.set_yscale("log")
        ax.set_title(title, loc="left")
        ax.set_ylabel("Distance (mm, log scale)")
        ax.legend(fontsize=8, frameon=False)
    ax = axes[1, 2]
    rss_axis = ax.twinx()
    rss_axis.spines["top"].set_visible(False)
    for mesh, color in COLORS.items():
        groups = [[r for r in arms if r["mesh"] == mesh and r["sampling"] == "area" and int(r["budget"]) == n]
                  for n in TICKS]
        seconds = [np.median([float(r["wall_seconds"]) for r in group]) for group in groups]
        memory = [max(float(r["peak_rss_mib"]) for r in group) / 1024 for group in groups]
        ax.plot(TICKS, seconds, "o-", color=color, markersize=4, alpha=.82)
        rss_axis.plot(TICKS, memory, "s--", color=color, markersize=3, alpha=.55)
    ax.set_title("CPU cost per case", loc="left")
    ax.set_ylabel("Median wall time (seconds)")
    rss_axis.set_ylabel("Maximum peak RSS (GiB)")
    for ax in axes[1]:
        ax.set_xlabel("Area samples before crop")
    figure.savefig(out / "sampling_convergence.png", dpi=170)
    plt.close(figure)


def uncertainty(out, deltas, rankings):
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.7), layout="constrained")
    for ax, threshold in zip(axes, (5, 10, 20)):
        rows = [r for r in deltas if r["metric"] == f"fscore_{threshold}mm"]
        positions = {n: j for j, n in enumerate(TICKS)}
        xs = np.arange(len(TICKS))
        mean, low, high = [100 * np.array([float(r[key]) for r in rows]) for key in (
            "delta_120k_minus_60k", "spatial_delta_ci95_low", "spatial_delta_ci95_high")]
        ax.axhline(0, color="#513d34", linewidth=1.1, alpha=.7)
        ax.vlines(xs, low, high, colors="#6c7a83", linewidth=3, alpha=.75, label="Paired block bootstrap 95% CI")
        ax.plot(xs, mean, "D-", color="#2c5563", markersize=3.5, linewidth=1.2, label="Mean difference")
        cases = [r for r in rankings if r["metric"] == f"fscore_{threshold}mm"]
        for i, seed in enumerate(sorted({int(r["seed"]) for r in cases})):
            pts = [r for r in cases if int(r["seed"]) == seed]
            ax.scatter([positions[int(r["budget"])] - .12 + .12 * i for r in pts],
                       [100 * float(r["delta_120k_minus_60k"]) for r in pts],
                       color="#a4422d", alpha=.8, marker="x", s=24, label="Individual seed" if i == 0 else "")
        ax.set_xticks(xs, ["250k", "500k", "1M", "2M", "4M"])
        ax.set_xlabel("Area samples before crop")
        ax.set_title(f"F-score at {threshold} mm", loc="left")
        ax.grid(axis="y", alpha=.18)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("120k minus 60k (percentage points)")
    axes[-1].legend(fontsize=7.5, loc="best", frameon=False)
    fig.savefig(out / "ranking_uncertainty.png", dpi=170)
    plt.close(fig)


def spatial(out, path):
    aggregate = {}
    for row in read(path):
        if row["sampling"] != "area" or int(row["budget"]) != 4_000_000:
            continue
        tile = (int(row["block_x"]), int(row["block_y"]))
        val = aggregate.setdefault(tile, {name: [0, 0, 0, 0] for name in COLORS})[row["mesh"]]
        fields = ("predicted_voxels", "precision_hits_5mm", "scan_voxels", "recall_hits_5mm")
        for j, field in enumerate(fields):
            val[j] += int(row[field] or 0)
    xmin, xmax = min(x for x, _ in aggregate), max(x for x, _ in aggregate)
    ymin, ymax = min(y for _, y in aggregate), max(y for _, y in aggregate)
    arrays = np.full((2, ymax - ymin + 1, xmax - xmin + 1), np.nan)
    for (x, y), item in aggregate.items():
        for j, name in enumerate(COLORS):
            _, _, nr, hits = item[name]
            if nr:
                arrays[j, y - ymin, x - xmin] = 100 * hits / nr
    span = [xmin * .5, (xmax + 1) * .5, ymin * .5, (ymax + 1) * .5]
    diff = arrays[1] - arrays[0]
    limit = max(0.01, float(np.nanpercentile(np.abs(diff), 97.5)))
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8), layout="constrained")
    for j, name in enumerate(COLORS):
        ax = axes[j]
        im = ax.imshow(arrays[j], interpolation="nearest", origin="lower", extent=span, vmin=0, vmax=100, cmap="viridis")
        ax.set_title(f"{LABELS[name]} · recall (%)", loc="left", fontsize=10)
    fig.colorbar(im, ax=axes[:2], shrink=.68)
    im_delta = axes[-1].imshow(diff, interpolation="nearest", origin="lower", extent=span,
                              vmin=-limit, vmax=limit, cmap="RdBu_r")
    axes[-1].set_title("120k minus 60k (pp)", loc="left", fontsize=10)
    fig.colorbar(im_delta, ax=axes[-1], shrink=.68, extend="both")
    for ax in axes:
        ax.set_xlabel("Scan X (m)")
    axes[0].set_ylabel("Scan Y (m)")
    fig.suptitle("5 mm scan recall at 4M samples · 0.5 m XY tiles pooled over Z", fontsize=11)
    fig.savefig(out / "recall_spatial_blocks.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    convergence(args.out, read(args.data / "seed_and_ci.csv"), read(args.data / "measurements.csv"))
    uncertainty(args.out, read(args.data / "paired_deltas.csv"), read(args.data / "fscore_rankings.csv"))
    spatial(args.out, args.data / "spatial_blocks.csv")


if __name__ == "__main__":
    main()
