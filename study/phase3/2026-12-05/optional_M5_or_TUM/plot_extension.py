"""Plot high-budget F-score, spatial intervals and paired seed differences."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {"base_60k": "#2166ac", "base_120k": "#b74724"}
MESH_LABELS = {"base_60k": "60,000 triangles", "base_120k": "119,999 triangles"}
BUDGETS = (4_000_000, 8_000_000, 16_000_000)


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def render(run):
    data = run / "summary"
    groups, intervals, seeds = (rows(data / name) for name in (
        "seed_and_ci.csv", "paired_deltas.csv", "fscore_rankings.csv"))
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.7), layout="constrained")
    positions = {key: idx for idx, key in enumerate(BUDGETS)}
    x = np.arange(len(BUDGETS))
    for j, scale in enumerate((5, 10, 20)):
        metric = f"fscore_{scale}mm"
        a, b = axes[:, j]
        for mesh, color in COLORS.items():
            trend = sorted((r for r in groups if r["metric"] == metric and r["mesh"] == mesh),
                           key=lambda r: int(r["budget"]))
            means = [100 * float(row["mean"]) for row in trend]
            a.plot(x, means, "o-", color=color, markersize=4, label=MESH_LABELS[mesh])
        contrasts = sorted((r for r in intervals if r["metric"] == metric), key=lambda r: int(r["budget"]))
        low, high, mean = (100 * np.array([float(r[key]) for r in contrasts]) for key in (
            "spatial_delta_ci95_low", "spatial_delta_ci95_high", "delta_120k_minus_60k"))
        b.axhline(0, color="#444444", linewidth=.9)
        b.vlines(x, low, high, color="#6d7d87", linewidth=3.5, alpha=.75, label="Spatial 95% interval")
        b.plot(x, mean, "D-", color="#2c5563", markersize=4, linewidth=1, label="Paired mean")
        events = [r for r in seeds if r["metric"] == metric]
        for i, seed in enumerate(sorted({int(row["seed"]) for row in events})):
            cases = [r for r in events if int(r["seed"]) == seed]
            b.scatter([positions[int(row["budget"])] + .095*(i-1) for row in cases],
                      [100 * float(row["delta_120k_minus_60k"]) for row in cases],
                      color="#a4422d", alpha=.85, marker="x", s=23, label="Paired seed" if i == 0 else "")
        a.set_title(f"{scale} mm tolerance", loc="left")
        b.set_xlabel("Area samples before crop")
        for ax in (a, b):
            ax.set_xticks(x, ["4M", "8M", "16M"])
            ax.grid(axis="y", alpha=.20)
            ax.spines[["right", "top"]].set_visible(False)
    axes[0, 0].set_ylabel("F-score (%)")
    axes[1, 0].set_ylabel("120k minus 60k (percentage points)")
    axes[0, 0].legend(loc="best", frameon=False, fontsize=8)
    axes[1, 2].legend(loc="best", frameon=False, fontsize=8)
    fig.savefig(run / "sampling_and_rank.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    render(parser.parse_args().out)
