#!/usr/bin/env python3
"""Plot edge motion, aligned camera trajectories, and RGB evidence for E03."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


LABELS = {"global": "GLOMAP", "incremental": "Incremental COLMAP"}
COLORS = {"global": "#c04b1d", "incremental": "#17688a"}
ORIGINAL = [69, 109, 226]


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def numeric(rows, field):
    return np.array([float(row[field]) if row[field] else np.nan for row in rows])


def edge_plot(run, edge_rows):
    fig, axes = plt.subplots(3, 1, figsize=(12.5, 8.4), sharex=True, layout="constrained")
    for ax, field, ylabel, threshold in zip(
        axes, ("optical_axis_turn_deg", "relative_so3_deg", "step_over_median"),
        ("Optical-axis turn (°)", "Full camera rotation (°)", "Center step / median"),
        (60, 60, 5),
    ):
        ax.axhline(threshold, color="#818181", ls="--", lw=0.9, label="Screening threshold")
        for route, label in LABELS.items():
            subset = [row for row in edge_rows if row["route"] == route]
            values = numeric(subset, field)
            x = numeric(subset, "edge_index")
            ax.plot(x, values, label=label, color=COLORS[route], lw=1.15, alpha=0.9)
            flagged = np.array([row["flagged"] == "True" for row in subset])
            ax.scatter(x[flagged], values[flagged], s=28, color=COLORS[route], zorder=3)
            if ax == axes[0] and route == "global":
                for index in ORIGINAL:
                    ax.annotate(f"{index}→{index + 1}", (index, values[index - 1]),
                                xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.22)
    axes[0].set_title("Truck · 250 adjacent edges · one frozen feature and match database", loc="left", pad=38)
    axes[0].set_ylim(0, 198)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncols=3, frameon=False)
    axes[1].set_ylim(0, 188)
    axes[2].set_yscale("log")
    axes[2].set_xlabel("Edge index in frozen file order (i → i + 1)")
    fig.savefig(run / "adjacent_edges.png", dpi=160)
    plt.close(fig)


def trajectory_plot(run, pose_rows):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 6.6), sharex=True, sharey=True, layout="constrained")
    for ax, route in zip(axes, LABELS):
        subset = [row for row in pose_rows if row["route"] == route]
        cx, cz = numeric(subset, "aligned_x"), numeric(subset, "aligned_z")
        rx, rz = numeric(subset, "reference_x"), numeric(subset, "reference_z")
        ax.plot(rx, rz, color="#6e6a65", ls="--", lw=2, label="Public reference A")
        ax.plot(cx, cz, color=COLORS[route], lw=1.1, alpha=0.85, label=LABELS[route])
        dev = np.array([row["split"] == "development" for row in subset])
        ax.scatter(cx[dev], cz[dev], s=11, facecolor="white", edgecolor=COLORS[route],
                   linewidth=0.9, label="Development views")
        if route == "global":
            for idx, offset_x, offset_z in zip(ORIGINAL, (-50, 12, 52), (48, -50, 30)):
                x, z = cx[idx - 1:idx + 1], cz[idx - 1:idx + 1]
                color = "#8d3615"
                ax.plot(x, z, lw=1.7, color=color)
                ax.annotate(f"{idx}→{idx + 1}", (np.mean(x), np.mean(z)),
                            color=color, fontsize=9, xytext=(offset_x, offset_z), textcoords="offset points",
                            ha="center", arrowprops={"arrowstyle": "-", "color": color, "lw": 0.9})
        ax.set_xlabel("A reference x (scene units)")
        ax.set_title(LABELS[route])
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", frameon=False, fontsize=8)
    axes[0].set_ylabel("A reference z (scene units)")
    fig.suptitle("Camera centers aligned to public A using 220 training centers", x=0.02, ha="left")
    fig.savefig(run / "aligned_trajectories.png", dpi=160)
    plt.close(fig)


def original_pairs(run, edge_rows):
    frames = {row["frame_id"]: row for row in json.loads((run / "frames.json").read_text())}
    fig, axs = plt.subplots(3, 2, figsize=(11.4, 10.2), layout="constrained")
    for axes, index in zip(axs, ORIGINAL):
        for ax, frame_id in zip(axes, (index, index + 1)):
            path = frames[frame_id]["path"]
            with Image.open(path) as image:
                ax.imshow(image.convert("RGB"))
            ax.set_axis_off()
            ax.set_title(Path(path).name, loc="left")
        global_row, incremental_row = [
            next(r for r in edge_rows if r["route"] == route and int(r["edge_index"]) == index) for route in LABELS
        ]
        g, c = float(global_row["optical_axis_turn_deg"]), float(incremental_row["optical_axis_turn_deg"])
        axes[1].set_title(f"{axes[1].get_title(loc='left')}    Axis {g:.2f}° GLOMAP / {c:.2f}° incremental", loc="left")
    fig.suptitle("Unmodified source frames at the three recurring discontinuities", x=0.02, ha="left")
    fig.savefig(run / "original_jump_pairs.jpg", dpi=135)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    edge_rows = rows(args.run / "adjacent_edges.csv")
    edge_plot(args.run, edge_rows)
    trajectory_plot(args.run, rows(args.run / "per_frame.csv"))
    original_pairs(args.run, edge_rows)


if __name__ == "__main__":
    main()
