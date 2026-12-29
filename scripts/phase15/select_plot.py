"""Render a vector-free comparison of the sealed low-view acquisition locations."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from scripts.phase12.runtime import read, sha


def plot(selection, out):
    seal = read(selection / "seal.json")
    selected_file = selection / "selected_sites.json"
    if sha(selected_file) != seal["products_sha256"][selected_file.name]:
        raise ValueError("Selections differ from the sealed file")
    metadata = read(selection / "primary/input.json")
    rows = metadata["sites"]
    scouts = {row["id"] for row in metadata["scouts"]}
    chosen = read(selected_file)
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.6), layout="constrained", sharex=True, sharey=True)
    for ax, group in zip(axes.flat, ("M36", "G36", "T36", "R36_13", "R36_37", "R36_73"), strict=True):
        pilot = [row["high"]["base_xy_m"] for row in rows if row["high"]["id"] in scouts]
        options = [row["low"]["base_xy_m"] for row in rows if row["high"]["id"] not in scouts]
        selected = [row["low"] for row in rows if row["site"] in chosen[group]]
        pos = np.asarray([row["base_xy_m"] for row in selected])
        forward = np.asarray([row["c2w"] for row in selected])[:, :2, 2]
        ax.scatter(*np.asarray(options).T, c="#c6ccd2", s=12, alpha=.75, edgecolors="none")
        ax.scatter(*np.asarray(pilot).T, c="#fcb965", s=23, alpha=.8, edgecolors="#76470c", linewidth=.25)
        ax.quiver(*pos.T, *forward.T, angles="xy", scale_units="xy", scale=7.5, width=.008,
                  color="#176c7a", pivot="tail", headlength=3.8, headaxislength=3.3, headwidth=3.2)
        ax.set_title(group.replace("_", " · seed "), fontweight="bold")
        ax.set_aspect("equal", adjustable="box")
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(length=3, labelsize=9)
        ax.grid(color="#e6e9ec", linewidth=.6)
        ax.set_axisbelow(True)
    fig.supxlabel("World x (m)", fontsize=11)
    fig.supylabel("World y (m)", fontsize=11)
    fig.suptitle("Low-view acquisition under the shared 362-frame budget", fontsize=15, fontweight="bold")
    markers = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#fcb965", markeredgecolor="#76470c",
               label="Shared high scout (72)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#c6ccd2", markeredgecolor="none",
               label="Other candidate (290)"),
        Line2D([0], [0], marker=">", color="none", markerfacecolor="#176c7a", markeredgecolor="none",
               label="Selected low station and heading (36)"),
    ]
    fig.legend(handles=markers, loc="outside lower center", frameon=False, ncols=3)
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("out", type=Path)
    plot(**vars(parser.parse_args()))
