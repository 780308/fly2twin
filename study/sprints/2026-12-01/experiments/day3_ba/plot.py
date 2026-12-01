#!/usr/bin/env python3
"""Plot final track retention and downstream depth support before and after BA."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("run", type=Path)
a = p.parse_args()
with (a.run / "trace/edge_tracks.csv").open(newline="") as f:
    traces = [r for r in csv.DictReader(f) if r["pre_registered_jump"] == "True"]
with (a.run / "results/per_frame.csv").open(newline="") as f:
    metric = list(csv.DictReader(f))
depth = json.loads((a.run / "downstream/sensitivity.json").read_text())["runs"]

fig, ax = plt.subplots(2, 2, figsize=(11.4, 7.9), layout="constrained")
colors = {"global": "#ba491e", "incremental": "#156480"}
labels = {"global": "GLOMAP", "incremental": "Incremental COLMAP"}
for i, route in enumerate(labels):
    cut = [r for r in traces if r["route"] == route]
    matches = np.array([int(r["same_final_track"]) for r in cut])
    all_inliers = np.array([int(r["db_verified_inliers"]) for r in cut])
    positions = np.arange(3) + (i - .5) * .36
    ax[0, 0].bar(positions, 100 * matches / all_inliers, .34, color=colors[route], label=labels[route])
    for x, n, total in zip(positions, matches, all_inliers):
        ax[0, 0].text(x, 100 * n / total + 1.5, f"{n}/{total}", ha="center", fontsize=8, color=colors[route])
    for mode, style in (("original", "-"), ("refine_focal", "--")):
        rows = [r for r in metric if r["route"] == route + "_" + mode]
        ax[1, i].plot([int(r["frame_id"]) for r in rows],
                      [float(r["reference_so3_error_deg"]) for r in rows],
                      style, color=colors[route], lw=1.1, label=mode.replace("_", " "))
    ax[1, i].set_title(labels[route] + " against reference A")
    ax[1, i].set_yscale("log")
    ax[1, i].set_ylim(.01, 230)
    ax[1, i].legend(frameon=False, fontsize=8)
    ax[1, i].set_xlabel("Frame ID")
    for v in (69, 109, 226):
        ax[1, i].axvline(v, lw=.65, ls=":", color="#666666")
    stages = [depth[route + "_" + mode]["fraction"] * 100 for mode in ("original", "fixed", "refine_focal")]
    ax[0, 1].plot(np.arange(3), stages, "o-", color=colors[route], label=labels[route])
ax[0, 0].set_xticks(np.arange(3), ["69→70", "109→110", "226→227"])
ax[0, 0].set_ylim(0, 100)
ax[0, 0].set_title("Verified DB match endpoints on the same final 3D point")
ax[0, 0].set_ylabel("Verified direct inliers (%)")
ax[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
ax[0, 1].set_title("Fixed historical D depth · 132,110 candidate pixels")
ax[0, 1].set_ylabel("Multiview support (%)")
ax[0, 1].set_xticks(np.arange(3), ["Original", "Fixed intrinsics", "Refine focal"])
ax[0, 1].set_ylim(55, 104)
ax[0, 1].legend(frameon=False, fontsize=8)
ax[1, 0].set_ylabel("Full orientation error (°; log scale)")
for panel in ax.flat:
    panel.grid(axis="y", alpha=.2)
fig.savefig(a.run / "frontend_diagnostics.png", dpi=160)

fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True, layout="constrained")
for ax, route in zip(axes, labels):
    initial = [r for r in metric if r["route"] == route + "_original"]
    focal = [r for r in metric if r["route"] == route + "_refine_focal"]
    ax.plot([float(r["reference_x"]) for r in initial], [float(r["reference_z"]) for r in initial],
            color="#77746c", linestyle="--", linewidth=2.0, label="Public A reference")
    ax.plot([float(r["aligned_x"]) for r in initial], [float(r["aligned_z"]) for r in initial],
            color=colors[route], linewidth=1.5, label=labels[route] + " original")
    ax.plot([float(r["aligned_x"]) for r in focal], [float(r["aligned_z"]) for r in focal],
            color="#222222", linewidth=0.9, linestyle=":", label="After BA, focal refinement")
    ax.set_xlabel("Reference A x (scene units)")
    ax.set_title(labels[route])
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=.20)
axes[0].set_ylabel("Reference A z (scene units)")
fig.suptitle("Camera centers after training-only Sim(3) alignment to A", x=.02, ha="left")
fig.savefig(a.run / "after_ba_trajectories.png", dpi=160)
