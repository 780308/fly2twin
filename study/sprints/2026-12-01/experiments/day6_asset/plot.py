#!/usr/bin/env python3
"""Compare topology, fixed-alignment scan F score, and view-pixel hit rates."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("evaluation", type=Path)
a = p.parse_args()
names = {
    "baseline_raw": "Raw .025/.10", "finer_voxel_raw": "Raw .020/.10",
    "wider_truncation_raw": "Raw .025/.14", "base_120k": "Base 120k", "base_60k": "Base 60k",
    "filter_60faces": "Filter 60 faces", "finer_120k": "Finer voxel 120k", "wider_120k": "Wider truncation 120k",
}
with (a.evaluation / "comparison.csv").open(newline="") as f:
    rows = {r["candidate"]: r for r in csv.DictReader(f)}
labels = list(names.values())
indices = np.arange(len(names))
categories = ["#ae947e"] * 3 + ["#17688a"] * 5
fig, ax = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
for panel, key, title, unit, factor in (
    (ax[0, 0], "fscore", "Fixed laser crop · area samples · 5 mm F-score", "F-score (%)", 100),
    (ax[0, 1], "triangles", "Triangle count", "Triangles (thousands)", .001),
    (ax[1, 0], "components", "Connected components", "Components", 1),
):
    values = [float(rows[n][key]) * factor for n in names]
    panel.barh(indices, values, color=categories)
    panel.set_yticks(indices, labels)
    panel.invert_yaxis()
    panel.set_title(title)
    panel.set_xlabel(unit)
    panel.grid(axis="x", alpha=.2)
    panel.set_xlim(0, max(values) * 1.19)
    for i, v in enumerate(values):
        panel.text(v + max(values) * .02, i, f"{v:.2f}" if key == "fscore" else f"{v:.0f}", va="center", fontsize=8)
panel = ax[1, 1]
for key, label, color in (("full", "Full view", "#334355"), ("central_rectangle", "Central rectangle", "#247469"),
                           ("upper_strip", "Upper quarter", "#be4c32"), ("lower_strip", "Lower quarter", "#7265a9")):
    values = [int(rows[n][f"dev_{key}_hits"]) / int(rows[n][f"dev_{key}_rays"]) * 100 for n in names]
    panel.plot(values, indices, ".-", label=label, color=color)
panel.set_yticks(indices, labels)
panel.invert_yaxis()
panel.set_xlim(0, 105)
panel.set_xlabel("Positive first hits (%)")
panel.set_title("31 frozen development views")
panel.legend(frameon=True, facecolor="white", loc="center", fontsize=8)
panel.grid(axis="x", alpha=.2)
fig.savefig(a.evaluation / "candidate_comparison.png", dpi=150)
