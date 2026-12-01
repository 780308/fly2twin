"""Plot the actual D40 window memberships and the synthetic revisit wall gaps."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


def read(path):
    return json.loads(path.read_text())


def main(run, synthetic, out):
    use = ("16-12-4", "16-8-8", "40-30-10")
    figure, (windows, wall) = plt.subplots(
        1, 2, figsize=(10.7, 3.7), width_ratios=(1.46, 1), layout="constrained")
    y = 0
    labels = []
    colors = ("#348b87", "#2d6d9c", "#796aa1")
    for i, (name, color) in enumerate(zip(use, colors)):
        plan = read(run / f"depth-{name}/windows.json")
        index = {fid: j for j, fid in enumerate(plan["train_rgb_frame_ids"], 1)}
        for window in plan["windows"]:
            ids = set(window["new"])
            for fid in window["idx"]:
                windows.barh(y, 1, left=index[fid]-.5, height=.66, color=color,
                             alpha=1.0 if fid in ids else .31, edgecolor="white", linewidth=.13)
            labels.append((y, f"{name.replace('-', '/')} · {window['id']}"))
            y += 1
        if i != len(use)-1:
            windows.axhline(y-.35, color="#afbbc3", linewidth=.6)
            y += .45
    windows.invert_yaxis()
    windows.set(yticks=[pos for pos, _ in labels], yticklabels=[label for _, label in labels],
                xticks=(1, 8, 16, 24, 32, 40), xlabel="Ordinal in frozen D40 training list",
                xlim=(.5, 40.5), title="Window ownership and repeated context")
    windows.legend(handles=[Patch(color="#2d6d9c", label="Depth owner"),Patch(color="#2d6d9c", alpha=.31,
                           label="Repeated frame")], loc="upper center", bbox_to_anchor=(.5,-.23), ncol=2,
                           fontsize=8, frameon=False)
    samples = read(synthetic)["revisit"]["samples"]
    amount = 100*np.expm1([p["injected_log_scale"] for p in samples])
    for key, label, color in (("wall_gap_before", "Before", "#ae4e3d"), ("wall_gap_after", "After revisit", "#2d6d9c")):
        gap = 100*np.array([p[key] for p in samples])
        wall.plot(amount, gap, "o-", lw=2, label=label, color=color)
    wall.set(xlabel="Injected second-window depth gain (%)", ylabel="Separation at same wall (cm)",
             title="Known-wall synthetic revisit", ylim=(0, 10))
    wall.legend(frameon=False)
    wall.grid(axis="y", color="#e2e9ec")
    for ax in (windows, wall):
        ax.spines[["top", "right"]].set_visible(False)
    figure.savefig(out, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("windows", type=Path)
    p.add_argument("synthetic", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("Choose a new figure destination")
    main(a.windows, a.synthetic, a.output)
