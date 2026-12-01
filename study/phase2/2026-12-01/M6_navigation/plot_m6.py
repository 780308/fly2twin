"""Plot measured occupancy, inflated path support and per-view RGB metric binding errors."""

import argparse
import ast
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np


COLORS = {"open": "#006965", "narrow": "#705cb1", "detour_inflated_obstacle": "#e18a00",
          "unknown_boundary_safe": "#095eb8", "unknown_goal_rejected": "#605f61",
          "occupied_goal_rejected": "#b92533"}
SHOW = {"open": "Open", "narrow": "Narrow support", "detour_inflated_obstacle": "Detour around inflation",
        "unknown_boundary_safe": "Near unknown", "unknown_goal_rejected": "Unknown goal rejected",
        "occupied_goal_rejected": "Occupied goal rejected"}
STATE_COLORS = ["#e9e8e4", "#a3dbed", "#762c36"]


def style(ax):
    ax.set_xlabel("World x (m)")
    ax.set_ylabel("World y (m)")
    ax.set_aspect("equal", adjustable="box")


def labels_for_state():
    return [Patch(color=color, label=label) for color, label in zip(STATE_COLORS, ("Unknown", "Free", "Occupied"))]


def occupancy_figure(run, out, sensor):
    grid = np.load(run / "occupancy_retry/occupancy.npz")
    route_plan = json.loads((run / "path_tests/routes.json").read_text())
    low = grid["grid_origin_m"]
    high = low + np.array(grid["state"].shape) * grid["resolution_m"]
    layout = {"extent": (low[0], high[0], low[1], high[1]), "origin": "lower", "interpolation": "nearest"}
    maps = ListedColormap(STATE_COLORS)
    norm = BoundaryNorm([-1.5, -.5, .5, 1.5], maps.N)
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), layout="constrained")
    axes[0, 0].imshow(grid["state_2d"].T, cmap=maps, norm=norm, **layout)
    axes[0, 0].plot(*grid["pose_xyz"][:, :2].T, color="#383837", linewidth=.65, alpha=.75)
    trajectory = "FAST-LIO sensor path" if sensor == "LiDAR" else "Mocap sensor path"
    axes[0, 0].legend(handles=labels_for_state() + [Line2D([0], [0], color="#383837", label=trajectory)],
                      loc="lower left", fontsize=9)
    axes[0, 0].set_title("Three-state projection over body height")
    slice_index = 7
    height = grid["grid_origin_m"][2] + (slice_index + .5) * float(grid["resolution_m"])
    axes[0, 1].imshow(grid["state"][:, :, slice_index].T, cmap=maps, norm=norm, **layout)
    axes[0, 1].legend(handles=labels_for_state(), loc="lower left", fontsize=9)
    axes[0, 1].set_title(f"Three-state {sensor} slice at world z = {height:.2f} m")
    floor = np.ma.masked_where(grid["floor_evidence_frames"] < 2, grid["floor_model_z_m"])
    axes[1, 0].set_title("Observed floor support and floor height")
    floor_plot = axes[1, 0].imshow(floor.T, vmin=-.15, vmax=.15, cmap="BrBG", **layout)
    fig.colorbar(floor_plot, ax=axes[1, 0], shrink=.78, label="Fitted floor z (m)")
    axes[1, 1].imshow(grid["state_2d"].T, cmap=maps, norm=norm, alpha=.57, **layout)
    support = np.ma.masked_where(~grid["footprint_pass"], grid["footprint_pass"])
    axes[1, 1].imshow(support.T, cmap=ListedColormap(["#84cab0"]), vmin=0, vmax=1, alpha=.65, **layout)
    for route in route_plan["routes"]:
        label = route["label"]
        color = COLORS[label]
        a, b = np.asarray(route["start_goal_xyz"])
        planned = np.array(route["path_world_foot_xyz"])
        if len(planned):
            axes[1, 1].plot(planned[:, 0], planned[:, 1], color=color, linewidth=1.3)
        axes[1, 1].scatter([a[0]], [a[1]], color=color, marker="o", s=9)
        axes[1, 1].scatter([b[0]], [b[1]], color=color, marker="o" if len(planned) else "x", s=15)
        if not len(planned):
            axes[1, 1].plot([a[0], b[0]], [a[1], b[1]], color=color, linestyle=":", lw=.8)
    axes[1, 1].set_title("Footprint inflation and PhysX-checked routes")
    legend = [Line2D([0], [0], color=COLORS[key], lw=1.9, label=text) for key, text in SHOW.items()]
    axes[1, 1].legend(handles=legend, loc="lower left", fontsize=8)
    for ax in axes.flat:
        style(ax)
    prefix = "floor9" if sensor == "LiDAR" else "tum"
    fig.savefig(out / f"{prefix}_occupancy_paths.png", dpi=135)
    plt.close(fig)


def rgb_figure(run, out):
    with (run / "visual_clock/clock_costs.csv").open() as file:
        clock = list(csv.DictReader(file))
    with (run / "visual_ba_alignment/heldout.csv").open() as file:
        depth = list(csv.DictReader(file))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
    preferred = [r for r in clock if r["direction"] == "vendor_as_T_camera_from_lidar"]
    for column, label, style in (("fit_median_deg", "Fitting frames", "-"), ("holdout_median_deg", "Temporal holdout", "--")):
        axes[0].plot([float(r["offset_s"]) * 1e3 for r in preferred], [float(r[column]) for r in preferred],
                     style, label=label)
    axes[0].axvspan(-10, 20, color="#90c5cd", alpha=.35, label="Within 0.20° of fit minimum")
    axes[0].set(xlabel="RGB header offset to LiDAR clock (ms)", ylabel="Angular discrepancy P50 (°)",
                xlim=(-120, 120), title="Camera clock sweep")
    axes[0].legend(loc="upper center", fontsize=8)
    valid = [r for r in depth if int(r["depth_pairs"]) >= 20]
    axes[1].scatter([int(r["image"][:6]) for r in valid],
                    [ast.literal_eval(r["lidar_depth_abs_error_m_p50_p90_p95"])[0] for r in valid],
                    color="#09637a", alpha=.8, s=18, label="Posed Livox returns")
    shifted = [r for r in valid if int(r["shifted_cloud_pairs"]) >= 20]
    axes[1].scatter([int(r["image"][:6]) for r in shifted],
                    [ast.literal_eval(r["shifted_cloud_abs_depth_error_m_p50_p90_p95"])[0] for r in shifted],
                    color="#db8751", alpha=.45, s=14, label="Translated cloud control")
    axes[1].axhline(.10, color="#802d3a", linestyle=":", lw=1.2, label="Median depth gate")
    axes[1].set(xlabel="Frozen RGB sample index", ylabel="Within-image median depth error (m)",
                title="Held-out projection after external BA", yscale="log")
    axes[1].legend(loc="lower right", fontsize=8)
    fig.savefig(out / "floor9_rgb_binding.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("figures", type=Path)
    parser.add_argument("--rgbd", action="store_true")
    args = parser.parse_args()
    args.figures.mkdir(exist_ok=True, parents=True)
    occupancy_figure(args.run, args.figures, "RGB-D" if args.rgbd else "LiDAR")
    if not args.rgbd:
        rgb_figure(args.run, args.figures)
