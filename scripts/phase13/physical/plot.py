"""Draw selected frozen cases and their static evidence in world coordinates."""

from math import ceil

import numpy as np
import shapely as shp

from .evaluate import load
from .freeze import MARGIN, QUERIES, RADIUS, ObservationMap, digest
from .grid import line_xy


def plot(run, evidence_path, out, cases):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    queries = run / QUERIES
    frozen = load(queries)
    evidence = load(evidence_path)
    if evidence["queries_sha256"] != digest(queries):
        raise ValueError("Evaluated cases do not use the requested frozen roster")
    paths = {row["id"]: row for row in evidence["paths"]}
    grid = ObservationMap.read(run / frozen["construction_map"])
    if not cases:
        raise ValueError("Select at least one evaluated case")
    fig, axs = plt.subplots(ceil(len(cases) / 2), 2, figsize=(10.2, 4.7 * ceil(len(cases) / 2)), squeeze=False)
    extents = np.r_[grid.origin, grid.origin + grid.cell * np.array(grid.state.shape)][[0, 2, 1, 3]]
    colors = ["#b4b9be", "#e7ecdc", "#42352d"]
    drawn_labels = set()
    for axis, case in zip(axs.flat, cases):
        row = paths[case]
        axis.imshow(grid.state.T, origin="lower", extent=extents, interpolation="nearest",
                    cmap=ListedColormap(colors), vmin=-1, vmax=1)
        line = line_xy([row["start"], row["goal"]])
        for radius, style, color in ((RADIUS, "-", "#147b64"), (RADIUS + MARGIN, "--", "#8a6319")):
            x, y = line.buffer(radius, quad_segs=48).exterior.xy
            axis.plot(x, y, linestyle=style, color=color, linewidth=1.5)
        axis.plot(*line.xy, "-o", color="#153d57", linewidth=1.6, markersize=3.5)
        routes = row["connectivity"]
        for proposal, color, style in ((routes["grid"]["body"].get("waypoints"), "#006158", ":"),
                                       (routes["external"].get("waypoints"), "#8e3d76", "-.")):
            if proposal:
                xy = np.array(proposal)[:, :2]
                axis.plot(*xy.T, linestyle=style, color=color, linewidth=2.5)
                drawn_labels.add(color)
        raw = row["fixed_segment"]["loaded_collision"]
        truth = row["reference"]["body"]
        nearest = []
        for result, color in ((raw["body"], "#b12d28"), (truth, "#4058a0")):
            contact = result.get("nearest_triangle")
            if contact:
                axis.plot(*np.array([contact["centerline_xy_m"], contact["surface_xy_m"]]).T,
                          ":", marker="x", color=color, linewidth=2)
                nearest.append(contact["surface_xy_m"])
                drawn_labels.add(color)
        grid_state = row["fixed_segment"]["grid"]["body"]["status"]
        second_line = [f"USD with margin {raw['with_margin']['status']}"]
        if truth.get("execution") == "EXECUTED":
            second_line.append(f"Reference {truth['status']}")
        if routes["external"]["status"] != "NOT_EXECUTED":
            second_line.append(f"D {routes['external']['status']}")
        axis.set(title=f"{case}  |  Grid {grid_state}  |  USD {raw['body']['status']}\n"
                       + "   ·   ".join(second_line),
                 xlabel="World X (m)", ylabel="World Y (m)", aspect="equal")
        xmin, ymin, xmax, ymax = line.buffer(RADIUS + MARGIN).bounds
        for sx, sy in nearest:
            xmin, xmax = min(xmin, sx), max(xmax, sx)
            ymin, ymax = min(ymin, sy), max(ymax, sy)
        mid = [(xmin + xmax) / 2, (ymin + ymax) / 2]
        extent = max(xmax - xmin, ymax - ymin) / 2 + .08
        axis.set(xlim=(mid[0] - extent, mid[0] + extent), ylim=(mid[1] - extent, mid[1] + extent))
    for axis in list(axs.flat)[len(cases):]:
        axis.set_visible(False)
    legend = [Patch(facecolor=colors[i], edgecolor="#666", label=label)
              for i, label in enumerate(("Unknown grid", "Free grid", "Occupied grid"))]
    legend.extend([Line2D([0], [0], color="#153d57", label="Frozen segment"),
                   Line2D([0], [0], color="#147b64", label="Physical footprint"),
                   Line2D([0], [0], color="#8a6319", linestyle="--", label="With extra margin")])
    legend.extend(Line2D([0], [0], color=color, linestyle=style, label=label)
                  for color, style, label in (("#006158", ":", "Grid path"), ("#8e3d76", "-.", "D path"),
                                              ("#b12d28", ":", "Nearest USD surface"),
                                              ("#4058a0", ":", "Nearest reference surface"))
                  if color in drawn_labels)
    fig.legend(handles=legend, loc="lower center", ncols=3, fontsize=9)
    fig.tight_layout(rect=(0, .065, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=175)
    plt.close(fig)
