"""Find a conservative non-revisiting route and draw its full-map evidence."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/phase6/dynamics"))
from safety import MapGuard


def graph_for(labels, label):
    cells = np.argwhere(labels == label)
    lookup = np.full(labels.shape, -1)
    lookup[tuple(cells.T)] = np.arange(len(cells))
    source, target = [], []
    for delta in ([1, 0], [0, 1]):
        dest = cells + delta
        inside = (dest < labels.shape).all(axis=1)
        src = np.flatnonzero(inside)
        dst = lookup[tuple(dest[inside].T)]
        source.extend(src[dst >= 0])
        target.extend(dst[dst >= 0])
    graph = coo_matrix((np.ones(2 * len(source)), (source + target, target + source)),
                       shape=(len(cells), len(cells))).tocsr()
    return graph, cells, lookup


def shortest_path(predecessors, source, dest):
    path = [dest]
    while path[-1] != source:
        next_cell = int(predecessors[path[-1]])
        if next_cell < 0:
            raise ValueError("Waypoints disconnected")
        path.append(next_cell)
    return np.array(path[::-1])


def direct_enough(guard, a, b, reserve):
    return guard.clearance(a, b) >= guard.margin + reserve


def simplify(guard, xy, reserve):
    indices = [0]
    i = 0
    while i < len(xy) - 1:
        j = next((j for j in range(len(xy) - 1, i, -1)
                  if direct_enough(guard, xy[i], xy[j], reserve)), i + 1)
        if not direct_enough(guard, xy[i], xy[j], 0.):
            raise ValueError(f"Inter-cell segment failed exact clearance at {xy[i]}, {xy[j]}")
        indices.append(j)
        i = j
    return xy[indices]


def section_count(xy):
    parts = np.floor(xy / 2.).astype(int)
    return len(np.unique(parts, axis=0))


def plan(map_path, model_path, output, targets=None):
    with np.load(map_path) as data:
        labels = data["components"]
        clearance = data["center_clearance_m"]
    model = json.loads(model_path.read_text())
    guard = MapGuard(map_path, model)
    sizes = np.bincount(labels.ravel())
    if len(sizes) < 2:
        raise ValueError("No conservative connected components")
    largest = sizes[1:].argmax() + 1
    result = []
    for label in np.argsort(sizes[1:])[::-1] + 1:
        graph, cells, lookup = graph_for(labels, label)
        if len(cells) <= 1024:
            dist = dijkstra(graph, directed=False)
            source_i, target_i = np.unravel_index(np.argmax(dist), dist.shape)
        else:
            sample = np.unique(np.linspace(0, len(cells) - 1, 32).astype(int))
            dist = dijkstra(graph, directed=False, indices=sample)
            src, target_i = np.unravel_index(np.argmax(dist), dist.shape)
            source_i = int(sample[src])
        result.append({"label": int(label), "cells": len(cells), "area_m2": len(cells) * guard.cell**2,
                       "bbox_m": (np.ptp(cells, axis=0) * guard.cell).tolist(),
                       "diameter_geodesic_m": float(dist.max() * guard.cell),
                       "diameter_search": "exact_all_pairs" if len(cells) <= 1024 else "32 sampled sources",
                       "four_neighbor_no_revisited_cell_upper_m": (len(cells) - 1) * guard.cell})
        if label == largest:
            selected = graph, cells, source_i, target_i
    graph, cells, source_i, target_i = selected
    centers = guard.origin + (cells + .5) * guard.cell
    if targets is None:
        targets_i = [source_i, target_i]
    else:
        targets_i = [int(np.argmin(np.linalg.norm(centers - target, axis=1))) for target in targets]
    legs = []
    for a, b in zip(targets_i, targets_i[1:]):
        _, previous = dijkstra(graph, directed=False, indices=a, return_predecessors=True)
        path = shortest_path(previous, a, b)
        legs.append(path)
    route_cells = np.concatenate([legs[0], *[leg[1:] for leg in legs[1:]]])
    if len(np.unique(route_cells)) != len(route_cells):
        raise ValueError("Candidate revisits a center cell")
    walking = centers[route_cells]
    polygon = np.vstack([simplify(guard, centers[leg], .01)[:-1] for leg in legs] + [walking[-1:]])
    lengths = np.linalg.norm(np.diff(polygon, axis=0), axis=1)
    headings = np.arctan2(np.diff(polygon[:, 1]), np.diff(polygon[:, 0]))
    turns = (np.diff(headings) + np.pi) % (2 * np.pi) - np.pi
    safe = [guard.clearance(a, b) for a, b in zip(polygon[:-1], polygon[1:])]
    if min(safe) < guard.margin:
        raise ValueError("Planned sweep violates the frozen margin")
    output.mkdir()
    record = {"map": str(map_path), "waypoints_xy_m": polygon.tolist(),
              "graph_path_xy_m": walking.tolist(), "graph_path_length_m": (len(walking) - 1) * guard.cell,
              "route_length_m": float(lengths.sum()), "segments_m": lengths.tolist(),
              "center_clearance_after_radius_lower_m": min(safe),
              "minimum_margin_m": guard.margin, "radius_m": guard.radius,
              "turn_angles_deg": np.degrees(turns).tolist(),
              "turns_over_25_deg": int((abs(turns) > np.deg2rad(25)).sum()),
              "graph_path_unique_cells": len(walking), "spatial_tiles_2m": section_count(walking),
              "components": result, "start_goal_separation_m": float(np.linalg.norm(polygon[0] - polygon[-1]))}
    (output / "route.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def plot(map_path, output, record, observed_path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    with np.load(map_path) as data:
        state, labels = data["state_2d"], data["components"]
        origin, cell = data["grid_origin_m"], float(data["resolution_m"])
    x0, y0 = origin[:2]
    x1, y1 = origin[:2] + np.array(state.shape) * cell
    extent = [x0, x1, y0, y1]
    fig, axes = plt.subplots(2, 2, figsize=(11, 10), layout="constrained")
    grid = ("#737d81", "#dce9ce", "#4b322d")
    for axis in axes.ravel():
        axis.set(xlabel="X (m)", ylabel="Y (m)", aspect="equal")
        axis.set_xlim(x0, x1)
        axis.set_ylim(y0, y1)
    ax = axes[0, 0]
    ax.imshow(state.T, origin="lower", extent=extent, cmap=ListedColormap(grid), vmin=-1, vmax=1)
    ax.set_title("Observed free (light), occupied (brown), unknown (gray)")
    if observed_path:
        with np.load(observed_path) as measured:
            camera = measured["camera_xyz_m"] if "camera_xyz_m" in measured else None
            floor = measured["floor_evidence_frames"] if "floor_evidence_frames" in measured else measured["floor_z_m"]
        if camera is not None:
            ax.plot(camera[:, 0], camera[:, 1], c="#007a84", linewidth=.7, label="Mocap camera")
            ax.legend(loc="lower right")
        art = axes[0, 1].imshow(floor.T, origin="lower", extent=extent, cmap="viridis")
        fig.colorbar(art, ax=axes[0, 1], shrink=.78)
        axes[0, 1].set_title("Floor evidence frames" if camera is not None else "Measured floor height (m)")
    else:
        axes[0, 1].imshow((state < 0).T, origin="lower", extent=extent, cmap="gray")
        axes[0, 1].set_title("Unknown mask")
    axes[1, 0].imshow((state < 0).T, origin="lower", extent=extent, cmap="gray")
    axes[1, 0].set_title("Unknown (white)")
    ax = axes[1, 1]
    ax.imshow(state.T, origin="lower", extent=extent, cmap=ListedColormap(grid), vmin=-1, vmax=1)
    ax.imshow(np.ma.masked_where(labels == 0, labels).T, origin="lower", extent=extent, cmap="tab20")
    path = np.array(record["waypoints_xy_m"])
    ax.plot(*path.T, c="#0e587a", linewidth=2.3)
    ax.scatter(*path[[0, -1]].T, c=["#32b067", "#f3ae3d"], edgecolors="black", s=30, zorder=4)
    ax.set_title(f"Safe centers and route ({record['route_length_m']:.2f} m)")
    fig.savefig(output / "coverage_route.webp", dpi=115)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("map", "model", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--observed", type=Path)
    p.add_argument("--targets", type=Path)
    a = p.parse_args()
    target = json.loads(a.targets.read_text()) if a.targets else None
    result = plan(a.map, a.model, a.output, target)
    if a.observed:
        plot(a.map, a.output, result, a.observed)
