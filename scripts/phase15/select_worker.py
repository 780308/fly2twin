"""Compute Phase XV selections in a worker that sees only shared pilot RGB-D."""

from collections import defaultdict
from itertools import pairwise
from pathlib import Path
import csv
import hashlib
import json
import resource
import sys
from time import perf_counter

import cv2
import numpy as np
from scipy.stats import rankdata

from scripts.phase14 import guided
from scripts.phase15.select_features import (
    FEATURE_SETTINGS, frustum, image_points, predicted_visibility, sparse_features, surface_points,
)


SETTINGS = {
    "random_seeds": [13, 37, 73],
    "stratified_seed": 15036,
    "groups_budget": {"scout_high": 72, "additional_high": 254, "additional_low": 36},
    "depth_scale": 5000,
    "geometry_weight": 1.,
    "task_weight": 1.,
    "features": FEATURE_SETTINGS,
}


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def save_table(path, rows):
    with path.open("w", newline="") as out:
        if rows:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def load_scouts(metadata, root):
    scouts, hashes = [], {}
    for row in metadata["scouts"]:
        name, pose = row["id"], np.asarray(row["c2w"])
        readings = []
        for mode, encoding in (("rgb", cv2.IMREAD_GRAYSCALE), ("depth", cv2.IMREAD_UNCHANGED)):
            relative = Path(mode) / (name + ".png")
            data = (root / relative).read_bytes()
            hashes[str(relative)] = hashlib.sha256(data).hexdigest()
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), encoding)
            shape = (metadata["height"], metadata["width"])
            if image is None or image.shape != shape:
                raise ValueError(f"Missing or invalid {relative}")
            readings.append(image)
        if readings[1].dtype != np.uint16:
            raise ValueError(f"Expected uint16 range depth {name}")
        scouts.append((name, pose, *readings))
    if len(scouts) != 72:
        raise ValueError("The selection worker must see exactly 72 high scouts")
    return scouts, hashes


def geometry_weights(scouts, candidates, k, width, height, floor_z):
    # Use the legacy floor-grid function on exactly the admitted depth images.
    readings = [(pose, depth) for _, pose, _, depth in scouts]
    points = guided.points_on_floor(readings, k)
    points[:, 2] += floor_z
    agree, free = np.zeros((2, len(points)), dtype="i4")

    def project(xyz, pose, far):
        if (width, height) == (640, 480):
            return guided.project(xyz, pose, k, far)
        uv, z = image_points(xyz, pose, k)
        keep = frustum(uv, z, width, height, far)
        return keep, z[keep], np.rint(uv[keep]).astype(int)

    for pose, depth in readings:
        indices, z, uv = project(points, pose, 6.)
        measured = depth[uv[:, 1], uv[:, 0]] / SETTINGS["depth_scale"]
        agree[indices] += abs(measured - z) <= .05
        free[indices] += measured - z > .05
    pool = points[(agree < 3) & ((agree > 0) | (free < 3))]
    weights = np.zeros((len(candidates), len(pool)))
    for i, pose in enumerate(candidates):
        indices, z, _ = project(pool, pose, 3.)
        weights[i, indices] = 1. / z
    return weights, len(points)


def percentile(scores):
    return (rankdata(scores, method="average") - 1) / (len(scores) - 1)


def task_marginal(support, indices, bins, occupancy):
    point_weight = 1. / (1 + occupancy)
    cells = [
        np.bincount(bins[i, found], weights=point_weight[found], minlength=16)
        for i, found in zip(indices, support, strict=True)
    ]
    gains = np.minimum(cells, FEATURE_SETTINGS["cell_cap"])
    return gains.sum(axis=1), gains


def choose(options, geom_weights, feature_bins, use_task):
    active = np.ones(len(options), dtype=bool)
    ground_occupancy = np.zeros(geom_weights.shape[1], dtype=int)
    feature_occupancy = np.zeros(feature_bins.shape[1], dtype=int)
    found = [np.flatnonzero(row >= 0) for row in feature_bins]
    chosen, steps = [], []
    for step in range(36):
        still = np.flatnonzero(active)
        geometric = (geom_weights @ (1. / (1 + ground_occupancy)))[still]
        # G36 still logs the task marginal distribution, which has no effect on its order.
        task, cells = task_marginal([found[i] for i in still], still, feature_bins, feature_occupancy)
        g_rank, t_rank = percentile(geometric), percentile(task)
        fallback = bool(use_task and np.ptp(task) == 0.)
        joint = SETTINGS["geometry_weight"] * g_rank + SETTINGS["task_weight"] * t_rank
        scores = joint if use_task and not fallback else geometric
        win = int(np.argmax(scores))
        i = still[win]
        covered = geom_weights[i] > 0
        steps.append({
            "step": step + 1, "site": options[i]["site"], "id": options[i]["id"],
            "geometry_gain": float(geometric[win]), "geometry_percentile": float(g_rank[win]),
            "geometry_in_frustum": int(covered.sum()),
            "first_geometry_cover": int(np.count_nonzero(covered & (ground_occupancy == 0))),
            "task_gain": float(task[win]), "task_percentile": float(t_rank[win]),
            "first_feature_cover": int(np.count_nonzero(feature_occupancy[found[i]] == 0)),
            "predicted_features": len(found[i]), "percentile_sum": float(joint[win]),
            "task_fallback": fallback, "candidates_remaining": len(still),
            **{f"cell_{j}": float(value) for j, value in enumerate(cells[win])},
        })
        active[i] = False
        chosen.append(i)
        ground_occupancy += covered
        feature_occupancy[found[i]] += 1
    return chosen, steps


def geometry_only_reference(geometry):
    # The independent Phase XIV update loop, used to verify the feature-off replay.
    weights = geometry.copy()
    membership, occupancy = [], np.zeros(geometry.shape[1])
    for _ in range(36):
        score = weights @ (1. / (1 + occupancy))
        i = int(np.argmax(score))
        if score[i] <= 0 or i in membership:
            raise ValueError("Exhausted Phase XIV geometry choices")
        membership.append(i)
        occupancy += weights[i] > 0.
        weights[i] = 0.
    return membership


def stratify(options, count, seed):
    # Preserve roster.split's proportional allocation, tie rule, and seeded within-stratum shuffle.
    rng = np.random.default_rng(seed)
    grouped = defaultdict(list)
    for i, row in enumerate(options):
        grouped[row["stratum"]].append(i)
    allocation = {key: count * len(group) // len(options) for key, group in grouped.items()}
    residual = sorted(grouped, key=lambda key: (-(count * len(grouped[key]) % len(options)), key))
    for key in residual[:count - sum(allocation.values())]:
        allocation[key] += 1
    chosen = []
    for key in sorted(grouped):
        rng.shuffle(grouped[key])
        chosen.extend(grouped[key][:allocation[key]])
    return sorted(chosen)


def manifests(metadata, selected):
    scouts = {row["id"] for row in metadata["scouts"]}
    sites, rows = metadata["sites"], {}
    budgets, acquisition = {}, {}
    for group, chosen in selected.items():
        low = set(chosen)
        assignments = [site["low"] if site["site"] in low else site["high"] for site in sites]
        identifiers = [row["id"] for row in assignments]
        if len(low) != 36 or len(identifiers) != 362 or not scouts.issubset(identifiers):
            raise ValueError(f"Wrong budget: {group}")
        rows[group] = identifiers
        ordered = [row for row in assignments if row["id"] in scouts]
        ordered += [row for row in assignments if row["id"] not in scouts]
        acquisition[group] = [row["id"] for row in ordered]
        moves = [(np.linalg.norm(np.subtract(a["base_xy_m"], b["base_xy_m"])),
                  a["height_m"] != b["height_m"]) for a, b in pairwise(ordered)]
        budgets[group] = dict(SETTINGS["groups_budget"], total=len(ordered),
                              height_switches=sum(int(switch) for _, switch in moves),
                              straight_xy_m=float(sum(distance for distance, _ in moves)))
    return rows, budgets, acquisition


def main(path, pilots, out, mode):
    start = perf_counter()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(13)
    metadata = json.loads(path.read_bytes())
    k = np.asarray(metadata["K"])
    scouts, hashes = load_scouts(metadata, pilots)
    xyz, support, errors, angles, centers, features = sparse_features(scouts, k)
    pair_rows = features.pop("pairs")
    frame_rows = features.pop("frames")
    features.update(mutual_matches=sum(row["mutual"] for row in pair_rows),
                    geometric_matches=sum(row["geometric"] for row in pair_rows),
                    supported_matches=sum(row["supported"] for row in pair_rows),
                    pair_count=len(pair_rows))
    if len(xyz):
        features["support_views"] = np.quantile(support.sum(axis=1), [0, .5, .9, 1]).tolist()
        features["pair_error_m"] = np.quantile(errors, [.5, .9, 1]).tolist()
        features["pair_angle_deg"] = np.quantile(angles, [0, .5, .9, 1]).tolist()
    save_table(out / "scout_frames.csv", frame_rows)
    save_table(out / "scout_pairs.csv", pair_rows)
    if mode == "formal":
        scout_ids = {row["id"] for row in metadata["scouts"]}
        options = [dict(site["low"], site=site["site"], stratum=site["stratum"])
                   for site in metadata["sites"] if site["high"]["id"] not in scout_ids]
        if len(options) != 290:
            raise ValueError("Wrong common candidate pool")
        poses = [np.asarray(row["c2w"]) for row in options]
        visibility_start = perf_counter()
        coarse = surface_points(scouts, k)
        status, bins = predicted_visibility(xyz, coarse, poses, k, metadata["width"], metadata["height"])
        visibility_elapsed = perf_counter() - visibility_start
        geom_start = perf_counter()
        geometry, grid_points = geometry_weights(
            scouts, poses, k, metadata["width"], metadata["height"], metadata["floor_z"])
        geom_elapsed = perf_counter() - geom_start
        pick_start = perf_counter()
        g, steps_g = choose(options, geometry, bins, use_task=False)
        ablated, steps_no_features = choose(options, geometry, bins[:, :0], use_task=True)
        if g != ablated or g != geometry_only_reference(geometry) or not all(x["task_fallback"] for x in steps_no_features):
            raise RuntimeError("Feature-off replay differs from old G36")
        t, steps_t = choose(options, geometry, bins, use_task=True)
        selected = {}
        for seed in SETTINGS["random_seeds"]:
            sample = np.random.default_rng(seed).choice(len(options), size=36, replace=False)
            selected[f"R36_{seed}"] = [options[i]["site"] for i in sorted(sample)]
        if "fixed_m36_sites" in metadata:
            selected["M36"] = metadata["fixed_m36_sites"]
            if not set(selected["M36"]) <= {row["site"] for row in options}:
                raise ValueError("Historical M36 contains an ineligible scout site")
        else:
            selected["M36"] = [options[i]["site"] for i in stratify(options, 36, SETTINGS["stratified_seed"])]
        selected["G36"] = [options[i]["site"] for i in g]
        selected["T36"] = [options[i]["site"] for i in t]
        assignments, budgets, acquisition = manifests(metadata, selected)
        save_json(out / "groups.json", assignments)
        save_json(out / "selected_sites.json", selected)
        save_json(out / "budgets.json", budgets)
        save_json(out / "acquisition_order.json", acquisition)
        save_table(out / "steps_G36.csv", steps_g)
        save_table(out / "steps_T36.csv", steps_t)
        save_table(out / "steps_T36_feature_off.csv", steps_no_features)
        candidate_rows = []
        for i, row in enumerate(options):
            _, unknown, blocked, visible = np.bincount(status[i], minlength=4).tolist()
            distribution = np.bincount(bins[i, bins[i] >= 0], minlength=16)
            candidate_rows.append({
                "site": row["site"], "id": row["id"], "stratum": row["stratum"],
                "unknown": unknown, "occluded": blocked, "visible": visible,
                "visible_cells": int(np.count_nonzero(distribution)),
                "geometry_in_frustum": int(np.count_nonzero(geometry[i])),
                **{f"cell_{j}": int(value) for j, value in enumerate(distribution)},
            })
        save_table(out / "predictions.csv", candidate_rows)
        np.savez_compressed(
            out / "predictions.npz", scout_ids=np.asarray([row["id"] for row in metadata["scouts"]]),
            scout_centers_m=centers, feature_xyz_m=xyz, feature_support=support,
            feature_max_pair_error_m=errors, feature_max_pair_angle_deg=angles,
            candidate_ids=np.asarray([row["id"] for row in options]), visibility=status, task_cell=bins,
        )
        features.update(
            floor_grid_points=grid_points, geometry_points=geometry.shape[1], surface_points=len(coarse),
            geometry_elapsed_s=geom_elapsed, visibility_elapsed_s=visibility_elapsed,
            pick_elapsed_s=perf_counter() - pick_start, fallback_rounds=int(sum(row["task_fallback"] for row in steps_t)),
            g_t_shared_sites=len(set(g) & set(t)), feature_off_exact=True,
        )
    save_json(out / "worker.json", {"mode": mode, "settings": SETTINGS, "scout_sha256": hashes, "measurements": features,
                                   "elapsed_s": perf_counter() - start,
                                   "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                   "versions": {"opencv": cv2.__version__, "numpy": np.__version__}})


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), sys.argv[4])
