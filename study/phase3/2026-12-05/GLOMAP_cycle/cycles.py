"""Measure every triangle and quadrangle on the frozen native relative rotations."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pycolmap as pc
from scipy.spatial.transform import Rotation


def distribution(values):
    values = np.asarray(values)
    if not len(values):
        return None
    return dict(zip(("min", "p10", "p50", "p90", "max"),
                    np.quantile(values, [0, .1, .5, .9, 1]).tolist()))


def pair_id(a, b):
    return pc.image_pair_to_pair_id(min(a, b), max(a, b))


def adjacency(image_ids, pairs):
    neighbors = {i: set() for i in image_ids}
    for a, b in pairs:
        neighbors[a].add(b)
        neighbors[b].add(a)
    return neighbors


def connected_size(neighbors):
    found = set()
    pending = [min(neighbors)]
    while pending:
        node = pending.pop()
        if node in found:
            continue
        found.add(node)
        pending.extend(neighbors[node] - found)
    return len(found)


def simple_cycles(neighbors):
    for a in sorted(neighbors):
        for b, c in combinations(sorted(node for node in neighbors[a] if node > a), 2):
            if c in neighbors[b]:
                yield a, b, c
            for mid in sorted(neighbors[b] & neighbors[c]):
                if mid > a:
                    yield a, b, mid, c


def alternate_path(cycle, a, b):
    start = cycle.index(a)
    direction = -1 if cycle[(start + 1) % len(cycle)] == b else 1
    return tuple(cycle[(start + direction * j) % len(cycle)] for j in range(len(cycle)))


def independent_paths(paths):
    shared = set()
    selected = []
    for item in sorted(paths, key=lambda row: (len(row["path"]), row["path"])):
        edges = set(item["edges"])
        if not edges & shared:
            selected.append(item)
            shared.update(edges)
    return selected


def consensus(independent, threshold):
    if not independent:
        return None, []
    rotations = Rotation.concatenate([item["rotation"] for item in independent])
    distances = np.rad2deg(np.stack([(rotation.inv() * rotations).magnitude() for rotation in rotations]))
    mask = distances <= threshold
    center = min(range(len(independent)), key=lambda j: (-int(mask[j].sum()), float(np.median(distances[j])), j))
    return independent[center], [row for row, keep in zip(independent, mask[center]) if keep]


def diagnose(cache, frames, pair_data, cfg):
    frame_ids = {im.image_id: frames[im.name] for im in cache.images.values()}
    pairs = {identifier: pc.pair_id_to_image_pair(identifier) for identifier in pair_data}
    rotations = {}
    for identifier, (a, b) in pairs.items():
        rotation = Rotation.from_quat(pair_data[identifier]["pair_cam2_from_cam1"]["quat_xyzw"])
        rotations[a, b] = rotation
        rotations[b, a] = rotation.inv()
    neighbors = adjacency(frame_ids, pairs.values())
    if connected_size(neighbors) != len(frame_ids):
        raise ValueError("frozen view graph is split")
    # The native relative pose maps local camera coordinates at a to b.
    def chain(path):
        transform = Rotation.identity()
        for a, b in zip(path[:-1], path[1:]):
            transform = rotations[a, b] * transform
        return transform

    cycles, paths, cycle_members = [], defaultdict(list), []
    for cycle in simple_cycles(neighbors):
        residual = float(np.rad2deg(chain((*cycle, cycle[0])).magnitude()))
        members = [pair_id(a, b) for a, b in zip(cycle, (*cycle[1:], cycle[0]))]
        cycles.append({"cycle": len(cycles) + 1, "length": len(cycle),
                       "image_ids": " ".join(map(str, cycle)),
                       "frame_ids": " ".join(str(frame_ids[i]) for i in cycle),
                       "closure_deg": residual, "pair_ids": " ".join(map(str, members))})
        cycle_members.append(members)
        for identifier in members:
            a, b = pairs[identifier]
            path = alternate_path(cycle, a, b)
            paths[identifier].append({"cycle": len(cycles), "path": path, "residual": residual,
                                      "edges": [pair_id(u, v) for u, v in zip(path[:-1], path[1:])],
                                      "rotation": chain(path)})
    if len({row["image_ids"] for row in cycles}) != len(cycles):
        raise ValueError("loop enumeration has duplicates")

    contenders, edge_rows, evidence, selected_witnesses = [], [], [], {}
    weights = {}
    robust = cfg["robust_prune"]
    weighted = cfg["cycle_weight"]
    targets = {tuple(edge): "target" for edge in cfg["diagnosis"]["target_edges"]}
    targets.update({tuple(edge): "neighbor" for edge in cfg["diagnosis"]["neighbor_edges"]})
    for identifier, (a, b) in sorted(pairs.items()):
        local = paths[identifier]
        chosen = independent_paths(local)
        center, witnesses = consensus(chosen, robust["alternative_rotation_consensus_deg"])
        selected_witnesses[identifier] = witnesses
        by_length = Counter(len(item["path"]) for item in local)
        relation = targets.get(tuple(sorted((frame_ids[a], frame_ids[b]))), "background")
        all_residuals = distribution([item["residual"] for item in local]) or {}
        independent_residuals = distribution([item["residual"] for item in chosen]) or {}
        median = independent_residuals.get("p50")
        weight = 1.0 if len(chosen) < weighted["min_independent_paths"] else max(
            weighted["floor"], 1 / np.hypot(1, median / weighted["scale_deg"]))
        weights[identifier] = float(weight)
        eligible = (len(chosen) >= robust["min_independent_paths"]
                    and median >= robust["min_median_independent_residual_deg"]
                    and len(witnesses) >= robust["min_alternative_rotation_consensus_paths"]
                    and len(witnesses) / len(chosen) >= robust["min_alternative_rotation_consensus_fraction"]
                    and center["residual"] >= robust["min_median_independent_residual_deg"])
        row = {"pair_id": identifier, "image_a": a, "image_b": b, "frame_a": frame_ids[a], "frame_b": frame_ids[b],
               "role": relation, "inliers": pair_data[identifier]["cached_inliers"],
               "two_view_config": pair_data[identifier]["config"], "triangles": by_length[3],
               "quadrangles": by_length[4], "independent_paths": len(chosen), "consensus_paths": len(witnesses),
               "consensus_center_residual_deg": center["residual"] if center is not None else None,
               **{f"all_{metric}_deg": all_residuals.get(metric) for metric in ("min", "p10", "p50", "p90", "max")},
               **{f"independent_{metric}_deg": independent_residuals.get(metric) for metric in ("min", "p10", "p50", "p90", "max")},
               "cycle_weight": float(weight), "prune_eligible": eligible}
        edge_rows.append(row)
        if eligible:
            contenders.append(row)
        for item in chosen:
            evidence.append({"pair_id": identifier, "cycle_id": item["cycle"],
                             "alternative_frame_path": " ".join(str(frame_ids[i]) for i in item["path"]),
                             "residual_deg": item["residual"],
                             "in_consensus": any(item is witness for witness in witnesses)})
    row_by_id = {row["pair_id"]: row for row in edge_rows}
    competition = []
    for identifier, row in row_by_id.items():
        if row["role"] == "background":
            continue
        relevant = Counter(other for item in paths[identifier] if item["residual"] >= 20
                           for other in cycle_members[item["cycle"] - 1] if other != identifier)
        for other, count in sorted(relevant.items(), key=lambda item: (
                -item[1], -(row_by_id[item[0]]["independent_p50_deg"] or -1), item[0])):
            rival = row_by_id[other]
            competition.append({"focus_pair_id": identifier, "focus_role": row["role"],
                                "focus_frame_a": row["frame_a"], "focus_frame_b": row["frame_b"],
                                "rival_pair_id": other, "rival_frame_a": rival["frame_a"], "rival_frame_b": rival["frame_b"],
                                "shared_conflicting_cycles": count, "rival_verified_inliers": rival["inliers"],
                                "rival_independent_paths": rival["independent_paths"],
                                "rival_independent_p50_deg": rival["independent_p50_deg"]})

    # For each frame, retain unique inlier keypoints from every surviving incident edge.
    incident = defaultdict(dict)
    corr = cache.correspondence_graph
    for identifier, (a, b) in pairs.items():
        matches = corr.extract_matches_between_images(a, b)
        incident[a][identifier] = set(matches[:, 0].tolist())
        incident[b][identifier] = set(matches[:, 1].tolist())
    original_counts = {image: len(set.union(*keypoints.values())) for image, keypoints in incident.items()}
    removed, decisions = set(), []
    for row in sorted(contenders, key=lambda r: (-r["consensus_paths"], -r["independent_p50_deg"], r["pair_id"])):
        identifier, a, b = row["pair_id"], row["image_a"], row["image_b"]
        removed_after = removed | {identifier}
        remaining = {node: [points for edge, points in incident[node].items() if edge not in removed_after]
                     for node in (a, b)}
        fractions = {node: len(set().union(*remaining[node])) / original_counts[node] for node in (a, b)}
        witness_count = sum(not (set(item["edges"]) & removed_after) for item in selected_witnesses[identifier])
        neighbors[a].remove(b)
        neighbors[b].remove(a)
        nconnected = connected_size(neighbors)
        reason = "removed"
        if nconnected != len(frame_ids):
            reason = "protected_bridge"
        elif min(map(len, remaining.values())) < robust["min_remaining_endpoint_neighbors"]:
            reason = "protected_endpoint_neighbors"
        elif min(fractions.values()) < robust["min_endpoint_inlier_keypoint_retention"]:
            reason = "protected_endpoint_keypoints"
        elif witness_count < robust["min_alternative_rotation_consensus_paths"]:
            reason = "protected_consensus_witnesses"
        elif len(removed) >= robust["max_removed_edges"]:
            reason = "budget"
        if reason == "removed":
            removed.add(identifier)
        else:
            neighbors[a].add(b)
            neighbors[b].add(a)
        decisions.append({**row, "remaining_neighbors_a": len(remaining[a]), "remaining_neighbors_b": len(remaining[b]),
                          "retained_inlier_keypoint_fraction_a": fractions[a], "retained_inlier_keypoint_fraction_b": fractions[b],
                          "proposed_connected_images": nconnected, "surviving_consensus_paths": witness_count,
                          "decision": reason})
    return {"cycles": cycles, "edges": edge_rows, "paths": evidence, "competition": competition,
            "decisions": decisions, "removed": removed, "weights": weights,
            "filtered_graph_connected_images": connected_size(neighbors)}
