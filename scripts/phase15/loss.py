"""Trace the ICL development Q20 difference through measured support and retained surface."""

import argparse
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import resource
from time import perf_counter

import cv2
import numpy as np
import open3d as o3d

from scripts.phase12.runtime import now, sha, write
from scripts.phase15.select_worker import save_table


ARMS = ("G36", "T36", "M36")
ALL_ARMS = (*ARMS, "R36_13", "R36_37", "R36_73")
AGE = ("fov_out", "range_out", "depth_missing", "foreground", "surface_behind", "support",
       "support_025", "support_100", "support_low", "target_below_05", "target_over_6",
       "distinct_cells", "incoming_45deg_bins")
TOLERANCE = .05
Q20 = .20
STEP = 12


class Inputs:
    def __init__(self):
        self.opened = {}

    def digest(self, path, expected=None):
        actual = sha(path)
        self.record(path, actual, expected)
        return actual

    def record(self, path, digest, expected=None):
        key = str(path.resolve())
        if expected is not None and digest != expected:
            raise ValueError(f"Input digest changed: {path}")
        if key in self.opened and self.opened[key]["sha256"] != digest:
            raise ValueError(f"Input changed between reads: {path}")
        self.opened[key] = {"sha256": digest, "bytes": path.stat().st_size}

    def data(self, path, expected=None):
        contents = path.read_bytes()
        self.record(path, hashlib.sha256(contents).hexdigest(), expected)
        return contents

    def json(self, path, expected=None):
        import json
        return json.loads(self.data(path, expected))

    def rows(self, path, expected=None):
        return list(csv.DictReader(self.data(path, expected).decode().splitlines()))

    def npy(self, path, expected):
        from io import BytesIO
        return np.load(BytesIO(self.data(path, expected)), allow_pickle=False)


def by_id(rows):
    found = {r["id"]: r for r in rows}
    if len(found) != len(rows):
        raise ValueError("Duplicate roster ID")
    return found


def sample(build, query, reference, checked, quality_assets):
    query_hash = checked.digest(query)
    rows = checked.json(query, query_hash)["frames"]
    if len(rows) != 160 or any(not row["id"].startswith("dev") for row in rows):
        raise ValueError("Expected the frozen ICL development roster")
    captured = checked.json(reference / "manifest.json")
    if captured["input_sha256"] != query_hash or len(captured["frames"]) != len(rows):
        raise ValueError("Reference capture and query roster differ")
    capture_rows = by_id(captured["frames"])
    observers = {}
    for arm in ARMS:
        directory = build / "observe" / arm / "dev"
        descriptor = checked.json(directory / "manifest.json")
        if descriptor["requests_sha256"] != query_hash or len(descriptor["frames"]) != len(rows):
            raise ValueError(f"Observer roster mismatch: {arm}")
        observers[arm] = directory, by_id(descriptor["frames"])
    fragments, groups, fields = [], [], defaultdict(list)
    start = 0
    for row in rows:
        height = round(row["height_m"] * 100)
        if height not in (18, 140):
            continue
        name = row["id"]
        ref_row = capture_rows[name]
        if (any(row[key] != ref_row[key] for key in ("c2w", "K", "width", "height"))
                or row["width"] != 640 or row["height"] != 480):
            raise ValueError(f"Unmatched camera: {name}")
        y, x = np.mgrid[STEP // 2:row["height"]:STEP, STEP // 2:row["width"]:STEP]
        z_full = checked.npy(reference / "z" / (name + ".npy"), ref_row["sha256"]["z"])
        valid = (z_full[y, x] > 0) & np.isfinite(z_full[y, x])
        y, x = y[valid], x[valid]
        rgb = cv2.imdecode(np.frombuffer(checked.data(reference / "rgb" / (name + ".png"),
                                                       ref_row["sha256"]["rgb"]), dtype="uint8"),
                           cv2.IMREAD_GRAYSCALE).astype("float32")
        average = cv2.boxFilter(rgb, -1, (9, 9))
        average_square = cv2.boxFilter(rgb * rgb, -1, (9, 9))
        std = np.sqrt(np.maximum(0, average_square[y, x] - average[y, x] ** 2))
        z = z_full[y, x]
        uv = np.column_stack((x, y, np.ones(len(x))))
        pose = np.asarray(row["c2w"])
        fragments.append((np.linalg.solve(row["K"], uv.T).T * z[:, None]) @ pose[:3, :3].T + pose[:3, 3])
        groups.append((name, row["segment"], height, slice(start, start + len(z))))
        start += len(z)
        for key, values in (("x", x), ("y", y), ("z_reference", z), ("gray_std", std)):
            fields[key].append(values)
        for arm, (directory, manifest) in observers.items():
            obs = manifest[name]
            q = quality_assets[arm][name]
            if q["z_sha256"] != obs["z_sha256"] or q["target_sha256"] != ref_row["sha256"]["z"]:
                raise ValueError("Full-image score and sampled images differ")
            rendered = checked.npy(directory / "z" / (name + ".npy"), obs["z_sha256"])
            ref_valid = np.isfinite(z_full) & (z_full > 0)
            pred_valid = np.isfinite(rendered) & (rendered > 0)
            good = ref_valid & pred_valid & (np.abs(rendered - z_full) <= Q20)
            if (int(good.sum()) != int(q["good"]) or int(ref_valid.sum()) != int(q["reference"])
                    or int((ref_valid & ~pred_valid).sum()) != int(q["missing"])):
                raise ValueError(f"Full pixel recomputation disagrees on {arm}/{name}")
            fields[arm + "_z"].append(rendered[y, x])
    if len(groups) != 80 or sum(height == 18 for _, _, height, _ in groups) != 40:
        raise ValueError("Unequal low/high sample. Expect 40 each")
    return np.concatenate(fragments), groups, {k: np.concatenate(v) for k, v in fields.items()}


def arm_inputs(build, selection, checked):
    seal = checked.json(selection / "seal.json")
    assignments = checked.json(selection / "groups.json", seal["products_sha256"]["groups.json"])
    if any(len(frames) != 362 for frames in assignments.values()) or set(assignments) != set(ALL_ARMS):
        raise ValueError("Missing sealed 362-frame groups")
    union = {}
    for index, arm in enumerate(ARMS):
        root = build / "inputs" / arm
        manifest = checked.json(root / "manifest.json")
        if [r["id"] for r in manifest["frames"]] != assignments[arm]:
            raise ValueError(f"Actual inputs diverge from sealed group {arm}")
        for row in manifest["frames"]:
            name = row["id"]
            item, consumers = union.setdefault(name, (row, []))
            if (item["c2w"] != row["c2w"] or item["K"] != row["K"] or item["cell"] != row["cell"]
                    or item["sha256"]["depth"] != row["sha256"]["depth"] or row["depth"] != f"depth/{name}.png"):
                raise ValueError(f"Shared frame calibration or payload differs: {name}")
            consumers.append((index, root / row["depth"]))
    return sorted(union.values(), key=lambda item: (item[0]["cell"], item[0]["id"])), seal


def input_support(points, union, checked):
    amounts = np.zeros((len(ARMS), len(points), len(AGE)), dtype="uint16")
    dir_mask = np.zeros((len(ARMS), len(points)), dtype="uint8")
    same_cell = np.zeros_like(dir_mask, dtype=bool)
    cell = union[0][0]["cell"]
    for row, consumers in union:
        if row["cell"] != cell:
            amounts[:, :, 11] += same_cell
            same_cell.fill(False)
            cell = row["cell"]
        source = [checked.data(path, row["sha256"]["depth"]) for _, path in consumers]
        image = cv2.imdecode(np.frombuffer(source[0], dtype="uint8"), cv2.IMREAD_UNCHANGED)
        if image.shape != (480, 640) or image.dtype != np.uint16:
            raise ValueError("Invalid ingested construction depth")
        pose, k = np.asarray(row["c2w"]), np.asarray(row["K"])
        offsets = points - pose[:3, 3]
        local = offsets @ pose[:3, :3]
        z = local[:, 2]
        uv = local[:, :2] / np.maximum(z[:, None], 1.e-10) * np.diag(k)[:2] + k[:2, 2]
        inside = ((z > 0) & (uv[:, 0] >= -.5) & (uv[:, 0] < 639.5)
                  & (uv[:, 1] >= -.5) & (uv[:, 1] < 479.5))
        within = (z >= .5) & (z <= 6.)
        ids = np.flatnonzero(inside & within)
        u, v = np.rint(uv[ids]).astype(int).T
        d = image[v, u] / 5000.
        present = (d >= .5) & (d <= 6.)
        error = d - z[ids]
        supported = present & (np.abs(error) <= TOLERANCE)
        near = inside & (z < .5)
        far = inside & (z > 6.)
        supports = ids[supported]
        # Incoming direction is the azimuth from each surface point to the measuring optical center.
        angle = np.arctan2(-offsets[supports, 1], -offsets[supports, 0])
        sector = np.floor((angle % (2 * np.pi)) / (np.pi / 4)).astype("uint8") % 8
        direction = np.left_shift(np.uint8(1), sector)
        updates = np.column_stack(
            (~present, present & (error < -TOLERANCE), present & (error > TOLERANCE), supported,
             present & (np.abs(error) <= .025), present & (np.abs(error) <= .10),
             supported & (row["height_m"] == .18)),
        )
        for i, _ in consumers:
            dst = amounts[i]
            dst[:, 0] += ~inside
            dst[:, 1] += inside & ~within
            dst[ids, 2:9] += updates
            dst[:, 9] += near
            dst[:, 10] += far
            same_cell[i, supports] = True
            dir_mask[i, supports] |= direction
    amounts[:, :, 11] += same_cell
    amounts[:, :, 12] = np.array([int(x).bit_count() for x in range(256)])[dir_mask]
    if not np.all(amounts[:, :, :6].sum(axis=2) == 362):
        raise ValueError("Per-point Phase XIV support classes do not conserve 362 frames")
    if not np.array_equal(amounts[:, :, 1], amounts[:, :, 9] + amounts[:, :, 10]):
        raise ValueError("Range categories do not conserve out-of-range frames")
    return {arm: amounts[i] for i, arm in enumerate(ARMS)}


def legacy_check(build, points, counts, checked):
    from scripts.phase14.support import trace

    ids = np.linspace(0, len(points) - 1, 512, dtype=int)
    for arm in ARMS:
        raw = build / "inputs" / arm
        rows = checked.json(raw / "manifest.json")["frames"]
        np.testing.assert_array_equal(counts[arm][ids, :9], trace(raw, rows, points[ids]))
    return len(ids)


def distances(build, points, trace, checked):
    measured = {}
    for arm in ARMS:
        path = build / "build" / arm / "survey/registered_rgbd_tsdf.ply"
        summary = checked.json(trace / arm / "summary.json")
        checked.digest(path, summary["mesh_sha256"])
        mesh = o3d.io.read_triangle_mesh(str(path))
        scene = o3d.t.geometry.RaycastingScene(nthreads=4)
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        measured[arm] = scene.compute_distance(o3d.core.Tensor(points.astype("float32")), nthreads=4).numpy()
    return measured


def point_masks(fields, counts, distance):
    z = fields["z_reference"]
    masks, summaries = {}, {}
    for arm in ARMS:
        estimate = fields[arm + "_z"]
        valid = (estimate > 0) & np.isfinite(estimate)
        good = valid & (abs(estimate - z) <= Q20)
        n = counts[arm]
        summaries[arm] = dict(valid=valid, good=good, mesh_near=distance[arm] <= TOLERANCE, counts=n)
    for preferred, other in (("G36", "T36"), ("T36", "G36"), ("M36", "T36"), ("T36", "M36")):
        winner, loser = summaries[preferred], summaries[other]
        lost = winner["good"] & ~loser["good"]
        support = loser["counts"][:, 5]
        masks[(preferred, other)] = {
            "preferred_good_other_fail": lost, "other_missing": lost & ~loser["valid"],
            "other_wrong": lost & loser["valid"],
            "other_wrong_foreground": lost & loser["valid"] & (fields[other + "_z"] < z),
            "other_wrong_background": lost & loser["valid"] & (fields[other + "_z"] > z),
            "other_zero_support": lost & (support == 0),
            "other_weak_support": lost & (support > 0) & (support < 3),
            "other_multi_surface_distant": lost & (support >= 3) & ~loser["mesh_near"],
            "other_multi_surface_near": lost & (support >= 3) & loser["mesh_near"],
            "other_multi_surface_distant_missing": lost & (support >= 3) & ~loser["mesh_near"] & ~loser["valid"],
            "other_multi_surface_near_missing": lost & (support >= 3) & loser["mesh_near"] & ~loser["valid"],
            "other_no_low_support": lost & (loser["counts"][:, 8] == 0),
            "preferred_low_multisupport": lost & (winner["counts"][:, 8] >= 3),
            "shared_multi": lost & (winner["counts"][:, 5] >= 3) & (support >= 3),
            "other_depth_missing_vote": lost & (loser["counts"][:, 2] > 0),
            "other_below_range_vote": lost & (loser["counts"][:, 9] > 0),
            "other_multi_distinct_cells": lost & (loser["counts"][:, 11] >= 3),
            "other_multi_incoming_bins": lost & (loser["counts"][:, 12] >= 3),
        }
    return masks, summaries


def strata(groups, fields):
    n = len(fields["z_reference"])
    low_texture = fields["gray_std"] <= 5.
    strata_ids = defaultdict(list)
    for name, segment, height, span in groups:
        indices = np.arange(span.start, span.stop)
        for key in ((height, segment), (height, "all")):
            strata_ids[key].append(indices)
        for texture, flags in (("flat", low_texture), ("textured", ~low_texture)):
            for key in ((height, segment, texture), (height, "all", texture)):
                strata_ids[key].append(indices[flags[span]])
    for key, values in sorted(strata_ids.items()):
        height, segment, *texture = key
        ids = np.concatenate(values)
        if np.any(ids >= n):
            raise RuntimeError("Bad strata")
        yield height, segment, texture[0] if texture else "all", ids


def reports(groups, fields, masks, summaries):
    losses, supports, per_query = [], [], []
    for height, segment, texture, ids in strata(groups, fields):
        for (preferred, other), indicators in masks.items():
            detail = {key: int(mask[ids].sum()) for key, mask in indicators.items()}
            if detail["preferred_good_other_fail"] != sum(
                detail[key] for key in ("other_zero_support", "other_weak_support",
                                       "other_multi_surface_distant", "other_multi_surface_near")
            ):
                raise ValueError("Non-conserving loss attribution")
            loser = summaries[other]["counts"]
            winner = summaries[preferred]["counts"]
            subset = ids[indicators["preferred_good_other_fail"][ids]]
            avg = {}
            for label, votes in (("preferred", winner), ("other", loser)):
                for j, name in enumerate(AGE):
                    avg[label + "_mean_" + name] = float(votes[subset, j].mean()) if len(subset) else None
            losses.append(dict(height_cm=height, segment=segment, texture=texture, preferred=preferred,
                               other=other, n_grid=len(ids), **detail, **avg))
        for arm, group in summaries.items():
            n = group["counts"][ids]
            supports.append(dict(height_cm=height, segment=segment, texture=texture, group=arm, n_grid=len(ids),
                                 good=int(group["good"][ids].sum()), missing=int((~group["valid"][ids]).sum()),
                                 near_surface=int(group["mesh_near"][ids].sum()), zero_support=int((n[:, 5] == 0).sum()),
                                 weak_support=int(((n[:, 5] > 0) & (n[:, 5] < 3)).sum()),
                                 multi=int((n[:, 5] >= 3).sum()), multi_low=int((n[:, 8] >= 3).sum()),
                                 mean_cells=float(n[:, 11].mean()) if len(ids) else None,
                                 mean_incoming_bins=float(n[:, 12].mean()) if len(ids) else None))
    for name, segment, height, sl in groups:
        for arm, group in summaries.items():
            per_query.append(dict(id=name, segment=segment, height_cm=height, group=arm, n_grid=sl.stop - sl.start,
                                  good=int(group["good"][sl].sum()), missing=int((~group["valid"][sl]).sum()),
                                  near_surface=int(group["mesh_near"][sl].sum()),
                                  multi=int((group["counts"][sl, 5] >= 3).sum()),
                                  multi_low=int((group["counts"][sl, 8] >= 3).sum())))
    return losses, supports, per_query


def witnesses(groups, fields, points, masks, summaries, closest):
    cases = {}
    for (a, b) in (("G36", "T36"), ("T36", "G36")):
        cases[a + "_good_" + b + "_fail"] = {}
        for kind in ("other_zero_support", "other_weak_support", "other_multi_surface_distant",
                     "other_multi_surface_near", "other_missing", "other_wrong"):
            found = np.flatnonzero(masks[(a, b)][kind] & np.concatenate([
                np.full(sl.stop - sl.start, height == 18, dtype=bool) for _, _, height, sl in groups
            ]))
            if not len(found):
                cases[a + "_good_" + b + "_fail"][kind] = None
                continue
            center_distance = (fields["x"][found] - 319.5) ** 2 + (fields["y"][found] - 239.5) ** 2
            i = int(found[np.argmin(center_distance)])
            name, segment, height, _ = next(row for row in groups if row[3].start <= i < row[3].stop)
            detail = {"query": name, "segment": segment, "height_cm": height, "world_xyz_m": points[i].tolist(),
                      "pixel": [int(fields["x"][i]), int(fields["y"][i])], "reference_z_m": float(fields["z_reference"][i]),
                      "gray_local_std": float(fields["gray_std"][i]), "arms": {}}
            for arm, row in summaries.items():
                detail["arms"][arm] = dict(query_rendered_z_m=float(fields[arm + "_z"][i]),
                                          q20_good=bool(row["good"][i]), nearest_tsdf_m=float(closest[arm][i]),
                                          votes=dict(zip(AGE, map(int, row["counts"][i]), strict=True)))
            cases[a + "_good_" + b + "_fail"][kind] = detail
    return cases


def quality_summary(build, checked):
    table, index = [], {}
    for arm in ALL_ARMS:
        rows = checked.rows(build / "quality" / arm / "frames.csv")
        index[arm] = by_id(rows)
        if len(rows) != 160 or any(r["split"] != "dev" or r["asset"] != "A_" + arm for r in rows):
            raise ValueError(f"Unexpected score roster: {arm}")
        for height in (18, 40, 80, 140):
            for segment in ("all", "dev0", "dev1", "dev2", "dev3"):
                subset = [r for r in rows if int(r["height_cm"]) == height
                          and (r["segment"] == segment or segment == "all")]
                if len(subset) != (40 if segment == "all" else 10):
                    raise ValueError("Wrong quality frame denominator")
                totals = {key: sum(int(r[key]) for r in subset) for key in ("reference", "good", "good05", "missing")}
                n = totals["reference"]
                table.append(dict(group=arm, height_cm=height, segment=segment, frames=len(subset), **totals,
                                  q20=totals["good"] / n, q5=totals["good05"] / n, missing_rate=totals["missing"] / n,
                                  q20_frame_mean=float(np.mean([int(r["good"]) / int(r["reference"]) for r in subset])),
                                  q5_frame_mean=float(np.mean([int(r["good05"]) / int(r["reference"]) for r in subset])),
                                  mean_psnr_db=float(np.mean([float(r["psnr_db"]) for r in subset])),
                                  mean_lpips=float(np.mean([float(r["lpips"]) for r in subset]))))
    return table, index


def trace_summary(build, selection, trace, checked, seal):
    budgets = checked.json(selection / "budgets.json", seal["products_sha256"]["budgets.json"])
    selected = checked.json(selection / "selected_sites.json", seal["products_sha256"]["selected_sites.json"])
    metadata = checked.json(selection / "primary/input.json")
    sites = {r["site"]: r["low"] for r in metadata["sites"]}
    records = []
    seal_id = checked.digest(selection / "seal.json")
    for arm in ALL_ARMS:
        root = trace / arm
        blob = checked.json(root / "summary.json")
        model = build / "build" / arm
        if (not blob["first_hit_supplied"] or len(blob["depth_files_opened"]) != 72
                or blob["predictor_seal_sha256"] != seal_id
                or blob["raw_manifest_sha256"] != checked.digest(build / "inputs" / arm / "manifest.json")
                or blob["layout_sha256"] != checked.json(model / "layout/layout.json")["layout_sha256"]):
            raise ValueError(f"Select verification is not linked to the expected arm: {arm}")
        point_rows = checked.rows(root / "point_observations.csv")
        low_rows = checked.rows(root / "low_frames.csv")
        audit = checked.json(model / "audit.json")
        loc = np.array([sites[x]["base_xy_m"] for x in selected[arm]])
        yaw_axis = np.array([sites[x]["c2w"] for x in selected[arm]])[:, :2, 2]
        ij = np.triu_indices(len(loc), 1)
        close = np.linalg.norm(loc[ij[0]] - loc[ij[1]], axis=1) <= .35
        alike = (yaw_axis[ij[0]] * yaw_axis[ij[1]]).sum(axis=1) >= np.cos(np.pi / 4) - 1e-12
        for prediction, counts in blob["by_prediction"].items():
            subset = [r for r in point_rows if r["predicted"] == prediction]
            known = [r for r in subset if r["truth_depth_class"] == "supported"]
            own = sum(r["face_use_this_image"] == "True" for r in known)
            other = sum(bool(r["face_atlas_slot"]) and r["face_use_this_image"] == "False" for r in known)
            if len(subset) != counts["projections"] or len(known) != counts["truth_depth"].get("supported", 0):
                raise ValueError(f"Trace projections disagree: {arm}")
            record = dict(group=arm, prediction=prediction, projections=len(subset), actual_supported=len(known),
                          actual_in_range_occluded=counts["truth_depth"].get("occluded_in_range", 0),
                          actual_near_blind_occluded=counts["truth_depth"].get("occluded_below_range", 0),
                          actual_surface_behind=counts["truth_depth"].get("surface_behind_prediction", 0),
                          actual_unobserved=counts["truth_depth"].get("unobserved", 0),
                          actual_beyond_range=counts["truth_depth"].get("hit_beyond_range", 0),
                          supported_source_rostered=sum(r["image_in_atlas_roster"] == "True" for r in known),
                          supported_same_image_face=own, supported_other_image_face=other,
                          supported_mesh_without_atlas=sum(not r["face_atlas_slot"] and
                                                          r["landmark_mesh_supported"] == "True" for r in known),
                          supported_without_surface=sum(r["landmark_mesh_supported"] == "False" for r in known),
                          unique_actually_supported_points=len({r["point"] for r in known}),
                          low_slots=audit["low_slots"], low_area_m2=audit["low_area_m2"],
                          zero_contributor_frames=audit["input_frames"] - audit["effective_frames"],
                          low_frames_no_assigned_face=sum(int(r["atlas_faces"]) == 0 for r in low_rows),
                          low_frames_rostered_zero_face=sum(r["in_atlas_roster"] == "True" and int(r["atlas_faces"]) == 0
                                                            for r in low_rows),
                          pairs_within_035m=int(close.sum()), pairs_within_035m_and_45deg=int((close & alike).sum()),
                          shared_sites_with_g=len(set(selected[arm]) & set(selected["G36"])),
                          mean_measured_range_depth_pixels=float(np.mean([int(r["range_depth_pixels"]) for r in low_rows])),
                          mean_true_near_blind_pixels=float(np.mean([int(r["near_blind_pixels"]) for r in low_rows])),
                          **budgets[arm])
            if len(known) != own + other + record["supported_mesh_without_atlas"] + record["supported_without_surface"]:
                raise ValueError("Atlas outcome classes do not conserve supported projections")
            records.append(record)
    steps = []
    for arm in ("G36", "T36"):
        name = f"steps_{arm}.csv"
        values = checked.rows(selection / name, seal["products_sha256"][name])
        if [r["site"] for r in values] != selected[arm] or len(values) != 36:
            raise ValueError("Selection step trace is incomplete")
        steps.extend(dict(group=arm, **r) for r in values)
    return records, steps


def execute(build, query, reference, selection, trace, out):
    cv2.setNumThreads(1)
    start = perf_counter()
    checked = Inputs()
    quality, quality_index = quality_summary(build, checked)
    union, seal = arm_inputs(build, selection, checked)
    selection_trace, steps = trace_summary(build, selection, trace, checked, seal)
    points, groups, fields = sample(build, query, reference, checked, quality_index)
    loaded = perf_counter()
    counts = input_support(points, union, checked)
    voted = perf_counter()
    legacy_points = legacy_check(build, points, counts, checked)
    legacy = perf_counter()
    closest = distances(build, points, trace, checked)
    meshed = perf_counter()
    masks, summaries = point_masks(fields, counts, closest)
    losses, supports, per_query = reports(groups, fields, masks, summaries)
    examples = witnesses(groups, fields, points, masks, summaries, closest)
    out.mkdir()
    for name, rows in (("losses", losses), ("support", supports), ("queries", per_query), ("quality", quality),
                       ("selection_verified", selection_trace), ("selection_steps", steps)):
        save_table(out / (name + ".csv"), rows)
    write(out / "examples.json", examples)
    np.savez_compressed(out / "sample_detail.npz", xyz=points, **fields,
                        **{arm + "_support": counts[arm] for arm in ARMS},
                        **{arm + "_surface_distance_m": closest[arm] for arm in ARMS})
    phases = {"read_query_and_receipts": loaded - start, "input_support": voted - loaded,
              "legacy_exact_check": legacy - voted, "mesh_distance": meshed - legacy}
    reads = checked.opened
    expected_depth = {str(path.resolve()) for _, consumers in union for _, path in consumers}
    actual_depth = {k for k in reads if str(build.resolve() / "inputs") in k and k.endswith(".png")}
    if actual_depth != expected_depth or len(actual_depth) != 362 * len(ARMS):
        raise ValueError("Read set differs from assigned construction frames")
    write(out / "reads.json", reads)
    write(out / "audit.json", {
        "scene": "icl", "split": "dev", "post_hoc": True, "runs": [build.name, selection.name, trace.name],
        "time_utc": now(), "point_count": len(points), "query_frames": len(groups), "step_px": STEP, "phase_px": STEP // 2,
        "local_texture_std_max_gray": 5., "gray_window_px": 9, "support_tolerance_m": TOLERANCE, "q20_m": Q20,
        "unique_construction_observations": len(union), "construction_files_opened": len(actual_depth),
        "legacy_same_points_per_arm": legacy_points, "legacy_exact_columns": 9,
        "read_files": len(reads), "read_bytes_unique": sum(v["bytes"] for v in reads.values()),
        "sample_sha256": sha(out / "sample_detail.npz"), "reads_sha256": sha(out / "reads.json"),
        "seconds": dict(phases, elapsed=perf_counter() - start), "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    })
    for row in losses:
        if row["height_cm"] == 18 and row["segment"] == "all" and row["texture"] == "all":
            print({k: v for k, v in row.items() if "_mean_" not in k}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("build", "query", "reference", "selection", "trace", "out"):
        parser.add_argument(arg, type=Path)
    execute(**vars(parser.parse_args()))
