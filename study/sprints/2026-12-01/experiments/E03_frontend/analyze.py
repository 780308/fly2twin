#!/usr/bin/env python3
"""Evaluate native Truck reconstructions on all frozen frames and raw adjacent edges."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pycolmap as pc

from run import ROUTES, db_connect, write


ORIGINAL = {(69, 70), (109, 110), (226, 227)}
AXIS_THRESHOLD = 60.0
ROTATION_THRESHOLD = 60.0
STEP_THRESHOLD = 5.0


def percentiles(x):
    values = np.asarray(x)
    return (dict(zip(("min", "p50", "p90", "max"), np.percentile(values, [0, 50, 90, 100]).tolist()))
            if len(values) else dict.fromkeys(("min", "p50", "p90", "max")))


def csv_file(path, rows, fields=None):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rotation_angle(rotation):
    cos = (np.trace(rotation, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def axis_angle(a, b):
    return np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1)))


def fit_sim3(source, target):
    # Proper Umeyama fit, with the same centering/reflection rule as scripts/truck/frontend.py.
    x, y = source.mean(axis=0), target.mean(axis=0)
    xc, yc = source - x, target - y
    if np.linalg.matrix_rank(xc) < 2:
        raise ValueError("not enough noncollinear training centers for Sim(3)")
    u, sigma, vt = np.linalg.svd(yc.T @ xc)
    sign = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rotation = (u * sign) @ vt
    scale = float((sigma @ sign) / np.square(xc).sum())
    if scale <= 0:
        raise ValueError("Sim(3) must have positive scale")
    return scale, rotation, y - scale * rotation @ x


def reference_poses(path, frames):
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["frame_ids"], [f["frame_id"] for f in frames]):
            raise ValueError(f"historical camera order differs from frozen order in {path}")
        poses = data["c2w"]
    if not np.allclose(np.linalg.det(poses[:, :3, :3]), 1, atol=1e-8):
        raise ValueError(f"nonproper camera rotations in {path}")
    return poses


def native_poses(model, frames):
    by_name = {model.image(i).name: model.image(i) for i in model.reg_image_ids()}
    if set(by_name) - {f["name"] for f in frames}:
        raise ValueError("mapper registered an image outside the frozen input")
    poses = np.full((len(frames), 4, 4), np.nan)
    for i, frame in enumerate(frames):
        image = by_name.get(frame["name"])
        if image is not None:
            pose = image.cam_from_world().inverse().matrix()
            if not np.isfinite(pose).all() or not np.isclose(np.linalg.det(pose[:, :3]), 1, atol=1e-8):
                raise ValueError(f"invalid c2w for {image.name}")
            if not np.allclose(pose[:, 3], image.projection_center(), atol=1e-10):
                raise ValueError(f"pose/center mismatch for {image.name}")
            poses[i] = np.vstack([pose, [0, 0, 0, 1]])
    return poses, by_name


def metric_pair_rows(path):
    with db_connect(path) as connection:
        raw = dict(connection.execute("SELECT pair_id, rows FROM matches"))
        verified = dict(connection.execute("SELECT pair_id, rows FROM two_view_geometries"))
        by_name = dict(connection.execute("SELECT name, image_id FROM images"))
    return raw, verified, by_name


def edges(route, origin, frames, poses, pairs):
    raw_matches, verified, by_name = pairs
    chosen = np.isfinite(poses).all((1, 2))
    separate = chosen[:-1] & chosen[1:]
    steps = np.linalg.norm(poses[1:, :3, 3] - poses[:-1, :3, 3], axis=1)
    scale = float(np.median(steps[separate])) if np.any(separate) else None
    rows = []
    for i, (frm, to) in enumerate(zip(frames[:-1], frames[1:])):
        a, b = sorted((by_name[frm["name"]], by_name[to["name"]]))
        pair_index = a * 2147483647 + b
        axis = so3 = step = ratio = None
        flags = []
        if separate[i]:
            axis = float(axis_angle(poses[i, :3, 2], poses[i + 1, :3, 2]))
            so3 = float(rotation_angle(poses[i, :3, :3].T @ poses[i + 1, :3, :3]))
            step = float(steps[i])
            ratio = step / scale if scale else None
            if axis > AXIS_THRESHOLD:
                flags.append("axis_gt60")
            if so3 > ROTATION_THRESHOLD:
                flags.append("so3_gt60")
            if ratio is not None and ratio > STEP_THRESHOLD:
                flags.append("step_gt5x_median")
        rows.append(dict(origin=origin, route=route, edge_index=i + 1, from_id=frm["frame_id"], to_id=to["frame_id"],
                         from_name=frm["name"], to_name=to["name"], from_split=frm["split"], to_split=to["split"],
                         from_registered=bool(chosen[i]), to_registered=bool(chosen[i + 1]), valid=bool(separate[i]),
                         original_edge=(frm["frame_id"], to["frame_id"]) in ORIGINAL,
                         raw_matches=raw_matches.get(pair_index), verified_inliers=verified.get(pair_index),
                         optical_axis_turn_deg=axis, relative_so3_deg=so3, step_native_units=step,
                         step_over_median=ratio, flagged=bool(flags), flags="|".join(flags)))
    if len(rows) != 250:
        raise ValueError("edge denominator must be all 250 adjacent frozen frames")
    summary = {"original_edges_total": len(rows), "valid_edges": int(separate.sum()),
               "missing_edges": int(np.logical_not(separate).sum()), "flagged_edges": sum(row["flagged"] for row in rows),
               "step_median_native_units": scale}
    for name in ("optical_axis_turn_deg", "relative_so3_deg", "step_over_median"):
        summary[name] = percentiles([r[name] for r in rows if r[name] is not None])
    return rows, summary


def reprojection(image, points):
    observations = image.get_observation_points2D()
    count = len(observations)
    if not count:
        return np.empty(0), 0, 0.0
    point_ids = np.array([p.point3D_id for p in observations], dtype=np.uint64)
    observed = np.array([p.xy for p in observations], dtype=np.float64)
    xyz = np.array([points[pid] for pid in point_ids])
    w2c = image.cam_from_world().matrix()
    xyz = xyz @ w2c[:, :3].T + w2c[:, 3]
    usable = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0) & np.isfinite(observed).all(axis=1)
    if not usable.any():
        return np.empty(0), count, 0.0
    xyz = xyz[usable]
    observed = observed[usable]
    k = image.camera.calibration_matrix()
    hom = xyz @ k.T
    projected = hom[:, :2] / hom[:, 2:3]
    native = image.camera.img_from_cam(xyz)
    error = np.linalg.norm(projected - observed, axis=1)
    max_delta = float(np.max(np.abs(projected - native)))
    if not np.isfinite(error).all() or not np.isfinite(max_delta) or max_delta > 1e-8:
        raise ValueError(f"PINHOLE and PyCOLMAP projection disagree for {image.name}")
    return error, count, max_delta


def model_inventory(route, output, frames):
    collected = {}
    for folder in sorted((output / route / "models").iterdir()):
        if (folder / "images.bin").is_file():
            collected[int(folder.name)] = pc.Reconstruction(folder)
    if not collected:
        raise ValueError(f"no re-readable native models from {route}")
    names = {f["name"] for f in frames}
    inventory = {}
    for index, model in collected.items():
        registered = {model.image(i).name for i in model.reg_image_ids()}
        if registered - names:
            raise ValueError(f"unexpected registered names in {route}/{index}")
        inventory[str(index)] = {"registered": len(registered), "images": sorted(registered),
                                 "points": model.num_points3D(), "observations": model.compute_num_observations(),
                                 "files": {p.name: sha(p) for p in (output / route / "models" / str(index)).iterdir()
                                           if p.is_file()}}
    best = max(collected, key=lambda index: (inventory[str(index)]["registered"], -index))
    return collected[best], best, inventory


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def evaluate(route, model, frames, pose_a, selected, submodels):
    native, by_name = native_poses(model, frames)
    present = np.isfinite(native).all((1, 2))
    train = np.array([f["split"] == "train" for f in frames])
    fit = train & present
    sim_scale, sim_rotation, sim_translation = fit_sim3(native[fit, :3, 3], pose_a[fit, :3, 3])
    centers = native[:, :3, 3] @ sim_rotation.T * sim_scale + sim_translation
    orientation = rotation_angle(np.transpose(pose_a[:, :3, :3], (0, 2, 1)) @ sim_rotation @ native[:, :3, :3])
    center_error = np.linalg.norm(centers - pose_a[:, :3, 3], axis=1)
    historical_centers = pose_a[:, :3, 3]
    points = {pid: p.xyz for pid, p in model.points3D.items()}
    split_values = {"train": [], "development": []}
    rows, numerical = [], 0.0
    for i, frame in enumerate(frames):
        image = by_name.get(frame["name"])
        errors, count, delta = reprojection(image, points) if image is not None else (np.empty(0), 0, 0.0)
        numerical = max(numerical, delta)
        split_values[frame["split"]].append(errors)
        spread = percentiles(errors)
        row = dict(route=route, frame_id=frame["frame_id"], name=frame["name"], split=frame["split"],
                   registered=bool(present[i]), tracked_observations=count, usable_observations=len(errors),
                   excluded_observations=count - len(errors), reprojection_p50_px=spread["p50"],
                   reprojection_p90_px=spread["p90"], reference_center_error_a_units=float(center_error[i]) if present[i] else None,
                   reference_so3_error_deg=float(orientation[i]) if present[i] else None)
        for j, label in enumerate(("x", "y", "z")):
            row["native_" + label] = float(native[i, j, 3]) if present[i] else None
            row["aligned_" + label] = float(centers[i, j]) if present[i] else None
            row["reference_" + label] = float(historical_centers[i, j])
        rows.append(row)
    if sum(row["tracked_observations"] for row in rows) != model.compute_num_observations():
        raise ValueError("track/reference observation count mismatch")
    split_values["all"] = split_values["train"] + split_values["development"]
    summary = {}
    for split, arrays in split_values.items():
        mask = present if split == "all" else (train if split == "train" else ~train) & present
        part = [row for row in rows if split == "all" or row["split"] == split]
        summary[split] = dict(images=len(part), registered=int(mask.sum()),
                              tracked_observations=sum(row["tracked_observations"] for row in part),
                              usable_observations=sum(row["usable_observations"] for row in part),
                              excluded_observations=sum(row["excluded_observations"] for row in part),
                              reprojection_px=percentiles(np.concatenate(arrays)), center_error_a_units=percentiles(center_error[mask]),
                              orientation_error_deg=percentiles(orientation[mask]))
    calibration = [dict(id=c.camera_id, model=c.model_name, width=c.width, height=c.height, params=c.params.tolist())
                   for c in model.cameras.values()]
    if len(calibration) != 1 or calibration[0]["model"] != "PINHOLE" or calibration[0]["params"][2:] != [489.5, 273.0]:
        raise ValueError(f"optimized camera model or principal point differs: {calibration}")
    return native, rows, {"largest_model": selected, "submodels": submodels, "camera": calibration,
                          "points": len(points), "max_native_projection_agreement_px": numerical,
                          "track_observations_per_point": percentiles([p.track.length() for p in model.points3D.values()]),
                          "sim3_to_A": {"fit_train_centers": int(fit.sum()), "scale": sim_scale,
                                        "rotation": sim_rotation.tolist(), "translation": sim_translation.tolist(),
                                        "rotation_determinant": float(np.linalg.det(sim_rotation))},
                          "splits": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    output = args.run.resolve()
    record = json.loads((output / "run.json").read_text())
    if set(r["route"] for r in record["runs"] if r.get("exit_code") == 0) != set(ROUTES):
        raise ValueError("both native routes must have completed successfully")
    frames = json.loads((output / "frames.json").read_text())
    ref = Path(record["reference"])
    for filename, expected in record["reference_sha256"].items():
        if sha(ref / filename) != expected:
            raise ValueError(f"reference fingerprint changed since freeze: {filename}")
    pose_a = reference_poses(ref / "cameras.npz", frames)
    matches = metric_pair_rows(output / "frozen.db")
    all_edges, all_poses, historical_original, result = [], [], [], {}
    for route in ROUTES:
        model, index, inventory = model_inventory(route, output, frames)
        native, per_frame, summary = evaluate(route, model, frames, pose_a, index, inventory)
        per_edge, edge_summary = edges(route, "new", frames, native, matches)
        summary["edges"] = edge_summary
        all_edges.extend(per_edge)
        all_poses.extend(per_frame)
        result[route] = summary
    for route in ("A", "B", "D"):
        pose = reference_poses(ref.parent / route / "cameras.npz", frames)
        rows, _ = edges(route, "historical", frames, pose, matches)
        historical_original.extend(row for row in rows if row["original_edge"])
    csv_file(output / "adjacent_edges.csv", all_edges)
    csv_file(output / "per_frame.csv", all_poses)
    csv_file(output / "anomalies.csv", [r for r in all_edges if r["flagged"]], fields=list(all_edges[0]))
    csv_file(output / "three_original_edges.csv",
             sorted([*historical_original, *(r for r in all_edges if r["original_edge"])],
                    key=lambda r: (r["edge_index"], r["origin"], r["route"])))
    write(output / "summary.json", {"run": str(output), "analysis_sha256": sha(Path(__file__)),
                                   "units": {"reprojection": "original 979 x 546 COLMAP pixel grid",
                                             "centers_after_Sim3": "reference A work units, arbitrary",
                                             "edge_steps": "native units or normalized by each model median"},
                                   "positive_depth": "finite observed and projected 3D with z_cam > 0",
                                   "thresholds": {"optical_axis_deg": AXIS_THRESHOLD, "full_so3_deg": ROTATION_THRESHOLD,
                                                  "step_over_native_median": STEP_THRESHOLD},
                                   "routes": result})


if __name__ == "__main__":
    main()
