"""Frozen Phase II held-out PnP depth gate, with independent raw Livox projections."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
import pycolmap as pc
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial.transform import Rotation

from audit_clock import WINDOWS, checksum, json_save, paths, read_csv
from pose_interpolation import METHODS, Trajectories
from score_visual_alignment import locate_heldout


def p50_p90(values):
    return np.percentile(values, (50, 90)).tolist() if len(values) else None


def transform_returns(raw, trajectory, method, T):
    t = raw["lidar_ns"]
    points = raw["lidar_xyz"]
    supported = trajectory.supported(method, t)
    count = len(t)
    xyz = np.empty((count, 3), dtype="f4")
    # Identical first returns, decimation and pose brackets in every arm.
    for start in range(0, count, 75_000):
        stop = min(start + 75_000, count)
        query = trajectory.seconds(t[start:stop])
        rotation, translation = trajectory.eval(method, query)
        body = points[start:stop] @ T[:3, :3].T + T[:3, 3]
        xyz[start:stop] = (rotation @ body[..., None])[..., 0] + translation
    return xyz, supported


def separate_depth_reasons(xy, xyz, points, attitude, center, matrix, size, control):
    width, height = size
    cam = (points - center) @ attitude
    positive = np.isfinite(cam).all(axis=1) & (cam[:, 2] > .5)
    xyz_local = cam[positive]
    target = np.rint((xyz_local @ matrix.T)[:, :2] / xyz_local[:, 2, None]).astype("i4")
    hit = (target[:, 0] >= 0) & (target[:, 0] < width) & (target[:, 1] >= 0) & (target[:, 1] < height)
    depth = np.full((height, width), np.inf)
    np.minimum.at(depth, tuple(target[hit, ::-1].T), xyz_local[hit, 2])
    low = minimum_filter(depth, size=7)
    high = maximum_filter(np.where(np.isfinite(depth), depth, -np.inf), size=7)
    uv = np.rint(xy).astype("i4")
    in_frame = ((uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    correct_uv = uv.copy()
    correct_uv[:, 0] = np.clip(correct_uv[:, 0], 0, width - 1)
    correct_uv[:, 1] = np.clip(correct_uv[:, 1], 0, height - 1)
    u, v = correct_uv.T
    laser = low[v, u]
    visual = (xyz - center) @ attitude[:, 2]
    valid_visual = in_frame & np.isfinite(visual) & (visual > 0)
    support = valid_visual & np.isfinite(laser)
    # A >25 cm spread may indicate occlusion or a depth edge. No ground-truth
    # occlusion label exists for the unsupported pixels.
    accepted = support & ((high[v, u] - laser) < .25)
    error = abs(visual[accepted] - laser[accepted])
    negative = np.empty(0)
    if control:
        moved = (points + np.array([.30, -.25, .15]) - center) @ attitude
        moved = moved[moved[:, 2] > .5]
        coord = np.rint((moved @ matrix.T)[:, :2] / moved[:, 2, None]).astype("i4")
        inside = (coord[:, 0] >= 0) & (coord[:, 0] < width) & (coord[:, 1] >= 0) & (coord[:, 1] < height)
        shifted = np.full((height, width), np.inf)
        np.minimum.at(shifted, tuple(coord[inside, ::-1].T), moved[inside, 2])
        bad_depth = minimum_filter(shifted, size=7)[v, u][accepted]
        valid_bad = np.isfinite(bad_depth)
        negative = abs(visual[accepted][valid_bad] - bad_depth[valid_bad])
    assert (np.sum(~in_frame) + np.sum(in_frame & ~valid_visual) + np.sum(valid_visual & ~support) +
            np.sum(support & ~accepted) + len(error) == len(xy))
    return {
        "local_returns": len(points),
        "returns_behind_or_near_or_nonfinite": int(len(points) - positive.sum()),
        "returns_projected_outside_image": int(positive.sum() - hit.sum()),
        "returns_projected_inside_image": int(hit.sum()),
        "matched_rgb_pixels": len(xy),
        "rgb_pixel_outside_image": int((~in_frame).sum()),
        "invalid_rgb_landmark_camera_depth": int((in_frame & ~valid_visual).sum()),
        "no_finite_local_sample_7px": int((valid_visual & ~support).sum()),
        "depth_discontinuity_or_possible_occlusion": int((support & ~accepted).sum()),
        "depth_pairs": len(error),
        "depth_error_p50_m": float(np.median(error)) if len(error) else None,
        "depth_error_p90_m": float(np.percentile(error, 90)) if len(error) else None,
        "shifted_pairs": len(negative),
        "shifted_error_p50_m": float(np.median(negative)) if len(negative) else None,
    }


def pnp_reference(p2, out, holdout):
    source_db = p2 / "visual_sfm/features.db"
    copy_path = out / "readback_features.db"
    if not copy_path.exists():
        shutil.copy2(source_db, copy_path)
    assert checksum(source_db) == checksum(copy_path)
    pc.set_random_seed(42)
    db = pc.Database.open(copy_path)
    model = pc.Reconstruction(p2 / "visual_ba/model_prior")
    camera = next(iter(model.cameras.values()))
    registered = [model.images[i] for i in model.reg_image_ids()]
    by_index = {int(im.name[:6]): im for im in registered}
    held_indices = {int(row["image"][:6]) for row in holdout}
    assert not held_indices & set(by_index)
    first, last = min(by_index), max(by_index)
    pnp = {}
    for row in holdout:
        image = row["image"]
        index = int(image[:6])
        if not first <= index <= last:
            pnp[index] = ("outside_registered_training_span", None)
            continue
        refs = [im for im in registered if abs(int(im.name[:6]) - index) <= 18]
        view = db.read_image_with_name(image)
        if view is None or not len(refs):
            pnp[index] = ("no_reference_or_image", None)
            continue
        result = locate_heldout(model, db, image, db.read_keypoints(view.image_id), camera, refs)
        pnp[index] = ("ok" if result is not None else "pnp_failed", result)
    db.close()
    return pnp


def run(window, root):
    out = root / window
    _, _, p2 = paths(window)
    metadata = json.loads((p2 / "visual/camera.json").read_text())
    audit = json.loads((out / "transforms.json").read_text())
    B = json.loads((root / "interpolation_train.json").read_text())
    method_C = B["selected_for_C_without_heldout"]
    fit_B = B[window]
    B_offset = fit_B["fixed_offset_s"]
    B_pose = np.array(fit_B["fixed_T_imu_from_camera"])
    C = {name: json.loads((root / name / "fit.json").read_text())["selected_train_only_candidate"] for name in WINDOWS}
    arms = [(method, method, B_offset, B_pose) for method in METHODS]
    mcu_policy = json.loads((root / "capture_metadata.json").read_text())
    arms.append(("mcu_event_fixed", method_C, mcu_policy["mcu_event_control_offset_s"], B_pose))
    arms += [(f"C_fit_{source}", method_C, parts["rgb_header_plus_offset_s"],
              np.array(parts["T_imu_from_camera"])) for source, parts in C.items()]

    raw = np.load(out / "measurements.npz")
    tr = Trajectories(raw)
    array = raw["lidar_packet"]
    def boundaries(packet):
        return np.searchsorted(array, packet)
    clouds = {method: transform_returns(raw, tr, method, np.array(audit["T_imu_from_lidar"])) for method in METHODS}
    packet_rows = read_csv(out / "packets.csv")
    packet_samples = np.array([int(row["sampled"]) for row in packet_rows])
    packet_interpolable = np.array([int(row["interpolable_sampled"]) for row in packet_rows])
    rows = read_csv(p2 / "visual/frames.csv")
    evals = [row for row in rows if row["spatial_fit"] == "False"]
    pnp = pnp_reference(p2, out, evals)
    assert len(evals) == 120 and len(pnp) == 120
    matrix, size = np.array(metadata["K_pinhole"]), metadata["dimensions"]
    summaries, receipt = {}, []
    reference_cache = {}
    for arm, method, offset, T in arms:
        positions, attitudes = [], []
        result_counts = {}
        measurements = []
        for row in evals:
            index = int(row["image"][:6])
            ns = int(row["header_ns"]) + round(offset * 1e9)
            pose_ok = bool(tr.supported(method, np.array([ns]))[0])
            why_pnp, model_point = pnp[index]
            status = why_pnp if pose_ok else "no_pose_interpolation"
            result_counts[status] = result_counts.get(status, 0) + 1
            common = {"window": window, "arm": arm, "interpolation": method,
                      "image": row["image"], "raw_rgb_index": int(row["raw_rgb_index"]),
                      "rgb_header_ns": int(row["header_ns"]), "camera_query_ns": ns,
                      "clock_offset_seconds": offset, "pose_supported": pose_ok,
                      "pnp_status_independent_of_offset": why_pnp, "status": status}
            if status != "ok":
                receipt.append(common)
                continue

            pose, xy, xyz = model_point
            camera_c, camera_r = pose.translation, pose.rotation.matrix()
            r, p = tr.eval(method, tr.seconds(np.array([ns])))
            sensor_c = p[0] + r[0] @ T[:3, 3]
            sensor_r = r[0] @ T[:3, :3]
            positions.append(float(np.linalg.norm(camera_c - sensor_c)))
            attitudes.append(float(np.degrees(Rotation.from_matrix(camera_r.T @ sensor_r).magnitude())))
            i = int(round(index * 1.5))
            packet_min = max(i-89, 0)
            packet_max = min(i+90, len(packet_rows))
            lo, hi = boundaries(packet_min), boundaries(packet_max)
            full, valid = clouds[method]
            usable = full[lo:hi][valid[lo:hi]][::2]
            sampled = int(packet_samples[packet_min:packet_max].sum())
            interp_limit = sampled - int(packet_interpolable[packet_min:packet_max].sum())
            imu_limit = int((~valid[lo:hi]).sum())
            if (method, index) not in reference_cache:
                reference_cache[(method, index)] = separate_depth_reasons(
                    xy, xyz, usable, camera_r, camera_c, matrix, size, control=True)
            fixed_depth = reference_cache[(method, index)]
            moved_depth = separate_depth_reasons(xy, xyz, usable, sensor_r, sensor_c, matrix, size, control=False)
            measurement = {**common, "pnp_inliers": len(xy),
                           "camera_position_error_m": positions[-1], "camera_rotation_error_deg": attitudes[-1],
                           "local_lidar_before_pose_and_decimation": sampled,
                           "local_lidar_excluded_by_lio_time": interp_limit,
                           "local_lidar_excluded_by_interpolator": imu_limit,
                           **{f"pnp_{k}": v for k, v in fixed_depth.items()},
                           **{f"sensor_pose_{k}": v for k, v in moved_depth.items() if "shifted" not in k}}
            measurements.append(measurement)
            receipt.append(measurement)
        all_pnp = [row for row in measurements if row["pnp_depth_pairs"] >= 20]
        sensor_pnp = [row for row in measurements if row["sensor_pose_depth_pairs"] >= 20]
        negative = [row for row in measurements if row["pnp_shifted_pairs"] >= 20]
        position, angle = p50_p90(positions), p50_p90(attitudes)
        depth, sensor_depth = p50_p90([row["pnp_depth_error_p50_m"] for row in all_pnp]), p50_p90(
            [row["sensor_pose_depth_error_p50_m"] for row in sensor_pnp])
        coverage = {key: sum(row[f"pnp_{key}"] for row in measurements) for key in (
             "matched_rgb_pixels", "rgb_pixel_outside_image", "invalid_rgb_landmark_camera_depth",
             "no_finite_local_sample_7px", "depth_discontinuity_or_possible_occlusion", "depth_pairs",
             "local_returns", "returns_behind_or_near_or_nonfinite", "returns_projected_outside_image",
             "returns_projected_inside_image",
        )}
        totals = {k: sum(row[k] for row in measurements) for k in (
            "local_lidar_before_pose_and_decimation", "local_lidar_excluded_by_lio_time",
            "local_lidar_excluded_by_interpolator")}
        summaries[arm] = {
            "reused_heldout_poses_total": len(evals), "arm_status_counts": result_counts,
            "separate_PnP_attempt_counts_before_camera_time_gating": {
                label: sum(why == label for why, _ in pnp.values()) for label, _ in set((why, None) for why, _ in pnp.values())},
            "valid_heldout_views_ge_20_pairs": len(all_pnp), "views_below_20_of_located": len(measurements) - len(all_pnp),
            "heldout_view_medians_m_p50_p90": depth, "holdout_translation_m_p50_p90": position,
            "holdout_SO3_deg_p50_p90": angle, "rotation_p90_le_5deg_diagnostic": angle is not None and angle[1] <= 5,
            "shifted_point_cloud_ge_20_views": len(negative),
            "shifted_cloud_view_medians_m_p50_p90": p50_p90([row["pnp_shifted_error_p50_m"] for row in negative]),
            "measured_at_fixed_pnp_view_projection_totals": coverage,
            "local_lidar_before_decimation_totals_over_scored_views": totals,
            "sensor_pose_sensitivity_valid_views": len(sensor_pnp),
            "sensor_pose_sensitivity_view_medians_m_p50_p90": sensor_depth,
            "depth_gate_pass": depth is not None and len(all_pnp) >= 30 and depth[0] <= .10,
        }
    fields = list(dict.fromkeys(field for row in receipt for field in row))
    with (out / "heldout_binding.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(receipt)
    all_arms = {}
    for row in receipt:
        if row.get("pnp_depth_pairs", 0) >= 20:
            all_arms.setdefault(row["arm"], {})[row["image"]] = row["pnp_depth_error_p50_m"]
    common = sorted(set.intersection(*(set(view_map) for view_map in all_arms.values()))) if len(all_arms) == len(arms) else []
    common_summary = {arm: p50_p90([views[im] for im in common]) for arm, views in all_arms.items()}
    summary = {
        "window": window, "arms": summaries, "all_arms_shared_views_ge_20": len(common),
        "paired_view_medians_m_p50_p90": common_summary,
        "frozen_phaseII_source_ba_model": str(p2 / "visual_ba/model_prior"),
        "phaseII_legacy_spatial_holdout_used_in_old_clock": True,
        "note": "Frozen Phase II BA is trained from RGB and Phase II FAST-LIO location priors. Phase III calibration fits do not reuse holdout RGB. Reported depth gate uses held-out PnP pose and independent Livox returns, with all arms keeping the inherited model fixed. The alternative direct-sensor view projection is sensitivity only.",
    }
    json_save(out / "binding_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("window", choices=WINDOWS)
    p.add_argument("out", type=Path)
    opts = p.parse_args()
    run(opts.window, opts.out)
