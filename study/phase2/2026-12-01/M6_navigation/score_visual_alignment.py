"""Fit SfM-to-LiDAR Sim(3) on training poses, then check held-out camera/depth projection."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import pycolmap as pc
from scipy.ndimage import minimum_filter, maximum_filter
from scipy.spatial.transform import Rotation, Slerp


def sim3(src, dst):
    lo, hi = src.mean(axis=0), dst.mean(axis=0)
    x, y = src - lo, dst - hi
    u, s, vt = np.linalg.svd(y.T @ x / len(x))
    diag = np.diag([1., 1., np.linalg.det(u @ vt)])
    attitude = u @ diag @ vt
    scale = np.sum(s * np.diag(diag)) / ((x * x).sum() / len(x))
    return float(scale), attitude, hi - scale * (attitude @ lo)


def apply_similarity(points, scale, rotation, translation):
    return scale * (points @ rotation.T) + translation


def robust_similarity(source, target):
    rng = np.random.default_rng(20261201)
    threshold = .16
    best = None
    for _ in range(1800):
        ids = rng.choice(len(source), 3, replace=False)
        x = source[ids]
        if np.linalg.norm(np.cross(x[1] - x[0], x[2] - x[0])) < 1e-6:
            continue
        transform = sim3(x, target[ids])
        error = np.linalg.norm(apply_similarity(source, *transform) - target, axis=1)
        good = error < threshold
        score = int(good.sum()), -float(error[good].sum())
        if best is None or score > best[0]:
            best = score, good
    if best is None or best[1].sum() < 6:
        raise RuntimeError("Sim(3) training pose alignment found fewer than six inliers")
    good = best[1]
    for _ in range(3):
        transform = sim3(source[good], target[good])
        error = np.linalg.norm(apply_similarity(source, *transform) - target, axis=1)
        good = error < threshold
    return transform, error, good


def vendor_cameras(rows, raw_cam, lio, offset_s):
    T_imu_lidar = np.eye(4)
    T_imu_lidar[:3, :3], T_imu_lidar[:3, 3] = lio["lidar_R_to_imu"], lio["lidar_T_in_imu"]
    T_lidar_cam = np.linalg.inv(np.array(raw_cam["vendor_middle_matrix"]))
    T_lidar_cam[:3, :3] = Rotation.from_matrix(T_lidar_cam[:3, :3]).as_matrix()
    T_imu_cam = T_imu_lidar @ T_lidar_cam
    stamps = lio["pose_stamp_ns"]
    epoch = stamps[0]
    t = (stamps - epoch) / 1e9
    frame_t = (np.array([int(row["header_ns"]) for row in rows], dtype=np.int64) - epoch) / 1e9 + offset_s
    ids = np.flatnonzero((frame_t >= t[0]) & (frame_t <= t[-1]))
    rotations = Slerp(t, Rotation.from_quat(lio["lio_xyzw"]))(frame_t[ids]).as_matrix()
    xyz_imu = np.column_stack([np.interp(frame_t[ids], t, a) for a in lio["lio_xyz"].T])
    xyz_cam = xyz_imu + rotations @ T_imu_cam[:3, 3]
    return {rows[i]["image"]: (r @ T_imu_cam[:3, :3], c) for i, r, c in zip(ids, rotations, xyz_cam)}, T_imu_cam


def locate_heldout(model, database, image_name, keypoints, camera, references):
    hold_id = database.read_image_with_name(image_name).image_id
    pairs = defaultdict(Counter)
    for ref in references:
        if not database.exists_two_view_geometry(hold_id, ref.image_id):
            continue
        inlier_keys = database.read_two_view_geometry(hold_id, ref.image_id).inlier_matches
        for held_key, ref_key in inlier_keys:
            point = ref.points2D[ref_key]
            if point.has_point3D():
                pairs[held_key][point.point3D_id] += 1
    chosen = {}
    for held_key, candidates in pairs.items():
        common = candidates.most_common(2)
        if len(common) == 2 and common[0][1] == common[1][1]:
            continue
        point, support = common[0]
        if point not in chosen or support > chosen[point][1]:
            chosen[point] = (held_key, support)
    if len(chosen) < 20:
        return None
    xyz = np.asarray([model.points3D[p].xyz for p in chosen])
    xy = keypoints[[p for p, _ in chosen.values()], :2].astype(np.float64)
    est = pc.AbsolutePoseEstimationOptions()
    est.ransac.max_error = 3.0
    est.ransac.min_inlier_ratio = .25
    pose = pc.estimate_and_refine_absolute_pose(xy, xyz, camera, estimation_options=est)
    if pose is None or pose["num_inliers"] < 20:
        return None
    valid = np.asarray(pose["inlier_mask"])
    return pose["cam_from_world"].inverse(), xy[valid], xyz[valid]


def depths(points_lio, camera_r, camera_c, matrix, image_size):
    width, height = image_size
    camera_endpoints = (points_lio - camera_c) @ camera_r
    xyz = camera_endpoints[camera_endpoints[:, 2] > .5]
    xy = np.rint((xyz @ matrix.T)[:, :2] / xyz[:, 2, None]).astype(np.int32)
    in_image = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
    depth = np.full((height, width), np.inf)
    np.minimum.at(depth, tuple(xy[in_image, ::-1].T), xyz[in_image, 2])
    return depth


def eval_heldout_depth(xy, xyz, points_local, R, center, matrix, image_size):
    sparse = depths(points_local, R, center, matrix, image_size)
    d_min = minimum_filter(sparse, size=7)
    d_max = maximum_filter(np.where(np.isfinite(sparse), sparse, -np.inf), size=7)
    uv = np.rint(xy).astype("i4")
    uv[:, 0] = np.clip(uv[:, 0], 0, image_size[0] - 1)
    uv[:, 1] = np.clip(uv[:, 1], 0, image_size[1] - 1)
    xx, yy = uv.T
    reference = d_min[yy, xx]
    support = np.isfinite(reference)
    agree = np.full(len(reference), False)
    agree[support] = d_max[yy, xx][support] - reference[support] < .25
    visual_depth = (xyz - center) @ R[:, 2]
    error = abs(visual_depth[agree] - reference[agree])
    # Falsification control. At identical pixels and camera pose, compare to an
    # inconsistent, shifted point cloud.
    shifted = depths(points_local + np.array([.30, -.25, .15]), R, center, matrix, image_size)
    control = minimum_filter(shifted, size=7)[yy, xx][agree]
    control_good = np.isfinite(control)
    control_error = abs(visual_depth[agree][control_good] - control[control_good])
    return error, control_error, int(np.count_nonzero(support))


def percentiles(values, specs=(50, 90, 95)):
    return np.percentile(values, specs).tolist() if len(values) else None


def run(visual, clock, sfm, rays, out, metric_ba=None):
    out.mkdir(exist_ok=False, parents=True)
    with (visual / "frames.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    camera_json = json.loads((visual / "camera.json").read_text())
    offset_s = json.loads((clock / "camera_clock.json").read_text())["selected_offset_s_from_fit"]
    raw = np.load(rays)
    vendor, T_imu_cam = vendor_cameras(rows, camera_json, raw, offset_s)
    # Local LiDAR projective test uses raw posed returns, without SfM geometry.
    point_data = raw["endpoints"]
    point_blocks = raw["packet_index"]
    point_lio = point_data @ raw["world_R_from_lio"]
    kt = np.array(camera_json["K_pinhole"])
    wh = camera_json["dimensions"]
    image_by_id = {row["image"]: row for row in rows}
    sfm_json = json.loads((sfm / "summary.json").read_text())
    database = pc.Database.open(sfm / "features.db")
    tests, model_summary = [], []
    if metric_ba is None:
        cards = sfm_json["models"]
    else:
        prior = json.loads((metric_ba / "reconstruction_prior.json").read_text())
        cards = [{"model": "prior", "train_reg": prior["registered_frames"], "points": prior["points3D"],
                  "zero_observation_training_views": len(prior["zero_observation_frame_ids"]),
                  "mean_reproj_px": prior["rounds"][-1]["reprojection_mean_px"]}]
    for card in cards:
        if card["train_reg"] < 20:
            continue
        model = pc.Reconstruction((sfm / "models" / str(card["model"])) if metric_ba is None
                                   else metric_ba / "model_prior")
        registered = [model.images[i] for i in model.reg_image_ids() if model.images[i].name in vendor]
        centers = np.asarray([im.projection_center() for im in registered])
        target = np.asarray([vendor[im.name][1] for im in registered])
        try:
            if metric_ba is None:
                (scale, rotation, translation), errors, inliers = robust_similarity(centers, target)
            else:
                scale, rotation, translation = 1., np.eye(3), np.zeros(3)
                errors = np.linalg.norm(centers - target, axis=1)
                inliers = errors < .16
        except RuntimeError as exc:
            model_summary.append({**card, "fit": "FAILED", "reason": str(exc)})
            continue
        model_dict = {**card, "fit": "EVALUATED", "train_correspondences": len(centers),
                      "frame_registration": "training camera centers Sim(3)" if metric_ba is None
                      else "fixed prior world, no post-fit alignment",
                      "train_span_m": float(np.ptp(target, axis=0).max()),
                      "trained_sim3": {"scale_m_per_scene_unit": scale, "R": rotation.tolist(), "t_m": translation.tolist()},
                      "fit_inliers_16cm": int(inliers.sum()), "fit_p50_p90_p95_m": percentiles(errors)}
        camera = next(iter(model.cameras.values()))
        first, last = min(int(im.name[:6]) for im in registered), max(int(im.name[:6]) for im in registered)
        tests_model = []
        for row in rows:
            image = row["image"]
            index = int(image[:6])
            if row["spatial_fit"] == "True" or image not in vendor or not first <= index <= last:
                continue
            refs = [im for im in registered if abs(int(im.name[:6]) - index) <= 18]
            result = locate_heldout(model, database, image, database.read_keypoints(
                database.read_image_with_name(image).image_id), camera, refs)
            if result is None:
                continue
            pose, xy, xyz = result
            camera_c = apply_similarity(pose.translation, scale, rotation, translation)
            camera_r = rotation @ pose.rotation.matrix()
            xyz_metric = apply_similarity(xyz, scale, rotation, translation)
            prior_r, prior_c = vendor[image]
            err_angle = float(np.degrees(Rotation.from_matrix(camera_r.T @ prior_r).magnitude()))
            points_cam_prior = (xyz_metric - prior_c) @ prior_r
            projected = points_cam_prior @ kt.T
            prior_infront = points_cam_prior[:, 2] > .10
            pixel_error = np.linalg.norm(projected[prior_infront, :2] / projected[prior_infront, 2, None] - xy[prior_infront], axis=1)
            i = int(round(index * 1.5))
            local = abs(point_blocks.astype(np.int32) - i) < 90
            error, control, coverage = eval_heldout_depth(xy, xyz_metric, point_lio[local][::2], camera_r, camera_c, kt, wh)
            tests_model.append(dict(model=card["model"], image=image, pnp_inliers=len(xy),
                                    external_position_error_m=float(np.linalg.norm(camera_c - prior_c)),
                                    external_rotation_error_deg=err_angle, lens_projection_samples=len(pixel_error),
                                    external_reprojection_px_p50_p90_p95=percentiles(pixel_error),
                                    heldout_lidar_supported_px=coverage, depth_pairs=len(error),
                                    lidar_depth_abs_error_m_p50_p90_p95=percentiles(error),
                                    shifted_cloud_pairs=len(control),
                                    shifted_cloud_abs_depth_error_m_p50_p90_p95=percentiles(control)))
        model_dict["heldout_pnp_views"] = len(tests_model)
        model_dict["heldout_position_p50_p90_p95_m"] = percentiles([r["external_position_error_m"] for r in tests_model])
        model_dict["heldout_rotation_p50_p90_p95_deg"] = percentiles([r["external_rotation_error_deg"] for r in tests_model])
        model_dict["heldout_depth_views_ge_20_pairs"] = sum(r["depth_pairs"] >= 20 for r in tests_model)
        model_dict["heldout_depth_p50_px_error_m"] = percentiles([r["lidar_depth_abs_error_m_p50_p90_p95"][0]
                                                                  for r in tests_model if r["depth_pairs"] >= 20])
        model_dict["heldout_depth_shifted_control_p50_px_error_m"] = percentiles([r["shifted_cloud_abs_depth_error_m_p50_p90_p95"][0]
                                                                                  for r in tests_model if r["shifted_cloud_pairs"] >= 20])
        gates = {
            "continuous_model_has_ge_300_training_frames": card["train_reg"] - card.get("zero_observation_training_views", 0) >= 300,
            "wide_metric_support_ge_3m": model_dict["train_span_m"] >= 3,
            "training_pose_inlier_fraction_ge_80pct": float(inliers.mean()) >= .80,
            "heldout_position_p90_under_20cm": len(tests_model) >= 50 and model_dict["heldout_position_p50_p90_p95_m"][1] <= .20,
            "heldout_rotation_p90_under_5deg": len(tests_model) >= 50 and model_dict["heldout_rotation_p50_p90_p95_deg"][1] <= 5,
            "projective_depth_30_views_p50_under_10cm": model_dict["heldout_depth_views_ge_20_pairs"] >= 30
            and model_dict["heldout_depth_p50_px_error_m"][0] <= .10,
        }
        model_dict["acceptance"] = gates
        model_dict["status"] = "PASS" if all(gates.values()) else "FAILED"
        model_summary.append(model_dict)
        tests.extend(tests_model)
    summary = {"T_imu_from_camera_vendor_candidate": T_imu_cam.tolist(), "header_plus_offset_s": offset_s,
               "visual_sfm": sfm_json, "metric_ba": str(metric_ba.resolve()) if metric_ba else None,
               "models": model_summary, "heldout_pnp_total_across_models": len(tests),
               "visual_metric_binding": ("PASS" if any(m.get("status") == "PASS" for m in model_summary) else "FAILED")}
    (out / "binding.json").write_text(json.dumps(summary, indent=2) + "\n")
    if tests:
        with (out / "heldout.csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=tests[0].keys())
            writer.writeheader()
            writer.writerows(tests)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("visual", type=Path)
    parser.add_argument("clock", type=Path)
    parser.add_argument("sfm", type=Path)
    parser.add_argument("rays", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--metric-ba", type=Path)
    args = parser.parse_args()
    run(args.visual, args.clock, args.sfm, args.rays, args.out, args.metric_ba)
