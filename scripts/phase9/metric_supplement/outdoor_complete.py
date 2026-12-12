"""Run the frozen Outdoor1 CPU bridge and metrology experiment in a new directory."""
import argparse
from collections import Counter
import csv
from itertools import combinations
import json
from pathlib import Path
import platform
import subprocess

import cv2
import numpy as np
import scipy
from scipy.spatial.transform import Rotation

from common import REPO, SFM, VIEWS, pct, sha256, write_csv, write_json
import outdoor_sources as src
import outdoor_geometry as geo
from scripts.phase9.sensors.trajectory import similarity

PROTOCOL = REPO / "study/phase9/2026-12-11/supplement/outdoor/protocol.md"
HOLDOUT = (925, 929, 945, 949, 953, 957, 1060, 1064, 1068, 1072, 1076, 1080)
FIRST, LAST = 900, 1080
GUARD = 1060
SEGMENT_CHANGE = 952
SAMPLE_RANGES = {"early": (920, 941), "late": (962, 1054)}
FIXED_RTK = (48, 49, 50, 56)


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def role(number):
    return "early" if number <= 941 else "bridge" if number < 962 else "late"


def metadata_only_ids():
    return {GUARD}


def read_roles():
    s80_rows = json.loads(VIEWS.read_text())
    s80_train = {r["id"] for r in s80_rows if r["split"] == "train"}
    old_dev = {r["id"] for r in s80_rows if r["split"] == "test"}
    old_sensor = {
        int(r["name"].split("_")[1]) for r in read_csv(src.OLD_RTK)
        if r["role"] == "holdout" and r["valid_fixed"] == "True"
    }
    historic = {int(r["source_frame"]): r["assigned_role"] for r in read_csv(src.CANDIDATES)}
    excluded = set(HOLDOUT) | old_dev | old_sensor | {f for f, r in historic.items() if r != "train"}
    plan = {
        segment: [i for i in range(first, last+1, 3) if i not in excluded]
        for segment, (first, last) in SAMPLE_RANGES.items()
    }
    roles = {}
    for number in range(FIRST, LAST+1):
        roles[number] = {
            "group": role(number), "frozen_holdout": number in HOLDOUT, "metadata_only": number == GUARD,
            "fit_arm": next((key for key, value in plan.items() if number in value), ""),
            "S80_RGB_training": number in s80_train, "old_development_RGB": number in old_dev,
            "old_17_sensor_holdout": number in old_sensor, "old_candidate_role": historic.get(number, ""),
        }
    return plan, roles


def closest_index(times, target):
    j = np.searchsorted(times, target).clip(1, len(times)-1)
    return np.where(abs(times[j] - target) < abs(times[j-1] - target), j, j-1)


def nearest_value(times, target):
    return times[closest_index(times, target)]


def score_stats(errors):
    if not len(errors):
        return {"n": 0, "p50": None, "p95": None, "rmse": None}
    return {"n": len(errors), "p50": float(np.percentile(errors, 50)),
            "p95": float(np.percentile(errors, 95)), "rmse": float(np.mean(np.square(errors)) ** .5)}


def numbers(value):
    return np.round(value, 12).tolist() if value is not None else None


def apply_similarity(transform, pose):
    s, r, t = transform
    return src.make_pose(r @ pose[:3, :3], s * r @ pose[:3, 3] + t)


def centers(poses, ids):
    return np.array([poses[i][:3, 3] for i in ids])


def fit_to(visual, reference, plan):
    target = {i: p for i, p in reference.items() if p is not None}
    used = [i for i in plan if i in visual and i in target]
    if len(used) < 3:
        raise ValueError(f"fewer than three aligned anchors: {used}")
    x, y = centers(visual, used), centers(target, used)
    transform = similarity(x, y)
    prediction = transform[0] * x @ transform[1].T + transform[2]
    return transform, {
        "used": used, "requested": plan, "parameters": {
            "scale": transform[0], "R": numbers(transform[1]), "t": numbers(transform[2]),
        },
        "training_centre_m": score_stats(np.linalg.norm(prediction-y, axis=1)),
        "training_centre_singular_values_m": numbers(np.linalg.svd(y-y.mean(axis=0), compute_uv=False)),
    }


def fixed_rtk(rtk, queries):
    time = np.array([r[0] for r in rtk], dtype=np.int64)
    fix = np.array([r[1] for r in rtk])
    llh = np.array([r[2:5] for r in rtk])
    origin = llh[np.flatnonzero(np.isin(fix, FIXED_RTK))[0]]
    enu = src.local_metres(llh, origin)
    j = np.searchsorted(time, queries, side="right").clip(1, len(time)-1)
    span = time[j] - time[j-1]
    good = ((queries >= time[j-1]) & (queries <= time[j])
            & np.isin(fix[j], FIXED_RTK) & np.isin(fix[j-1], FIXED_RTK) & (span <= 220_000_000)
            & (span > 0))
    alpha = np.divide(queries-time[j-1], span, where=span > 0, out=np.zeros(len(span)))
    values = np.array(enu[j-1] + alpha[:, None] * (enu[j] - enu[j-1]))
    brackets = np.column_stack((time[j-1], time[j], fix[j-1], fix[j])).tolist()
    stats = {"PVT_types": dict(Counter(str(k) for k in fix)), "raw_count": len(fix),
             "origin_lat_lon_height": numbers(origin), "fixed_types": FIXED_RTK, "max_bracket_ms": 220}
    return {i: values[i-FIRST] if good[i-FIRST] else None for i in range(FIRST, LAST+1)}, brackets, stats


def align_rigid(source, target, fit_ids):
    kept = [i for i in fit_ids if source[i] is not None and target[i] is not None]
    x = np.array([source[i] for i in kept])
    y = np.array([target[i] for i in kept])
    s, r, _ = similarity(x, y)
    t = y.mean(axis=0) - r @ x.mean(axis=0)
    return (1., r, t), {
        "used": kept, "scale_fixed": 1, "free_similarity_diagnostic_scale": s,
        "R": numbers(r), "t": numbers(t),
        "training_centre_m": score_stats(np.linalg.norm(x @ r.T+t-y, axis=1)),
    }


def pose_angle(a, b):
    return float(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude() * 180/np.pi)


def read_poses(index, camera, vendor_bytes):
    device = np.array([camera.get(("left", i), index["left", i])["header_ns"] for i in range(FIRST, LAST+1)])
    record = np.array([camera.get(("left", i), index["left", i])["record_ns"] for i in range(FIRST, LAST+1)])
    lio_trajectory, vendor_trajectory = src.read_lio(), src.read_vendor(vendor_bytes)
    lio_body, lio_ok, lio_gap = src.sample_pose(lio_trajectory, device, 220_000_000)
    vendor_pose, vendor_ok, vendor_gap = src.sample_pose(vendor_trajectory, record, 650_000_000)
    camera_lidar, body_lidar, poly = src.read_extrinsics()
    lidar_camera = np.linalg.inv(camera_lidar)
    lio = {i: p if ok else None for i,p,ok in zip(
        range(FIRST, LAST+1), lio_body @ body_lidar @ lidar_camera, lio_ok)}
    # Supplier origin/axes are an explicit hypothesis. Keep it fixed before inspecting holdouts.
    vendor = {i: p if ok else None for i,p,ok in zip(
        range(FIRST, LAST+1), vendor_pose @ lidar_camera, vendor_ok)}
    timing = {
        "device": device, "record": record, "FAST_LIO_ms": lio_gap, "vendor_ms": vendor_gap,
        "vendor_nearest_ms": (nearest_value(vendor_trajectory[0], record) - record) / 1e6,
    }
    return lio, vendor, lio_trajectory, body_lidar, timing, {
        "T_camera_from_lidar": numbers(camera_lidar), "T_body_from_lidar": numbers(body_lidar),
        "vendor_pose_hypothesis": "T_vendor_world_from_lidar", "vendor_polynomial_camera": poly,
    }


def image_receipt(index, camera, out, roles):
    rows = []
    meta = src.read_metadata()
    shot, trigger, sync = (meta[k] for k in ["/sharevins/shot", "/camera_agent/shot_trigger", "/ssync/sync_time"])
    right = sorted((r["header_ns"], r["number"]) for k, r in camera.items() if k[0] == "right")
    right_t = np.array([r[0] for r in right])
    for number in range(FIRST, LAST+1):
        left = camera.get(("left", number))
        right_same_index = camera.get(("right", number))
        left_index = index.get(("left", number))
        r = {"number": number, **roles[number],
             "left_raw_available": left is not None, "right_raw_available": right_same_index is not None}
        for side, meta_row in (("left", left), ("right", right_same_index)):
            for key in ("record_ns", "header_ns", "sequence", "tag", "index_metadata_match", "jpeg_index_match",
                        "jpeg_sha256", "thumb", "recomputed_pinhole", "historical_pinhole_max_rgb_diff"):
                r[f"{side}_{key}"] = meta_row[key] if meta_row is not None else None
        t = left["header_ns"] if left else left_index["header_ns"]
        b = left["record_ns"] if left else left_index["record_ns"]
        m = shot[closest_index(shot[:, 0], t)]
        tr = trigger[closest_index(trigger[:, 0], b)]
        sy = sync[closest_index(sync[:, 0], t)]
        nr = right[closest_index(right_t, t)]
        r.update({
            "left_right_same_source_delta_device_ms": (right_same_index["header_ns"]-t)/1e6 if right_same_index else None,
            "left_right_same_source_sequence_match": bool(left and right_same_index and left["sequence"] == right_same_index["sequence"]),
            "nearest_right_device_number": nr[1], "nearest_right_minus_left_ms": (nr[0]-t)/1e6,
            "nearest_mcu_event_id": int(m[2]), "nearest_mcu_photo_number": int(m[3]),
            "left_minus_mcu_event_ms": float((t-m[0])/1e6),
            "MCU_exact_header_matches": int((shot[:, 0] == t).sum()),
            "left_record_minus_nearest_shot_trigger_ms": float((b-tr[0])/1e6),
            "nearest_sync_minus_left_device_ms": float((sy[0]-t)/1e6),
            "nearest_sync_minus_RTK_ns": int(sy[0]-sy[1]),
            "linux_minus_device_ns": int(b-t),
        })
        rows.append(r)
    write_csv(out/"frame_clock_inventory.csv", rows)
    return rows


def bridge_pairs(db, db_ids, eval_db, eval_ids, images, lio, rtk, vendor, timing, scale, out):
    full = range(FIRST, LAST+1)
    requests = [(kind, ("left", a), ("left", b)) for kind, pair_list in (
        ("adjacent", zip(full, range(FIRST+1, LAST+1))),
        ("bridge_all", combinations(range(941, 963), 2)),
    ) for a, b in pair_list]
    requests.extend(("bridge_stereo_same_index", ("left", f), ("right", f)) for f in range(941, 963))
    requests.extend(("bridge_right_adjacent", ("right", f), ("right", f+1)) for f in range(941, 962))
    rows = []
    for kind, a, b in requests:
        guard = a[1] == GUARD or b[1] == GUARD
        im, jm = images.get(a), images.get(b)
        fa, fb = a[1], b[1]
        tentative, inliers, config = (None, None, None) if guard else src.pair_stats(db, a, b, db_ids)
        eval_tentative, eval_inliers, eval_config = (None,None,None) if guard else src.pair_stats(eval_db,a,b,eval_ids)
        c = len(np.intersect1d(im["obs"]["pid"], jm["obs"]["pid"])) if im and jm and not guard else None
        same_side = a[0] == b[0] == "left"
        vis = float(np.linalg.norm(im["pose"][:3, 3] - jm["pose"][:3, 3])) if im and jm else None
        r = {
            "pair_group": kind, "source_a": src.filename(fa, a[0]), "source_b": src.filename(fb, b[0]),
            "db_image_a": db_ids.get(a), "db_image_b": db_ids.get(b), "metadata_only": guard,
            "tentative_db_matches": tentative, "DB_pair_record_present": inliers is not None,
            "DB_verified_inliers": (inliers or 0) if not guard and a in db_ids and b in db_ids else None,
            "DB_geometry_config": config, "historical_in_model_a": im is not None,
            "historical_in_model_b": jm is not None, "historical_shared_points": c,
            "historical_pose_source_a": im["provenance"] if im else None,
            "historical_pose_source_b": jm["provenance"] if jm else None,
            "evaluation_DB_image_a": eval_ids.get(a), "evaluation_DB_image_b": eval_ids.get(b),
            "evaluation_DB_tentative_matches": eval_tentative, "evaluation_DB_verified_inliers": eval_inliers,
            "evaluation_DB_geometry_config": eval_config, "evaluation_DB_pair_record_present": eval_inliers is not None,
            "historical_rel_rotation_deg": pose_angle(im["pose"], jm["pose"]) if im and jm else None,
            "historical_translation_scene_unit": vis, "history_scaled_using_late_fit_m": vis*scale if vis is not None else None,
            "delta_device_s": (timing["device"][fb-FIRST]-timing["device"][fa-FIRST])/1e9 if same_side else None,
            "delta_record_s": (timing["record"][fb-FIRST]-timing["record"][fa-FIRST])/1e9 if same_side else None,
        }
        for label, trajectory in [("FAST_LIO_cam", lio), ("vendor_cam", vendor)]:
            i, j = trajectory[fa], trajectory[fb]
            r[f"{label}_translation_m"] = float(np.linalg.norm(i[:3,3]-j[:3,3])) if same_side and i is not None and j is not None else None
            r[f"{label}_rel_rotation_deg"] = pose_angle(i, j) if same_side and i is not None and j is not None else None
        r["fixed_RTK_antenna_translation_m"] = float(np.linalg.norm(rtk[fa]-rtk[fb])) if same_side and rtk[fa] is not None and rtk[fb] is not None else None
        rows.append(r)
    write_csv(out/"pair_inventory.csv", rows)
    return rows


def comparisons(predictions, lio, rtk, lio_to_enu, timing, roles, out):
    frames, chords, summaries = [], [], {}
    for arm, poses in predictions.items():
        for i in HOLDOUT:
            p = poses.get(i)
            lio_ref, rtk_ref = lio[i], rtk[i]
            row = {"arm": arm, "frame": i, **roles[i], "pose_available": p is not None,
                   "FAST_LIO_reference": lio_ref is not None, "fixed_RTK_reference": rtk_ref is not None,
                   "LIO_bracket_ms": float(timing["FAST_LIO_ms"][i-FIRST]),
                   "vendor_bracket_ms": float(timing["vendor_ms"][i-FIRST])}
            row["LIO_centre_error_m"] = float(np.linalg.norm(p[:3,3]-lio_ref[:3,3])) if p is not None and lio_ref is not None else None
            row["LIO_camera_rot_error_deg"] = pose_angle(p, lio_ref) if p is not None and lio_ref is not None else None
            row["RTK_antenna_error_m"] = float(np.linalg.norm(apply_similarity(lio_to_enu,p)[:3,3]-rtk_ref)) if p is not None and rtk_ref is not None else None
            frames.append(row)
        for ref_name, reference in [("FAST_LIO_camera", {i: p[:3,3] if p is not None else None for i,p in lio.items()}),
                                    ("fixed_RTK_antenna", rtk)]:
            for i, j in combinations(HOLDOUT, 2):
                x, y = reference[i], reference[j]
                d = np.linalg.norm(x-y) if x is not None and y is not None else None
                a, b = poses.get(i), poses.get(j)
                valid = bool(d is not None and d > 1 and a is not None and b is not None)
                p = np.linalg.norm(a[:3, 3]-b[:3, 3]) if a is not None and b is not None else None
                chords.append({"arm": arm, "reference": ref_name, "frame_a": i, "frame_b": j,
                               "group": role(i) if role(i) == role(j) else "cross_segment",
                               "reference_chord_m": d, "predicted_chord_m": p, "reference_over_1m": d is not None and d > 1,
                               "scorable": valid, "abs_relative_error_percent": float(abs(p-d)/d*100) if valid else None})
        report = {}
        for group in ("all_12", "early", "bridge", "late", "no_old_S80_or_guard_9"):
            chosen = [r for r in frames if r["arm"] == arm and (
                group == r["group"] or group == "all_12" or
                (group == "no_old_S80_or_guard_9" and r["frame"] not in (957, 1060, 1064)))]
            report[group] = {
                "requested_frames": len(chosen), "poses": sum(r["pose_available"] for r in chosen),
                "lio_centre_m": score_stats([r["LIO_centre_error_m"] for r in chosen if r["LIO_centre_error_m"] is not None]),
                "rtk_antenna_m": score_stats([r["RTK_antenna_error_m"] for r in chosen if r["RTK_antenna_error_m"] is not None]),
                "lio_rotation_deg": score_stats([r["LIO_camera_rot_error_deg"] for r in chosen if r["LIO_camera_rot_error_deg"] is not None]),
            }
        for ref in ("FAST_LIO_camera", "fixed_RTK_antenna"):
            report[ref + "_chord"] = {}
            for g in ("all_12", "early", "bridge", "late", "cross_segment"):
                requested = [r for r in chords if r["arm"] == arm and r["reference"] == ref
                             and (g == "all_12" or r["group"] == g)]
                report[ref+"_chord"][g] = {"requested_pairs": len(requested),
                    "reference_available": sum(r["reference_chord_m"] is not None for r in requested),
                    "reference_over_1m": sum(bool(r["reference_over_1m"]) for r in requested),
                    "absolute_relative_percent": score_stats([r["abs_relative_error_percent"] for r in requested if r["scorable"]])}
        summaries[arm] = report
    write_csv(out/"holdout_centres.csv", frames)
    write_csv(out/"holdout_chords.csv", chords)
    return summaries


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(322)
    plan, roles = read_roles()
    fit_ids = plan["early"] + plan["late"]
    write_json(out/"frozen_execution.json", {
        "protocol_sha256": sha256(PROTOCOL), "frozen_holdout": list(HOLDOUT),
        "guard_policy": "1060 camera, timing, and historical pose metadata only. No pixels, tracks, scans or PnP.",
        "previously_exposed": {"945": "Phase V selected candidate; excluded from all new fitting", "957": "old development image",
                               "1064": "S80 RGB train and historical sensor holdout"},
        "fit_by_segment": plan, "fit_rule": "Every third starting at each lower endpoint; exclude the new 12, old 8/17 and protected historic roles",
        "segment_rule": "Before 952 early; from 952 late, based on midpoint of 941 and 962; thus bridge/tail extrapolate",
        "geometry_filters": {"tri_min_observations": 2, "ray_system_eigenvalue_per_observation_min": .0001,
            "maximum_fit_ray_residual_deg": .6, "raw_echo_time_window_ms": 350, "echo_voxel_m": .025,
            "raw_range_m": [.5,60], "image_front_layer_cell_px": 4, "max_front_layer_m": .12,
            "plane_nearest_px": 6, "plane_support_radius_m": .35, "plane_min_returns": 8,
            "plane_point_abs_p95_max_m": .06, "minimum_projected_incidence_abs": .20,
            "point_ray_radial_difference_occlusion_m": .30, "occlusions_preserved_in_absolute_errors": True},
        "trajectory_prior": "One scale-fixed vendor-to-FAST-LIO transform on listed fit centres; T_vendor_from_lidar assumption. A second trajectory arm applies one fixed camera-axis correction from the same anchors.",
        "pnp": "Trajectory prior and historical observed track IDs scored against train-only triangulation; no sensor data for query alignment",
        "historical_points_control": "Use the unchanged complete historical COLMAP points. Historical evaluations do not enter its training, and some other holdout RGB did.",
    })
    index = src.read_index()
    # Previously protected frames are left out of the fit. Display only frozen score-only RGB
    # and non-protected bridge endpoints/training candidates after all models were specified.
    image_scores = {f for f in range(941,963) if roles[f]["old_candidate_role"] not in ("evaluation","guard")}
    image_scores |= set(HOLDOUT) - {GUARD}
    camera, rtk_data, scans, vendor_bytes, thumbs, archive = src.read_archive(
        index, image_scores, {i: index["left",i]["header_ns"] for i in HOLDOUT if i != GUARD}, out)
    clocks = image_receipt(index, camera, out, roles)
    assert all(r["index_metadata_match"] for r in camera.values())
    assert not ({"left_001060.webp","right_001060.webp","pinhole_1060.webp"} & {p.name for p in thumbs.values()})
    images, normalization, matched = src.read_model(index, set(range(FIRST,LAST+1)) - metadata_only_ids())
    for key in camera.keys() & images.keys():
        if images[key]["manifest_sha"] != index[key]["image_sha256"]:
            raise ValueError(f"COLMAP/source index hash disagreement {key}")
    db, db_ids = src.open_db()
    for key in db_ids.keys() & images.keys():
        if images[key]["image_id"] != db_ids[key]:
            raise ValueError(f"SQLite/model id disagreement {key}")
    eval_db, eval_ids = src.open_db(src.EVAL_DB)
    report_only = {i for i in range(FIRST,LAST+1) if roles[i]["old_candidate_role"]=="evaluation"}
    legacy = src.read_legacy_eval(eval_db,eval_ids,index,images,normalization,report_only)
    assert not set(fit_ids) & {i for _side,i in legacy}
    images.update(legacy)
    geo.observation_rays(images, src.read_extrinsics()[2])
    lio, vendor, lio_trajectory, body_lidar, timing, extrinsics = read_poses(index, camera, vendor_bytes)
    rtk, rtk_brackets, rtk_stats = fixed_rtk(rtk_data, timing["device"])
    visual = {i: p["pose"] for (side,i),p in images.items() if side == "left"}
    lio_xyz = {i: p[:3,3] if p is not None else None for i,p in lio.items()}
    vendor_xyz = {i: p[:3,3] if p is not None else None for i,p in vendor.items()}
    lio_to_enu, lio_enu = align_rigid(lio_xyz, rtk, fit_ids)
    vendor_to_lio, vendor_fit = align_rigid(vendor_xyz, lio_xyz, fit_ids)
    global_fit, single_fit = fit_to(visual, lio, fit_ids)
    early_fit, early_stats = fit_to(visual, lio, plan["early"])
    late_fit, late_stats = fit_to(visual, lio, plan["late"])
    pairs = bridge_pairs(db, db_ids, eval_db, eval_ids, images, lio, rtk, vendor, timing, late_fit[0], out)
    db.close()
    eval_db.close()
    predictions = {
        "single_sim3": {i: apply_similarity(global_fit, p) for i,p in visual.items()},
        "segmented_sim3": {i: apply_similarity(early_fit if i<SEGMENT_CHANGE else late_fit, p) for i,p in visual.items()},
        "vendor_trajectory": {i: apply_similarity(vendor_to_lio,p) if p is not None else None for i,p in vendor.items()},
    }
    vendor_prior = predictions["vendor_trajectory"]
    vendor_axis_fit_ids = [i for i in fit_ids if vendor_prior[i] is not None and lio[i] is not None]
    corrections = np.stack([vendor_prior[i][:3,:3].T @ lio[i][:3,:3] for i in vendor_axis_fit_ids])
    vendor_axis = Rotation.from_matrix(corrections).mean().as_matrix()
    predictions["vendor_axis_calibrated"] = {
        i: src.make_pose(p[:3,:3] @ vendor_axis, p[:3,3]) if p is not None else None for i,p in vendor_prior.items()
    }
    map_choices = {
        "single_sim3": {"single": fit_ids},
        "segmented_sim3": plan,
        "vendor_trajectory": {"single": fit_ids},
        "vendor_axis_calibrated": {"single": fit_ids},
    }
    tri = {
        arm: {seg: geo.triangulate({i: predictions[arm][i] for i in ids if predictions[arm].get(i) is not None}, images)
              for seg, ids in mapping.items()} for arm, mapping in map_choices.items()
    }
    pnp = {}
    for i in HOLDOUT:
        prior, observed = predictions["vendor_axis_calibrated"].get(i), images.get(("left",i))
        if i == GUARD or prior is None or observed is None:
            pnp[i] = (None, None, None, "guard_metadata_only" if i == GUARD else "missing_vendor_or_observations")
        else:
            pnp[i] = geo.localize(prior, tri["vendor_axis_calibrated"]["single"], observed, observed["virtual_K"])
    predictions["trajectory_guided_pnp"] = {i: v[0] for i,v in pnp.items()}
    tri["trajectory_guided_pnp"] = tri["vendor_axis_calibrated"]
    write_csv(out/"pnp_outcomes.csv", [
        {"frame": i, "matched_tracks": v[1], "inlier_tracks": v[2], "reason": v[3]} for i,v in pnp.items()
    ])
    centres = comparisons(predictions, lio, rtk, lio_to_enu, timing, roles, out)
    historical_ids, historical_xyz = src.read_historical_points(images, set(HOLDOUT) - {GUARD}, normalization)
    predictions["historical_map_single"] = predictions["single_sim3"]
    predictions["historical_map_segmented"] = predictions["segmented_sim3"]
    for arm, maps in [("historical_map_single", {"single":global_fit}),
                      ("historical_map_segmented", {"early":early_fit, "late":late_fit})]:
        tri[arm] = {name:(historical_ids, s*historical_xyz@r.T+t) for name,(s,r,t) in maps.items()}
    evaluate_geometry(out, images, roles, scans, lio, lio_trajectory, body_lidar, predictions, tri, timing["device"])
    write_csv(out/"track_poses.csv", [
        {"frame": i, "device_ns": int(timing["device"][i-FIRST]), "record_ns": int(timing["record"][i-FIRST]),
         "FAST_LIO_camera_xyz_m": numbers(lio_xyz[i]), "vendor_camera_xyz_m": numbers(vendor_xyz[i]),
         "fixed_RTK_antenna_xyz_m": numbers(rtk[i]), "RTK_bracket_and_status": rtk_brackets[i-FIRST],
         **{arm: numbers(p[i][:3,3]) if p.get(i) is not None else None for arm,p in predictions.items()}}
        for i in range(FIRST,LAST+1)
    ])
    bridge = [r for r in pairs if r["pair_group"] == "bridge_all" and r["source_a"] == "left_000941" and r["source_b"] == "left_000962"][0]
    receipt = {
        "git": subprocess.check_output(["git","rev-parse","HEAD"], cwd=REPO, text=True).strip(),
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__, "scipy": scipy.__version__,
                    "GPU_used": False, "OpenCV_threads": cv2.getNumThreads()},
        "archive": archive, "NORMALIZED_SFM": normalization, "LIO_REF_AND_VENDOR": extrinsics,
        "RTK": rtk_stats, "registered_normalized_image_poses": matched,
        "raw_left_right_matches_to_manifest": len(camera), "JPEG_hash_verified": sum(r["jpeg_index_match"] is True for r in camera.values()),
        "recomputed_pinhole_max_diff_0": sum(r["historical_pinhole_max_rgb_diff"] == 0 for r in camera.values()),
        "historic_evaluation_PnP_score_only": {src.filename(i,side): len(frame["obs"]) for (side,i),frame in legacy.items()},
        "raw_scans_selected": len(scans), "full_left_900_1080": len(clocks),
        "fit_results": {"single_sim3": single_fit, "early_sim3": early_stats, "late_sim3": late_stats,
                        "vendor_to_lio": vendor_fit, "lio_camera_to_rtk_antenna": lio_enu},
        "vendor_axis_correction": {"fit_frames":vendor_axis_fit_ids,"R":numbers(vendor_axis)},
        "independent_check_summary": centres, "breakpoint_941_962": bridge,
        "comparison_map_point_count": {arm: {g:len(model[0]) for g,model in segs.items()} for arm,segs in tri.items()},
        "inputs_sha256": {str(p): sha256(p) for p in [PROTOCOL, src.RAW_MANIFEST, src.BUNDLE, VIEWS, src.CANDIDATES,
                          src.OLD_RTK, src.INFO, src.CAL, src.LIO_BAG, src.LIO_DIR/"resolved_params.yaml",
                          SFM/"database.db", SFM/"sparse/images.bin", SFM/"sparse/cameras.bin", SFM/"sparse/points3D.bin",
                          src.EVAL_DB, src.EVAL_POSES, src.VIRTUAL_MAP,
                          src.REVIEW/"outdoor1_timing_and_breakpoint.json", Path(__file__),
                          Path(src.__file__), Path(geo.__file__), Path(geo.sys.modules[geo.PolynomialCamera.__module__].__file__)]},
    }
    write_json(out/"results.json", receipt)


def evaluate_geometry(out, images, roles, scans, lio, lio_trajectory, body_lidar, predictions, tri, device_ns):
    results, frame_support, scans_rows = [], [], []
    groups = {}
    for i in HOLDOUT:
        frame = images.get(("left",i))
        ref = lio[i]
        status = ("guard_metadata_only" if i == GUARD else
                  "no_registered_visual_frame" if frame is None else
                  "no_independent_camera_pose" if ref is None else "")
        if not status:
            ns = device_ns[i-FIRST]
            cloud, scan_stats = geo.world_echoes(scans, ns, lio_trajectory, body_lidar)
            for seq,hdr,base,pack,in_time,usable in scan_stats:
                scans_rows.append({"frame":i,"scan_seq":seq,"header_ns":hdr,"timebase_ns":base,"raw_return_count":pack,
                                   "filtered_and_time_window_count":in_time,"valid_body_pose_count":usable})
            echoes, uv, raster_cells, in_camera = geo.visible_echoes(cloud, ref, frame["virtual_K"])
            observed = geo.measured_planes(frame, echoes, uv, ref, frame["virtual_K"])
            markers = {"states": dict(Counter(observed[1])), "echo_occupied_4px_cells": raster_cells,
                       "virtual_fov_cells": (geo.FRAME_SIZE//4)**2, "echo_xyz_voxels": len(cloud),
                       "echoes_projected_in_camera": in_camera, "front_echoes": len(echoes),
                       "raw_scan_count":len(scan_stats)}
            frame_support.append({"frame": i, **roles[i], "status":"scored" if scan_stats else "no_raw_scans", **markers})
            np.savez_compressed(out/f"echo_{i:04d}.npz", xyz=echoes, pixel_uv=uv)
        else:
            frame_support.append({"frame": i, **roles[i], "status":status, "states":{}, "echo_occupied_4px_cells":None,
                                  "virtual_fov_cells":None,"echo_xyz_voxels":None,"echoes_projected_in_camera":None,
                                  "front_echoes":None,"raw_scan_count":None})
        for arm, candidate in tri.items():
            segment = ("early" if i<SEGMENT_CHANGE else "late") if "early" in candidate else "single"
            if status:
                rowset = [{"frame": i, "group": role(i), "arm": arm, "band_m": band, "frame_status":status,
                           "historical_tracks":None, "tracks_in_virtual_FOV": None, "without_measured_plane":None,
                           "fit_map_tracks_in_FOV":None,"observed_plane_tracks_in_band":None,"real_match_count":0,
                           "p50_m":None,"p95_m":None,"suspected_occlusion_count":0, "suspected_occlusion_fraction":None,
                           "out_of_3d_candidate_no_error_reported":None} for band, _lo, _hi in geo.DISTANCE_BANDS]
                detailed = None
            else:
                rowset, detailed = geo.score_surface(
                    i, role(i), arm, predictions[arm].get(i), candidate[segment], frame, observed, ref)
                np.savez_compressed(out/f"surface_{arm}_{i:04d}.npz", **detailed)
            results.extend(rowset)
            for (band,lo,hi), row in zip(geo.DISTANCE_BANDS, rowset):
                for group in (role(i),"all_12"):
                    target = groups.setdefault((arm,group,band), {"errors":[], "eligible":0,"occlusions":0,"frames":0,"match_frames":0})
                    target["frames"] += 1
                    target["eligible"] += row["observed_plane_tracks_in_band"] or 0
                    target["occlusions"] += row["suspected_occlusion_count"]
                    if row["real_match_count"]:
                        target["match_frames"] += 1
                        dist = detailed["reference_distance_m"]
                        errors = detailed["surface_residual_m"]
                        mask = (dist>=lo)&(dist<hi)&np.isfinite(errors)
                        target["errors"].extend(errors[mask])
    write_csv(out/"surface_by_frame.csv", results)
    write_csv(out/"surface_raw_scans.csv", scans_rows)
    write_json(out/"surface_support.json", frame_support)
    write_json(out/"surface_by_group.json", [
        {"arm":arm,"group":group,"band_m":band,
         "point_to_independent_local_plane_m":score_stats(v["errors"]),
         "requested_frames":v["frames"],"frames_with_matches":v["match_frames"],
         "sensor_supported_track_count":v["eligible"],"suspected_occlusion_count":v["occlusions"],
         "suspected_occlusion_fraction":v["occlusions"]/len(v["errors"]) if v["errors"] else None}
        for (arm,group,band),v in groups.items()
    ])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path, help="new run directory")
    args = cli.parse_args()
    main(args.out.resolve())
