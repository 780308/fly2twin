"""Evaluate vendor and fitted S20 calibration on frozen stereo–LiDAR observations."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import csv
import json

import cv2
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from common import pct, sha256, write_csv, write_json
from floor9_capture import METHOD, POINT_HALF_WINDOW_NS, SIZE, WINDOWS, WINDOW_REPLAY, Trajectories

GROUPS = ("fit", "pixel", "distance", "pixel_distance", "time", "time_pixel", "time_distance",
          "time_pixel_distance")
GATES = ("pixel", "distance", "time", "time_pixel_distance")
BANDS = (("0.5_to_1.5_m", .5, 1.5), ("1.5_to_3_m", 1.5, 3.), ("3_to_6_m", 3., 6.))
FIT_UNITS = np.array([np.deg2rad(1)]*3 + [.025]*3 + [.010])
FIT_BOUNDS = np.array([3.]*3 + [3.]*3 + [4.])
RADIUS = 3
MIN_HITS = 3
MAX_SPREAD_M = .25


@dataclass
class PlaneSet:
    window: str
    pair: int
    t_ns: int
    stereo_cam: np.ndarray
    means_world: np.ndarray
    normals_world: np.ndarray


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def pose(model, body_from_camera, t_ns, scaled):
    prep = np.asarray(scaled) * FIT_UNITS
    rotation, translation = model.eval(METHOD, model.seconds(np.atleast_1d(t_ns)) + prep[6])
    rel = body_from_camera[:3, :3]
    offset = body_from_camera[:3, 3] + rel @ prep[3:6]
    return rotation @ rel @ Rotation.from_rotvec(prep[:3]).as_matrix(), translation + rotation @ offset


def xy_slots(points, k):
    # Finite cam0 optical Z is the projective depth throughout.
    x = np.zeros((len(points), 2), dtype="i4")
    eligible = (points[:, 2] > .08) & np.isfinite(points).all(axis=1)
    x[eligible] = np.rint((points[eligible] @ k.T)[:, :2] / points[eligible, 2:]).astype("i4")
    ok = eligible & (x >= 0).all(axis=1) & (x < np.array(SIZE)).all(axis=1)
    return x, ok


def front_cloud(world, k, rotation, center):
    camera = (world - center) @ rotation
    x, ok = xy_slots(camera, k)
    ids = np.flatnonzero(ok)
    x = x[ids]
    flat = x[:, 1] * SIZE[0] + x[:, 0]
    order = np.lexsort((camera[ids, 2], flat))
    _, first = np.unique(flat[order], return_index=True)
    chosen = ids[order[first]]
    return camera[chosen], world[chosen], x[order[first]]


def score(stereo_cam, xy, visibility, points, k, rotation, center):
    xyz, world, pixels = front_cloud(points, k, rotation, center)
    dims = SIZE[::-1]
    depth = np.full(dims, np.inf, dtype="f4")
    depth[tuple(pixels.T[::-1])] = xyz[:, 2]
    hit = np.isfinite(depth)
    near = minimum_filter(depth, size=2*RADIUS+1)
    far = maximum_filter(np.where(hit, depth, -np.inf), size=2*RADIUS+1)
    counts = cv2.boxFilter(hit.astype("f4"), -1, (2*RADIUS+1, 2*RADIUS+1), normalize=False,
                           borderType=cv2.BORDER_CONSTANT)
    u, v = np.clip(xy, 0, np.array(SIZE)-1).T
    local_n = counts[v, u].astype(int)
    local_spread = far[v, u] - near[v, u]
    adequate = visibility & (local_n >= MIN_HITS)
    consistent = adequate & (local_spread < MAX_SPREAD_M)
    reference_depth = np.full(len(xy), np.nan)
    offsets = np.arange(-RADIUS, RADIUS + 1)
    for batch in np.array_split(np.flatnonzero(consistent), max(1, int(consistent.sum())//1600)):
        if not len(batch):
            continue
        yy = np.clip(v[batch, None, None] + offsets[None, :, None], 0, SIZE[1]-1)
        xx = np.clip(u[batch, None, None] + offsets[None, None, :], 0, SIZE[0]-1)
        # Outside-raster slots carry no returns. In particular they do not repeat border pixels.
        raw_y = v[batch, None, None] + offsets[None, :, None]
        raw_x = u[batch, None, None] + offsets[None, None, :]
        z = depth[yy, xx].copy()
        z[~((raw_y >= 0) & (raw_y < SIZE[1]) & (raw_x >= 0) & (raw_x < SIZE[0]))] = np.inf
        z = np.sort(z.reshape(len(batch), -1), axis=1)
        count = local_n[batch]
        reference_depth[batch] = (z[np.arange(len(batch)), (count-1)//2] + z[np.arange(len(batch)), count//2])/2
    state = np.full(len(xy), "no_support", dtype="U20")
    state[~visibility] = "outside_cam0"
    state[visibility & (local_n > 0) & ~adequate] = "sparse"
    state[adequate & ~consistent] = "occlusion_candidate"
    state[consistent] = "ok"
    return {"xyz": xyz, "world": world, "pixels": pixels, "local_hits": local_n,
            "spread_m": local_spread, "reference_z_m": reference_depth, "state": state,
            "signed_stereo_minus_lidar_m": stereo_cam[:, 2] - reference_depth}


def load_window(capture, name, replay):
    path = capture / name
    with np.load(replay / name / "measurements.npz") as values:
        model = Trajectories(values)
    calibration = json.loads((path / "calibration.json").read_text())
    k = np.array(calibration["K_cam0"])
    body_from_camera = np.array(calibration["T_body_from_cam0"])
    stereo_stats = json.loads((path / "stereo_metrics.json").read_text())
    cloud = np.load(path / "deskewed.npz")
    times, world, single_pose = (cloud[key] for key in ("t_ns", "xyz_world", "xyz_world_single_pose"))
    for row in csv_rows(path / "frame_binding.csv"):
        i, t = int(row["pair"]), int(row["left_device_ns"])
        stereo = np.load(path / "frames" / f"{i:02d}.npz")
        xyz = stereo["xyz_cam0"]
        uv, in_frame = xy_slots(xyz, k)
        ids = np.flatnonzero((xyz[:, 2] >= .5) & (xyz[:, 2] < 6))
        # Retain one front stereo sample per cam0 pixel, and each out-of-view sample separately.
        eligible = ids[in_frame[ids]]
        pixel_id = uv[eligible, 1] * SIZE[0] + uv[eligible, 0]
        order = np.lexsort((xyz[eligible, 2], pixel_id))
        _, first = np.unique(pixel_id[order], return_index=True)
        ids = np.sort(np.r_[eligible[order[first]], ids[~in_frame[ids]]])
        xyz, uv, in_frame = xyz[ids], uv[ids], in_frame[ids]
        fit_pixel = (uv[:, 0] >= .3*SIZE[0]) & (uv[:, 0] < .7*SIZE[0])
        metric_bit = (xyz[:, 2] >= 3).astype(int) * 2
        # Outside rows have no cam0 pixel group. Keep them as their own denominator.
        group = (int(i >= 30)*4 + metric_bit + (~fit_pixel).astype(int)).astype(int)
        group[~in_frame] = -1
        lo, hi = np.searchsorted(times, [t-POINT_HALF_WINDOW_NS, t+POINT_HALF_WINDOW_NS], side="left")
        yield {
            "name": name, "pair": i, "time": t, "model": model, "k": k, "cam0_body": body_from_camera,
            "stereo": xyz, "in_frame": in_frame, "uv": uv, "groups": group, "world": world[lo:hi],
            "single_pose": single_pose[lo:hi], "angle": stereo["angle_deg"][ids],
            "disparity": stereo["disparity_px"][ids], "lr_error": stereo["lr_error_px"][ids],
            "image": path / "frames" / f"{i:02d}_cam0.jpg",
            "stereo_image": path / "frames" / f"{i:02d}_stereo.jpg",
            "stereo_stats": stereo_stats[str(i)], "row": row,
        }


def extract_planes(frame, z):
    eligible = np.flatnonzero((frame["groups"] == 0) & (z["state"] == "ok"))
    if not len(eligible):
        return None, 0
    # One candidate per 12-by-12 block limits duplicates along a single image feature.
    _, a = np.unique(frame["uv"][eligible]//12, axis=0, return_index=True)
    eligible = eligible[a]
    k = cKDTree(z["pixels"])
    neighborhoods = k.query_ball_point(frame["uv"][eligible], RADIUS, p=np.inf)
    camera, means, normals = [], [], []
    for idx, samples in zip(eligible, neighborhoods):
        if len(samples) < 5:
            continue
        world = z["world"][samples]
        center = world.mean(axis=0).astype("f8")
        zero = world - center
        values, axes = np.linalg.eigh(zero.T @ zero / len(zero))
        if values[1] < 1e-6 or values[0] > .08*values[1]:
            continue
        camera.append(frame["stereo"][idx])
        means.append(center)
        normals.append(axes[:, 0])
    if not camera:
        return None, len(eligible)
    return PlaneSet(frame["name"], frame["pair"], frame["time"], *map(np.array, (camera, means, normals))), len(eligible)


def fit_candidates(datasets, states, out):
    results = {}
    for model_scope in (*WINDOWS, "both"):
        samples = [p for p in datasets if model_scope in ("both", p.window)]
        fit_support = []
        for name in WINDOWS:
            selected = [p for p in samples if p.window == name]
            if not selected:
                continue
            by_frame = np.array([len(p.stereo_cam) for p in selected])
            samples_cam = np.concatenate([p.stereo_cam for p in selected])
            means = np.concatenate([p.means_world for p in selected])
            normal = np.concatenate([p.normals_world for p in selected])
            t = np.array([p.t_ns for p in selected], dtype="i8")
            model, body = states[name]
            weight = np.repeat(np.sqrt(np.median(by_frame)/by_frame), by_frame)
            fit_support.append((model, body, t, by_frame, samples_cam, means, normal, weight))

        def residual(x, weight=True):
            errors = []
            for model, body, t, by_frame, samples_cam, means, normal, w in fit_support:
                r, p = pose(model, body, t, x)
                r = np.repeat(r, by_frame, axis=0)
                world = np.einsum("nij,nj->ni", r, samples_cam) + np.repeat(p, by_frame, axis=0)
                error = np.sum((world-means)*normal, axis=1)
                errors.append(error * w if weight else error)
            return np.concatenate(errors)

        base = np.zeros(7)
        fits = {}
        for name, active in (("time", [6]), ("space", list(range(6))), ("joint", list(range(7)))):
            axes = np.array(active, dtype=int)

            def obj(opt):
                x = base.copy()
                x[axes] = opt
                return residual(x)

            optimized = []
            for dt in ((-.025, 0., .025) if 6 in active else (0.,)):
                start = base.copy()
                start[6] = dt / FIT_UNITS[6]
                fit = least_squares(obj, start[axes], bounds=(-FIT_BOUNDS[axes], FIT_BOUNDS[axes]),
                                   loss="soft_l1", f_scale=.035, diff_step=1.e-4, max_nfev=80)
                solved = base.copy()
                solved[axes] = fit.x
                optimized.append({
                    "active": active, "start_dt_s": dt, "x_scaled": solved.tolist(),
                    "rotvec_deg": solved[:3].tolist(), "camera_delta_m": (solved[3:6]*FIT_UNITS[3:6]).tolist(),
                    "delta_time_s": float(solved[6]*FIT_UNITS[6]), "cost": float(fit.cost),
                    "fit_plane_abs_residual_m_P50_P95": pct(abs(residual(solved, weight=False))),
                    "nfev": fit.nfev, "converged": bool(fit.success),
                    "jac_singular_values": np.linalg.svd(fit.jac, compute_uv=False).tolist(),
                    "axes_near_bound": axes[abs(abs(fit.x) - FIT_BOUNDS[axes]) < .02].tolist(),
                })
            fits[name] = {"all_starts": optimized, "selected": min(optimized, key=lambda s: s["cost"])}
        results[model_scope] = {
            "fit_windows_pairs_and_points": [[p.window, p.pair, len(p.stereo_cam)] for p in samples],
            "fit_plane_points": sum(len(p.stereo_cam) for p in samples),
            "fit_frames": len(samples), "vendor_plane_abs_residual_m_P50_P95": pct(abs(residual(base, weight=False))),
            "candidates": fits,
        }
    write_json(out / "train_fit.json", results)
    return results


def arm_states(fit, window):
    for name in ("vendor_deskew", "vendor_scan_end"):
        yield name, np.zeros(7), name == "vendor_scan_end"
    other = "low" if window == "high" else "high"
    for tag, key, types in (("local", window, ("time", "space", "joint")),
                            ("transfer", other, ("joint",)), ("pooled", "both", ("joint",))):
        for model_type in types:
            model = fit[key]["candidates"][model_type]["selected"]
            yield f"{tag}_{model_type}", np.array(model["x_scaled"]), False


def status_summary(z, subset, eligible=None):
    if eligible is None:
        eligible = np.ones(len(subset), dtype=bool)
    state = z["state"][subset & eligible]
    good = z["signed_stereo_minus_lidar_m"][subset & eligible & (z["state"] == "ok")]
    return {
        "stereo_candidates": int(len(state)), "valid_depth": len(good),
        "no_pose": int(np.count_nonzero(state == "no_pose")),
        "outside_cam0": int(np.count_nonzero(state == "outside_cam0")),
        "no_lidar_support": int(np.count_nonzero(state == "no_support")),
        "sparse_lidar_support": int(np.count_nonzero(state == "sparse")),
        "occlusion_candidates": int(np.count_nonzero(state == "occlusion_candidate")),
        "abs_z_m_P50_P95": pct(abs(good)),
        "signed_z_m_median": float(np.median(good)) if len(good) else None,
    }


def draw_points(gray, uv, points, valid, depth):
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if len(points):
        colors = cv2.applyColorMap(np.rint(np.clip((depth-.5)/5.5, 0, 1)*255).astype("u1"), cv2.COLORMAP_TURBO)
        for (u, v), color in zip(uv[valid], colors[valid, 0]):
            cv2.circle(img, (u, v), 2, tuple(map(int, color)), -1, cv2.LINE_AA)
    return img


def header(image, text):
    canvas = cv2.copyMakeBorder(image, 26, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24,24,24))
    cv2.putText(canvas, text, (9,18), cv2.FONT_HERSHEY_SIMPLEX, .52, (240,240,240), 1, cv2.LINE_AA)
    return canvas


def products(path, frame, score_vendor):
    # The nearest physical cam0 image is displayed at its actual Header time.
    # Both sets are moved to it using the same fixed replay for the illustration only.
    t, cam0_t = frame["time"], int(frame["row"]["cam0_device_ns"])
    model, body, k = frame["model"], frame["cam0_body"], frame["k"]
    if not model.supported(METHOD, np.array([t, cam0_t])).all():
        return
    r, p = pose(model, body, [t, cam0_t], np.zeros(7))
    left_world = frame["stereo"] @ r[0].T + p[0]
    visual = (left_world - p[1]) @ r[1]
    gray = cv2.imread(str(frame["image"]), cv2.IMREAD_GRAYSCALE)
    left_uv, left_ok = xy_slots(visual, k)
    lidar_xyz, _, lidar_uv = front_cloud(frame["world"], k, r[1], p[1])
    camera = header(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
                    f'{frame["name"]} pair {frame["pair"]:02d} | cam0 at actual Header')
    stereo = header(draw_points(gray, left_uv, visual, left_ok, visual[:, 2]), "Left-right triangulation | metric optical Z")
    lidar = header(draw_points(gray, lidar_uv, lidar_xyz, np.ones(len(lidar_xyz), bool), lidar_xyz[:, 2]),
                   "Raw MID-360 first returns | per-point motion compensated")
    metric = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    evidence = np.flatnonzero((score_vendor["state"] == "ok") | (score_vendor["state"] == "occlusion_candidate"))
    signed = score_vendor["signed_stereo_minus_lidar_m"]
    for i in evidence:
        if not left_ok[i]:
            continue
        point = left_uv[i]
        category = score_vendor["state"][i]
        color = (255, 167, 0) if category == "occlusion_candidate" else (58, 200, 92) if abs(signed[i]) <= .1 else (40, 50, 254)
        cv2.circle(metric, tuple(point), 3, color, -1, cv2.LINE_AA)
    metric = header(metric, "Depth pairing | green <=10 cm, red >10 cm, blue depth jump")
    sheet = np.vstack((np.hstack((camera, stereo)), np.hstack((lidar, metric))))
    cv2.imwrite(str(path), sheet)


def unavailable(n):
    return {"xyz": np.empty((0, 3)), "pixels": np.empty((0, 2)), "local_hits": np.zeros(n, dtype=int),
            "spread_m": np.full(n, np.nan), "reference_z_m": np.full(n, np.nan),
            "signed_stereo_minus_lidar_m": np.full(n, np.nan), "state": np.repeat("no_pose", n)}


def summarize(per_arm_arrays):
    points, frames = [], []
    for frame_id, states in per_arm_arrays:
        values = states["signed_stereo_minus_lidar_m"]
        if len(values):
            points.extend(values.tolist())
            frames.append(frame_id)
    return {"points": len(points), "frames": len(frames), "frame_ids": frames,
            "abs_z_m_P50_P95": pct(abs(np.asarray(points))),
            "signed_z_m_median": float(np.median(points)) if len(points) else None}


def write_outputs(capture, out, states, fitted, frames):
    overlays = out / "overlays"
    overlays.mkdir()
    pixel_fields = (
        "window", "pair", "u", "v", "group", "depth_band", "disparity_px", "ray_angle_deg",
        "lr_consistency_px", "stereo_z_m", "arm", "status", "lidar_hits_7x7", "lidar_range_7x7_m",
        "lidar_z_m", "signed_stereo_minus_lidar_m",
    )
    tables, common_tables, all_rows, denoms = defaultdict(list), defaultdict(list), [], defaultdict(list)
    with (out / "pixel_scores.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(pixel_fields)
        for frame in frames:
            name, i, time = frame["name"], frame["pair"], frame["time"]
            n = len(frame["stereo"])
            point_z = frame["stereo"][:, 2]
            bands = np.searchsorted([b[2] for b in BANDS], point_z, side="right")
            arm_result = {}
            for arm, x, one_pose_per_scan in arm_states(fitted, name):
                if frame["row"]["supports_common_pose_shift_grid"] == "True":
                    r, p = pose(*states[name], time, x)
                    z = score(frame["stereo"], frame["uv"], frame["in_frame"],
                              frame["single_pose"] if one_pose_per_scan else frame["world"], frame["k"], r[0], p[0])
                else:
                    z = unavailable(n)
                arm_result[arm] = z
                for j in range(n):
                    group_id = frame["groups"][j]
                    has_uv = group_id >= 0
                    u, v = map(int, frame["uv"][j]) if has_uv else ("", "")
                    lidar_z = z["reference_z_m"][j]
                    signed = z["signed_stereo_minus_lidar_m"][j]
                    spread = z["spread_m"][j]
                    writer.writerow((name, i, u, v, GROUPS[group_id] if has_uv else "outside",
                                     BANDS[bands[j]][0], frame["disparity"][j], frame["angle"][j],
                                     frame["lr_error"][j], point_z[j], arm, z["state"][j], z["local_hits"][j],
                                     spread if np.isfinite(spread) else "", lidar_z if np.isfinite(lidar_z) else "",
                                     signed if np.isfinite(signed) else ""))
                for group_num, group in enumerate((*GROUPS, "outside")):
                    selected = frame["groups"] == (group_num if group != "outside" else -1)
                    key = (name, arm, group)
                    support = status_summary(z, selected)
                    denoms[key].append(support)
                    values = z["signed_stereo_minus_lidar_m"][selected & (z["state"] == "ok")]
                    tables[key].append((i, {"signed_stereo_minus_lidar_m": values}))
                    all_rows.append({
                        "window": name, "pair": i, "arm": arm, "group": group,
                        "pair_pose_supported": frame["row"]["supports_common_pose_shift_grid"],
                        "deskewed_return_points": len(frame["world"]), "zbuffer_pixels": len(z["pixels"]),
                        "stereo_positive_disparity_px": frame["stereo_stats"]["positive_disparity_px"],
                        "stereo_mutual_px": frame["stereo_stats"]["mutual_disparity_px"],
                        "stereo_grid_with_min_angle": frame["stereo_stats"]["mutual_angle_picks"],
                        **support,
                    })
                for band_id, (label, _, _) in enumerate(BANDS):
                    for split in ("all", "time"):
                        subset = (bands == band_id) & frame["in_frame"]
                        if split == "time":
                            subset &= frame["groups"] >= 4
                        key = (name, arm, f"{split}_{label}")
                        denoms[key].append(status_summary(z, subset))
                        values = z["signed_stereo_minus_lidar_m"][subset & (z["state"] == "ok")]
                        tables[key].append((i, {"signed_stereo_minus_lidar_m": values}))
            vendor = arm_result["vendor_deskew"]
            for arm, z in arm_result.items():
                if arm == "vendor_deskew":
                    continue
                joint = (z["state"] == "ok") & (vendor["state"] == "ok")
                for group_num, group in enumerate(GROUPS):
                    keep = joint & (frame["groups"] == group_num)
                    for method, item in (("vendor", vendor), ("arm", z)):
                        values = item["signed_stereo_minus_lidar_m"][keep]
                        common_tables[(name, arm, group, method)].append((i, {"signed_stereo_minus_lidar_m": values}))
            products(overlays / f"{name}_{i:02d}.jpg", frame, vendor)
    write_csv(out / "per_frame.csv", all_rows)
    out_summary = {}
    for (name, arm, group), records in tables.items():
        p = summarize(records)
        total = {}
        for key in ("stereo_candidates", "valid_depth", "outside_cam0", "no_pose", "no_lidar_support",
                    "sparse_lidar_support", "occlusion_candidates"):
            total[key] = sum(r[key] for r in denoms[(name, arm, group)])
        p["denominators"] = total
        p["gate"] = None
        if group in GATES:
            good = p["abs_z_m_P50_P95"]
            p["gate"] = bool(p["frames"] >= 3 and p["points"] >= 30 and good[0] <= .10 and good[1] <= .30)
        out_summary.setdefault(name, {}).setdefault(arm, {})[group] = p
    common = {}
    for (name, arm, group, method), records in common_tables.items():
        common.setdefault(name, {}).setdefault(arm, {}).setdefault(group, {})[method] = summarize(records)
    write_json(out / "geometry.json", out_summary)
    write_json(out / "same_pixel_geometry.json", common)
    validity = {w: {arm: {key: value["gate"] for key, value in groups.items() if key in GATES}
                    for arm, groups in a.items()} for w, a in out_summary.items()}
    write_json(out / "gates.json", validity)
    write_json(out / "score_receipt.json", {
        "capture": str(capture.resolve()),
        "capture_receipts_sha256": {w: sha256(capture / w / "capture_receipt.json") for w in WINDOWS},
        "evidence_inputs_sha256": {f"{w}/{p}": sha256(capture / w / p)
                                     for w in WINDOWS
                                     for p in ("frame_binding.csv", "calibration.json", "deskewed.npz", "stereo_metrics.json")},
        "source_sha256": sha256(Path(__file__).resolve()),
        "windows": list(WINDOWS), "score_camera": "cam0 intrinsics and axes at independent left stereo device Header",
        "nearby_returns_radius_pixels": RADIUS, "minimum_unique_lidar_pixels": MIN_HITS,
        "max_neighborhood_lidar_depth_spread_m_exclusive": MAX_SPREAD_M,
        "distance_bands_camera_z_m": BANDS, "four_acceptance_groups": GATES,
        "train_scope": "pair 0–29 and cam0 central horizontal 30–70% and stereo cam0 Z 0.5–3m",
        "fit_pose_terms": "time added on device clock, local cam0 rotation and translation, scale fixed",
        "fit_bounds": {"time_ms": 40, "rotation_deg_per_component": 3, "translation_m_per_component": .075},
        "fit_objective": "point-to-local-LiDAR-plane; fixed vendor training correspondences; balanced by frame, soft L1",
        "thresholds": {"valid_depth_px": 30, "independent_frames": 3, "abs_z_p50_m": .10, "abs_z_p95_m": .30},
        "scope": "factory-centered stereo proxy and raw LiDAR; optical exposure and cam0 RGB-to-LiDAR binding require independent reference",
    })


def run(capture, out, replay):
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    frames = [frame for name in WINDOWS for frame in load_window(capture, name, replay)]
    states = {f["name"]: (f["model"], f["cam0_body"]) for f in frames}
    samples, ledger = [], []
    for frame in frames:
        if frame["pair"] >= 30:
            continue
        if frame["row"]["supports_common_pose_shift_grid"] == "True":
            r, p = pose(*states[frame["name"]], frame["time"], np.zeros(7))
            z = score(frame["stereo"], frame["uv"], frame["in_frame"], frame["world"], frame["k"], r[0], p[0])
            dataset, candidates = extract_planes(frame, z)
        else:
            dataset, candidates = None, 0
        if dataset:
            samples.append(dataset)
        ledger.append({"window": frame["name"], "pair": frame["pair"],
                       "stereo_train_grid_px": int(np.count_nonzero(frame["groups"] == 0)),
                       "plane_candidate_pixels": candidates, "qualified_planes": len(dataset.stereo_cam) if dataset else 0})
    write_csv(out / "train_manifest.csv", ledger)
    fitted = fit_candidates(samples, states, out)
    write_outputs(capture, out, states, fitted, frames)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--replay", type=Path, default=WINDOW_REPLAY)
    args = p.parse_args()
    run(args.capture, args.out, args.replay)
