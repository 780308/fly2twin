"""Compare image-only relative camera motion with held-out LiDAR/IMU orientation changes."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def estimate_pairs(image_dir, rows, matrix):
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    detector = cv2.SIFT_create(nfeatures=1400, contrastThreshold=0.018)
    features = []
    for row in rows:
        image = cv2.imread(str(image_dir / row["image"]), cv2.IMREAD_GRAYSCALE)
        points, desc = detector.detectAndCompute(image, None)
        xy = np.array([p.pt for p in points], np.float32)
        if desc is not None:
            desc = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1e-12))
        features.append((xy, desc))
    cases = []
    for left in range(3, len(rows) - 8, 3):
        for spacing in (2, 4, 7):
            right = left + spacing
            if left < 420 <= right:
                continue
            points_a, a = features[left]
            points_b, b = features[right]
            if a is None or b is None or min(len(a), len(b)) < 28:
                continue
            matches = matcher.knnMatch(a, b, k=2)
            reverse = matcher.knnMatch(b, a, k=2)
            reverse_map = {i: m.trainIdx for i, candidates in enumerate(reverse)
                           if len(candidates) == 2 for m, n in [candidates] if m.distance < .78 * n.distance}
            pairs = [(m.queryIdx, m.trainIdx) for candidates in matches if len(candidates) == 2
                     for m, n in [candidates] if m.distance < .78 * n.distance and
                     reverse_map.get(m.trainIdx) == m.queryIdx]
            if len(pairs) < 28:
                continue
            ids_a, ids_b = np.asarray(pairs).T
            xy_a, xy_b = points_a[ids_a], points_b[ids_b]
            E, mask = cv2.findEssentialMat(xy_a, xy_b, matrix, method=cv2.USAC_MAGSAC,
                                           prob=.999, threshold=.9)
            if E is None or E.shape != (3, 3) or int(mask.sum()) < 22:
                continue
            _, attitude, direction, pose_mask = cv2.recoverPose(E, xy_a, xy_b, matrix, mask=mask.copy())
            recovered = int(pose_mask.sum())
            if recovered < 20 or recovered < .35 * int(mask.sum()):
                continue
            grid = np.unique(np.floor(xy_a[pose_mask.ravel() > 0] / 80).astype(int), axis=0)
            if len(grid) < 6:
                continue
            axis_angle = Rotation.from_matrix(attitude).as_rotvec()
            if not 2 < np.degrees(np.linalg.norm(axis_angle)) < 55:
                continue
            cases.append((left, right, attitude, direction.ravel(), len(pairs), int(mask.sum()), recovered, len(grid)))
    return cases


def benchmark(cases, rows, ray_path, camera_json):
    data = np.load(ray_path)
    epoch = data["pose_stamp_ns"][0]
    pose_times = (data["pose_stamp_ns"] - epoch) / 1e9
    rotations = Slerp(pose_times, Rotation.from_quat(data["lio_xyzw"]))
    time_raw = np.array([int(row["header_ns"]) for row in rows], dtype=np.int64)
    time_s = (time_raw - epoch) / 1e9
    original_extrinsic = np.array(camera_json["vendor_middle_matrix"])
    lidar_to_imu = data["lidar_R_to_imu"]
    c_to_b = {
        "vendor_as_T_camera_from_lidar": lidar_to_imu @ Rotation.from_matrix(original_extrinsic[:3, :3]).as_matrix().T,
        "vendor_as_T_lidar_from_camera": lidar_to_imu @ Rotation.from_matrix(original_extrinsic[:3, :3]).as_matrix(),
    }
    offsets = np.round(np.arange(-.30, .30001, .005), 6)
    ids = np.asarray([(row[0], row[1]) for row in cases])
    measured = Rotation.from_matrix(np.asarray([pair[2] for pair in cases]))
    a, b = time_s[ids].T
    use = (a + offsets[0] >= pose_times[0]) & (b + offsets[-1] <= pose_times[-1])
    a, b, measured, ids = a[use], b[use], measured[use], ids[use]
    cases = [case for case, accepted in zip(cases, use) if accepted]
    fits = ids[:, 1] < 420
    blocks = ids[:, 1] // 120
    list_rows, select = [], []
    for label, basis in c_to_b.items():
        stack = []
        for offset in offsets:
            pose_a = rotations(a + offset).as_matrix() @ basis
            pose_b = rotations(b + offset).as_matrix() @ basis
            candidate_rel = Rotation.from_matrix(pose_b.transpose(0, 2, 1) @ pose_a)
            error_deg = np.degrees((measured.inv() * candidate_rel).magnitude())
            stack.append(error_deg)
            list_rows.append(dict(direction=label, offset_s=offset, fit_median_deg=float(np.median(error_deg[fits])),
                                  holdout_median_deg=float(np.median(error_deg[~fits])),
                                  fit_p90_deg=float(np.percentile(error_deg[fits], 90)),
                                  holdout_p90_deg=float(np.percentile(error_deg[~fits], 90))))
        errors = np.asarray(stack)
        fit_angle = np.median(errors[:, fits], axis=1)
        k = int(np.argmin(fit_angle))
        band = offsets[fit_angle <= fit_angle[k] + .20]
        # Report each non-overlapping temporal block independently. Keep its table
        # out of the fit and report its minimum as a clock stability diagnostic.
        independent = [
            {"block": int(block), "pairs": int((blocks == block).sum()),
             "best_offset_s": float(offsets[np.argmin(np.median(errors[:, blocks == block], axis=1))]),
             "fit_selected_p50_p90_deg": np.percentile(errors[k, blocks == block], [50, 90]).tolist()}
            for block in np.unique(blocks)
        ]
        select.append({**list_rows[-len(offsets) + k], "within_0_20deg_fit_optimum_s": [float(band[0]), float(band[-1])],
                       "block_optima": independent, "errors": errors[k]})
    choice = min(select, key=lambda row: row["fit_median_deg"])
    rival = max(select, key=lambda row: row["fit_median_deg"])
    width = np.ptp(choice["within_0_20deg_fit_optimum_s"])
    block_span = np.ptp([row["best_offset_s"] for row in choice["block_optima"] if row["pairs"] >= 8])
    gates = {
        "fit_ge_100_holdout_ge_35": bool(fits.sum() >= 100 and (~fits).sum() >= 35),
        "fit_preferred_direction_improves_ge_20pct": bool(choice["fit_median_deg"] <= .80 * rival["fit_median_deg"]),
        "heldout_median_le_2_5deg_p90_le_8deg": bool(choice["holdout_median_deg"] <= 2.5 and choice["holdout_p90_deg"] <= 8),
        "near_optimal_clock_width_le_20ms": bool(width <= .02001),
        "clock_block_span_le_30ms": bool(block_span <= .03001),
    }
    return cases, fits, list_rows, select, choice, gates


def run(visual, rays, out):
    out.mkdir(exist_ok=False, parents=True)
    cv2.setNumThreads(4)
    cv2.setRNGSeed(42)
    with (visual / "frames.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    camera = json.loads((visual / "camera.json").read_text())
    cases = estimate_pairs(visual / "images", rows, np.array(camera["K_pinhole"]))
    cases, fits, scan, choices, choice, gates = benchmark(cases, rows, rays, camera)
    with (out / "clock_costs.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=scan[0].keys())
        writer.writeheader()
        writer.writerows(scan)
    with (out / "pair_residuals.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(["start_sample", "end_sample", "mutual_matches", "essential_inliers",
                         "cheirality_inliers", "occupied_image_bins", "fit", "error_deg_chosen"])
        writer.writerows([a, b, n, e, ch, grid, f, v] for
                         (a, b, _, _, n, e, ch, grid), f, v in zip(cases, fits, choice["errors"]))
    report = {
        "fit_pairs": int(fits.sum()), "holdout_pairs": int((~fits).sum()),
        "gate": gates, "rotational_diagnostic": "PASS" if all(gates.values()) else "FAILED",
        "selected_direction_from_fit": str(choice["direction"]), "selected_offset_s_from_fit": float(choice["offset_s"]),
        "candidates": [{k: v for k, v in result.items() if k != "errors"} for result in choices],
        "warning": "Image-only rotations test timestamp/extrinsic rotation compatibility. Translation and projected LiDAR geometry require their own checks.",
    }
    (out / "camera_clock.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("visual", type=Path)
    parser.add_argument("rays", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.visual, args.rays, args.out)
