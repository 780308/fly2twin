"""Audit local real RGB-D candidates using existing calibrations and the full public TUM time series."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from scripts.phase9.t3.freeze_holdout import index, poses


REPO = Path(__file__).resolve().parents[2]
LOW_BAND_M = (.13, .23)
LOW_SCREEN_M = .5
POSE_GAP_S = .04


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def csv_records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def pose_times(mocap_times, timestamps):
    right = np.clip(np.searchsorted(mocap_times, timestamps), 1, len(mocap_times) - 1)
    gap = mocap_times[right] - mocap_times[right - 1]
    valid = (mocap_times[0] <= timestamps) & (timestamps <= mocap_times[-1]) & (gap <= POSE_GAP_S)
    return valid, gap


def one_to_one(rgb_t, depth_t, limit_s):
    candidates = []
    for i, t in enumerate(rgb_t):
        lo = np.searchsorted(depth_t, t - limit_s)
        hi = np.searchsorted(depth_t, t + limit_s, side="right")
        candidates.extend((abs(t - depth_t[j]), i, j) for j in range(lo, hi))
    used_rgb, used_depth = set(), set()
    matches = []
    for _, i, j in sorted(candidates):
        if i not in used_rgb and j not in used_depth:
            used_rgb.add(i)
            used_depth.add(j)
            matches.append((i, j))
    return np.array(sorted(matches), dtype=np.int64).reshape(-1, 2)


def height_summary(z):
    lo, hi = LOW_BAND_M
    return {
        "count": len(z), "min_p05_median_p95_max_m": np.quantile(z, [0, .05, .5, .95, 1]).tolist(),
        "count_in_0_18_m_band": int(((z >= lo) & (z <= hi)).sum()),
        "count_at_or_below_0_5_m": int((z <= LOW_SCREEN_M).sum()),
        "count_at_or_below_0_8_m": int((z <= .8).sum()),
    }


def confirm_transform(gt, survey, frames, world):
    deltas = {}
    for sensor in ("rgb", "depth"):
        timestamps = np.array([float(r[f"{sensor}_s"]) for r in frames])
        rebuilt = poses(gt, timestamps, world)
        previous = survey[f"{sensor}_c2w"]
        np.testing.assert_allclose(rebuilt, previous, atol=1e-9, rtol=0)
        deltas[sensor] = float(abs(rebuilt - previous).max())
    return deltas


def capture_audit(source, survey, time_limit_s, details, label):
    index_inputs = {n: source / n for n in ("rgb.txt", "depth.txt", "groundtruth.txt")}
    gt = np.loadtxt(index_inputs["groundtruth.txt"])
    gt_time = gt[:, 0]
    if (gt.shape[1] != 8 or not np.isfinite(gt).all() or np.any(np.diff(gt_time) <= 0)
            or not np.allclose(np.linalg.norm(gt[:, 4:], axis=1), 1., atol=1e-3)):
        raise ValueError(f"{label}: invalid TUM timestamps or quaternions")
    rgb_t, color = index(source, "rgb.txt")
    depth_t, depth = index(source, "depth.txt")
    for family, names in (("rgb", color), ("depth", depth)):
        for name in names:
            item = Path(name)
            if item.parts != (family, item.name) or not (source / item).is_file():
                raise ValueError(f"{label}: missing indexed {family} file")
    with np.load(survey / "survey.npz", allow_pickle=False) as pack:
        world = pack["T_world_from_mocap"]
        history = csv_records(survey / "frames.csv")
        delta = confirm_transform(gt, pack, history, world)
    if label == "fr1":
        stated = read(survey / "survey.json")["floor"]["mocap_to_z_up_floor"]
    else:
        stated = read(survey / "world.json")["world_from_global"]
    np.testing.assert_allclose(world, stated, atol=1e-12, rtol=0)
    gt_height = gt[:, 1:4] @ world[2, :3] + world[2, 3]
    rgb_pose, rgb_gap = pose_times(gt_time, rgb_t)
    depth_pose, depth_gap = pose_times(gt_time, depth_t)
    rgb_height = np.interp(rgb_t, gt_time, gt_height)
    depth_height = np.interp(depth_t, gt_time, gt_height)
    matched = one_to_one(rgb_t, depth_t, time_limit_s)
    i, j = matched.T
    accepted = rgb_pose[i] & depth_pose[j]
    ir, iz = i[accepted], j[accepted]
    low = ((rgb_height[ir] >= LOW_BAND_M[0]) & (rgb_height[ir] <= LOW_BAND_M[1])
           & (depth_height[iz] >= LOW_BAND_M[0]) & (depth_height[iz] <= LOW_BAND_M[1]))
    tall = (rgb_height[ir] <= LOW_SCREEN_M) & (depth_height[iz] <= LOW_SCREEN_M)
    if details is not None:
        with (details / f"{label}_pairs.csv").open("x", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(["rgb_index", "depth_index", "rgb_seconds", "depth_seconds",
                          "rgb_height_m", "depth_height_m", "skew_ms", "pose_gap_ms", "accepted"])
            for ri, zi, ok in zip(i, j, accepted, strict=True):
                out.writerow([int(ri), int(zi), rgb_t[ri], depth_t[zi], rgb_height[ri] if rgb_pose[ri] else "",
                              depth_height[zi] if depth_pose[zi] else "", abs(rgb_t[ri]-depth_t[zi])*1000,
                              max(rgb_gap[ri], depth_gap[zi])*1000, int(ok)])
        np.savetxt(details / f"{label}_mocap_height.csv", np.column_stack((gt_time, gt_height)), delimiter=",",
                   header="timestamp_seconds,camera_height_m", comments="", fmt="%.9f")
    return {
        "source": source.name,
        "input_sha256": {n: sha(p) for n, p in index_inputs.items()} | {
            "historical_survey.npz": sha(survey / "survey.npz"),
            "historical_frames.csv": sha(survey / "frames.csv"),
        },
        "historical_pose_rows_verified_per_sensor": len(history),
        "historical_pose_matrix_max_abs_delta": delta, "world_from_tum_mocap": world.tolist(),
        "mocap_span_s": float(gt_time[-1] - gt_time[0]), "mocap_heights": height_summary(gt_height),
        "rgb_frame_count": len(rgb_t), "depth_frame_count": len(depth_t),
        "rgb_height_at_eligible_pose": height_summary(rgb_height[rgb_pose]),
        "depth_height_at_eligible_pose": height_summary(depth_height[depth_pose]),
        "max_rgb_depth_skew_allowed_s": time_limit_s,
        "timestamp_matched_pairs_before_pose_gate": len(matched),
        "pairs_without_pose_support": int((~accepted).sum()), "matched_rgbd_pairs": int(accepted.sum()),
        "matched_skew_ms_p50_p95_max": np.quantile(abs(rgb_t[ir] - depth_t[iz]) * 1000, [.5, .95, 1]).tolist(),
        "matched_rgb_heights": height_summary(rgb_height[ir]),
        "matched_depth_heights": height_summary(depth_height[iz]),
        "matched_rgbd_count_both_in_0_18_m_band": int(low.sum()),
        "matched_rgbd_count_both_at_or_below_0_5_m": int(tall.sum()),
    }


def historical_candidates(work):
    floor9 = REPO / "study/phase9/2026-12-11/supplement/floor9"
    left_right = [read(floor9 / f"receipts/{label}_capture.json") for label in ("high", "low")]
    gates = read(floor9 / "receipts/gates.json")
    default_gates = [gates[label]["vendor_deskew"] for label in ("high", "low")]
    clock = work / "phase2_20261201/m6_inventory_01/rgb_pose_checked.json"
    clock_source = read(clock)
    outdoor = REPO / "study/phase6/2026-12-08/P3_outdoor1_readiness"
    topics = csv_records(outdoor / "outdoor1_sensor_identity.csv")
    previous = work / "phase13_real2sim"
    return {
        "S20_floor9": {
            "same_room_as_fr1_fr3": False, "source": str(floor9.relative_to(REPO) / "results.md"),
            "stereo_pairs_per_capture": [r["pair_and_trigger_sequences"] for r in left_right],
            "camera_pairs_with_continuous_pose_support": [r["common_pose_safe_pairs"] for r in left_right],
            "stereo_exposure_midpoint_known": [r["stereo_exposure_midpoint_known"] for r in left_right],
            "vendor_depth_alignment_holdout_gates_passed": [sum(g.values()) for g in default_gates],
            "vendor_depth_alignment_holdout_gates_total": [len(g) for g in default_gates],
            "earlier_cam0_header_inside_vendor_pose_range": clock_source["header"]["inside"],
            "earlier_cam0_vendor_timestamps": clock_source["rgb"],
            "earlier_record_clock_inside_vendor_pose_range": clock_source["bag_record"]["inside"],
            "timing_evidence_scope": "Separate historical time-domain test; later device clock reprocessing is reported above.",
            "depth_source": "Stereo-derived depths and independent sparse LiDAR comparison in the common view.",
        },
        "S20_outdoor1": {
            "same_room_as_fr1_fr3": False, "source": str(outdoor.relative_to(REPO) / "outdoor1_calibration_status.md"),
            "audited_window_count": len({r["window"] for r in topics}),
            "topics": sorted({r["topic"] for r in topics}),
            "depth_source": "LiDAR returns and calibrated camera projection candidates; no published registered RGB-D stream in audited windows.",
        },
        "TUM_robot_record_lead": {
            "receipt": str((previous / "ops/preflight_001/rgbd_dataset_freiburg2_pioneer_360.tgz.headers").relative_to(work)),
            "index_scope": "Local searched work and project catalogs expose only the prior transfer header for this filename.",
            "same_room_as_fr1_fr3_verified": False,
        },
        "prior_low_wheel_camera_images": {
            "renderer": "Offline rendering driven by simulated PhysX trajectories",
            "source": "study/phase13/physical/exploration.md",
        },
        "Habitat_scene64": {
            "renderer": "CPU render of supplied scene model at simulator-held poses",
            "source": "study/phase13/habitat/STATUS.md",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=REPO.parent / "fly2twin_work",
                        help="Existing historical workspace containing phases II and XIII")
    parser.add_argument("--out", type=Path, required=True, help="New directory for the local-only audit")
    args = parser.parse_args()
    work = args.work.resolve(strict=True)
    ref = work / "phase13_real2sim"
    args.out.mkdir(parents=True, exist_ok=False)
    fr1 = work / "phase2_20261201/m6_public_rgbd_01/input/rgbd_dataset_freiburg1_room"
    fr3 = ref / "fr3/input_001/raw/rgbd_dataset_freiburg3_long_office_household"
    captures = {
        "fr1": capture_audit(fr1, ref / "fr1/run_002/survey", .025, args.out, "fr1"),
        "fr3": capture_audit(fr3, ref / "fr3/run_001/survey", .02, args.out, "fr3"),
    }
    status = "BLOCKED_MISSING_INDEPENDENT_LOW_RGBD"
    if any(si["matched_rgbd_count_both_at_or_below_0_5_m"] for si in captures.values()):
        status = "REVIEW_LOW_HEIGHT_CANDIDATES"
    response = {
        "schema_version": 1, "status": status,
        "scope": "Read-only local Phase II/VI/IX/XIII records and complete public TUM trajectories.",
        "method": "All published samples. One-to-one greedy timestamp pairing before applying the pose gate.",
        "height_screen_m": LOW_SCREEN_M, "target_0_18_m_band_m": list(LOW_BAND_M),
        "pose_gap_limit_s": POSE_GAP_S, "poses": captures, "historical_candidates": historical_candidates(work),
        "next_capture": {
            "scene": "One static room. Lock distinct build and query routes, with separate contiguous development and confirmation segments.",
            "sampling": "Fixed optical model at ~1.40 m and ~0.18 m for paired build observations. Use independent low queries and metres-calibrated poses.",
            "sensor": "Record RGB and registered depth with verified common exposure timing and synchronous independent pose; retain extrinsics and low-range validity.",
            "coverage": "Prioritize measured returns below 0.5 m and independent low query routes with at least 40 poses per segment group.",
        },
    }
    (args.out / "real.json").write_text(json.dumps(response, indent=2, allow_nan=False) + "\n")
    for name, run in captures.items():
        print(f"{name} {run['matched_rgbd_pairs']} RGB-D pairs, "
              f"{run['matched_rgbd_count_both_at_or_below_0_5_m']} at/below 0.50 m")
    print(status)


if __name__ == "__main__":
    main()
