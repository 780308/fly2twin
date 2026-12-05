"""Read device and recording clocks from both frozen CAL_DEV windows."""
import argparse
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml



REPO = Path(__file__).resolve().parents[4]
PROJECTS = REPO.parent
DATA = Path("/data/dongxianghong/datasets/s20/s20_core_v0.1")
CAPTURE = DATA / "captures/s20_indoor_floor9_20260729"
PRIOR = PROJECTS / "s20_work/calibration_runs/s20_s3_fastlio_fixed_dev_20260913T041214Z"
PHASE2 = PROJECTS / "fly2twin_work/phase2_20261201"
WINDOWS = {
    "high": ("cal_dev_high_excitation", "high_excitation", "m6_floor9_02"),
    "low": ("cal_dev_low_excitation_stress", "low_excitation_stress", "m6_floor9_low_01"),
}
RAW_TOPICS = {
    "rgb": "/usb_cam/image_raw/compressed",
    "lidar": "/livox/lidar",
    "imu": "/livox/imu",
}
PERCENTILES = (0, 50, 90, 95, 100)
MAX_GAP_NS = 120_000_000
STRIDE = 5


def paths(name):
    window, arm, reference = WINDOWS[name]
    return (CAPTURE / "windows" / window, PRIOR / f"{arm}_B_official_mid360_conditional_prior",
            PHASE2 / reference)


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def save_csv(path, columns, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def json_save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def checksum(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(2**21), b""):
            digest.update(chunk)
    return digest.hexdigest()


def integer_ns(seconds):
    return int(Decimal(seconds) * 10**9)


def stats(values, scale=1):
    return (np.percentile(values, PERCENTILES) / scale).tolist()


def clock_summary(record, header):
    record, header = np.array(record), np.array(header)
    return {
        "count": len(header),
        "header_first_last_ns": header[[0, -1]].tolist(),
        "bag_first_last_ns": record[[0, -1]].tolist(),
        "header_nonincreasing": int(np.sum(np.diff(header) <= 0)),
        "bag_nonincreasing": int(np.sum(np.diff(record) <= 0)),
        "header_step_ms_min_p50_p90_p95_max": stats(np.diff(header), 1e6),
        "bag_step_ms_min_p50_p90_p95_max": stats(np.diff(record), 1e6),
        "bag_minus_header_ns_min_p50_p90_p95_max": stats(record - header),
        "bag_minus_header_drift_last_minus_first_ms": float(((record - header)[-1] - (record - header)[0]) / 1e6),
    }


def brackets(times, sorted_times):
    right = np.searchsorted(sorted_times, times, side="right")
    left = np.clip(right - 1, 0, len(sorted_times) - 1)
    right = np.minimum(right, len(sorted_times) - 1)
    gaps = sorted_times[right] - sorted_times[left]
    ok = (times >= sorted_times[0]) & (times <= sorted_times[-1]) & (gaps <= MAX_GAP_NS)
    return left, right, gaps, ok


def nearest(times, ordered):
    left, right, _, _ = brackets(times, ordered)
    return np.where(abs(ordered[left] - times) <= abs(ordered[right] - times), left, right)


def xyz(v):
    return [v.x, v.y, v.z]


def ingest_raw(raw_bag):
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore
    from read_recording import read_packet, stamp_ns, valid_returns
    store = get_typestore(Stores.ROS1_NOETIC)
    rgb, imu, packets = [], [], []
    point_ns, point_xyz, point_packet = [], [], []
    with Reader(raw_bag) as reader:
        topics = [{k: getattr(c, k) for k in ("topic", "msgtype", "msgcount", "digest")} for c in reader.connections]
        connections = [c for c in reader.connections if c.topic in RAW_TOPICS.values()]
        assert len(connections) == 3
        for conn, record_ns, raw in reader.messages(connections=connections):
            if conn.topic == RAW_TOPICS["lidar"]:
                assert conn.digest == "e4d6829bdfe657cb6c21a746c86b21a6"
                seq, header, timebase, points = read_packet(raw)
                valid, repeated = valid_returns(points)
                idx = len(packets)
                selected = valid[idx % STRIDE::STRIDE]
                first, last = int(points["offset"][0]), int(points["offset"][-1])
                packets.append([idx, seq, record_ns, header, timebase, timebase + first,
                                timebase + last, header + last, len(points), repeated,
                                len(valid), len(selected)])
                point_ns.append(timebase + points["offset"][selected].astype("i8"))
                point_xyz.append(points["xyz"][selected].copy())
                point_packet.append(np.full(len(selected), idx, dtype="i4"))
            else:
                msg = store.deserialize_ros1(raw, conn.msgtype)
                common = [msg.header.seq, record_ns, stamp_ns(msg.header.stamp), msg.header.frame_id]
                if conn.topic == RAW_TOPICS["rgb"]:
                    rgb.append([*common, msg.format])
                else:
                    imu.append([*common, *xyz(msg.angular_velocity), *xyz(msg.linear_acceleration),
                                msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w])
    return (topics, rgb, imu, np.asarray(packets), np.concatenate(point_ns),
            np.concatenate(point_xyz), np.concatenate(point_packet))


def ingest_odometry(path):
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore
    from read_recording import stamp_ns
    store = get_typestore(Stores.ROS1_NOETIC)
    rows = []
    with Reader(path) as reader:
        connections = [c for c in reader.connections if c.topic == "/Odometry"]
        assert len(connections) == 1
        for c, bag, raw in reader.messages(connections=connections):
            msg = store.deserialize_ros1(raw, c.msgtype)
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            assert msg.header.frame_id == "camera_init" and msg.child_frame_id == "body"
            rows.append([msg.header.seq, bag, stamp_ns(msg.header.stamp), msg.header.frame_id,
                         msg.child_frame_id, *xyz(p), q.x, q.y, q.z, q.w])
    return rows


def check_calibration(p2, params, out):
    from extract_rgb import opencv_matrix
    calib = CAPTURE / "metadata/calibration.yaml"
    camera = json.loads((p2 / "visual/camera.json").read_text())
    matrix = opencv_matrix(calib, "camera_matrix", (3, 3))
    dist = opencv_matrix(calib, "distortion_coefficients", (5,))
    K, _ = cv2.getOptimalNewCameraMatrix(matrix, dist, (640, 480), 0., (640, 480))
    vendor = opencv_matrix(calib, "lidar_middlecamera", (4, 4))
    assert np.allclose(K, camera["K_pinhole"], rtol=0, atol=1e-9)
    assert np.array_equal(vendor, camera["vendor_middle_matrix"])
    assert np.array_equal(matrix, camera["K_recorded"]) and np.array_equal(dist, camera["distortion"])
    R = np.asarray(params["mapping"]["extrinsic_R"]).reshape(3, 3)
    t = np.asarray(params["mapping"]["extrinsic_T"])
    assert np.array_equal(R, opencv_matrix(calib, "LIDAR_IMU_R", (3, 3)))
    T_BL = np.eye(4)
    T_BL[:3, :3], T_BL[:3, 3] = R, t
    vendor_rigid = vendor.copy()
    vendor_rigid[:3, :3] = Rotation.from_matrix(vendor[:3, :3]).as_matrix()
    raw_round = float(np.linalg.norm(vendor[:3, :3].T @ vendor[:3, :3] - np.eye(3)))
    baseline = np.linalg.inv(vendor)
    baseline[:3, :3] = Rotation.from_matrix(baseline[:3, :3]).as_matrix()
    extrinsics = {
        "T_imu_from_lidar": T_BL.tolist(),
        "YAML_document_direction_candidate_T_camera_from_lidar_raw": vendor.tolist(),
        "YAML_rotation_orthogonality_frobenius_error": raw_round,
        "YAML_SO3_projection": vendor_rigid.tolist(),
        "T_imu_from_camera_phaseII": (T_BL @ baseline).tolist(),
        "T_imu_from_camera_inverse_hypothesis": (T_BL @ vendor_rigid).tolist(),
        "K_raw": matrix.tolist(), "distortion_brown_conrady": dist.tolist(),
        "K_undistorted": K.tolist(), "image_size": [640, 480],
    }
    json_save(out / "transforms.json", extrinsics)
    return extrinsics


def audit(name, root):
    window, lio, p2 = paths(name)
    out = root / name
    out.mkdir()
    metadata = json.loads((window / "window.json").read_text())
    assert metadata["partition"] == "CAL_DEV"
    raw_bag = window / "raw.bag"
    odom_bag = lio / "records/consumer_topics.bag"
    params = yaml.safe_load((lio / "records/resolved_params.yaml").read_text())
    assert not params["common"]["time_sync_en"] and not params["mapping"]["extrinsic_est_en"]
    assert params["common"]["time_offset_lidar_to_imu"] == 0
    inputs = [window / f for f in ("raw.bag", "window.json", "frame_pose.txt")]
    inputs += [CAPTURE / "metadata" / f for f in ("calibration.yaml", "info.bag", "project_info.json")]
    inputs += [DATA / "manifests/split_manifest.json", PRIOR / "pre_registration.json", odom_bag]
    inputs += [lio / f for f in ("records/resolved_params.yaml", "records/per_frame_stats.csv",
                                "Log/pos_log.txt", "records/runtime.txt")]
    inputs += [p2 / f for f in ("inputs.sha256", "visual/frames.csv", "visual/camera.json",
                               "visual_clock/camera_clock.json", "visual_clock/pair_residuals.csv",
                               "visual_sfm/features.db", "visual_ba/reconstruction_prior.json",
                               "visual_ba/train_only.db", "visual_ba_alignment/heldout.csv",
                               "visual_ba_alignment/binding.json", "recording/rays.npz")]
    inputs += sorted((p2 / "visual_ba/model_prior").glob("*.bin"))
    inputs += sorted((p2 / "visual/images").glob("*.jpg"))
    hashes = {path: checksum(path) for path in inputs}
    assert hashes[raw_bag] == metadata["bag_sha256"]
    assert raw_bag.stat().st_size == metadata["bag_bytes"]
    history = (p2 / "inputs.sha256").read_text().splitlines()
    for provenance_file in (raw_bag, odom_bag, lio / "records/resolved_params.yaml", lio / "Log/pos_log.txt"):
        assert any(line.startswith(hashes[provenance_file] + " ") for line in history)
    (out / "inputs.sha256").write_text("".join(f"{sha}  {path}\n" for path, sha in hashes.items()))

    topics, rgb, imu, packets, pts_ns, pts_xyz, pts_packet = ingest_raw(raw_bag)
    odom = ingest_odometry(odom_bag)
    T = check_calibration(p2, params, out)
    p2_frames = read_csv(p2 / "visual/frames.csv")
    indexes = {int(row["raw_rgb_index"]): row for row in p2_frames}
    assert len(indexes) == 600
    rgb_ns = np.asarray([row[2] for row in rgb], dtype="i8")
    imu_ns = np.asarray([row[2] for row in imu], dtype="i8")
    odom_ns = np.asarray([row[2] for row in odom], dtype="i8")
    pos = np.array([row[5:8] for row in odom])
    quat = np.array([row[8:12] for row in odom])
    assert np.allclose(np.linalg.norm(quat, axis=1), 1, rtol=0, atol=1e-6)
    for clocks in (rgb_ns, imu_ns, odom_ns, *packets[:, [1, 2, 3, 4]].T):
        assert np.all(np.diff(clocks) > 0)
    reference = np.load(p2 / "recording/rays.npz")
    assert np.array_equal(odom_ns, reference["pose_stamp_ns"]) and np.array_equal(pos, reference["lio_xyz"])
    assert np.array_equal(quat, reference["lio_xyzw"])

    lio_log = np.loadtxt(lio / "Log/pos_log.txt")
    assert lio_log.shape == (len(odom), 25) and np.max(abs(lio_log[:, 4:7] - pos)) < 1e-6
    diagnostic = read_csv(lio / "records/per_frame_stats.csv")
    scan_starts = np.array([integer_ns(row["header_time"]) for row in diagnostic])
    assert len(scan_starts) == len(odom_ns)
    packet_of_odom = nearest(scan_starts, packets[:, 3])
    assert len(np.unique(packet_of_odom)) == len(odom)
    assert np.max(abs(packets[packet_of_odom, 3] - scan_starts)) < 1000
    assert np.max(abs((scan_starts - packets[0, 3]) / 1e9 - lio_log[:, 0])) < 1e-6
    odom_for_packet = {packet: stamp for packet, stamp in zip(packet_of_odom, odom_ns)}
    offset_s = float(json.loads((p2 / "visual_clock/camera_clock.json").read_text())["selected_offset_s_from_fit"])
    offset_ns = round(offset_s * 1e9)

    packet_rows = []
    _, _, point_gap, point_ok = brackets(pts_ns, odom_ns)
    good_count = np.bincount(pts_packet[point_ok], minlength=len(packets))
    for row in packets:
        idx = row[0]
        solved_end = odom_for_packet.get(idx)
        packet_rows.append([*row, solved_end,
                            None if solved_end is None else solved_end - row[6], good_count[idx]])
    save_csv(out / "packets.csv", [
        "packet_index", "sequence", "bag_ns", "header_ns", "timebase_ns",
        "first_point_device_ns", "last_point_device_ns", "header_plus_last_offset_ns",
        "raw_points", "repeated_finite", "valid_first_returns", "sampled",
        "lio_scan_end_device_ns", "lio_scan_end_minus_raw_last_ns", "interpolable_sampled",
    ], packet_rows)
    save_csv(out / "odometry.csv", [
        "sequence", "bag_ns", "header_device_ns", "frame", "child_frame",
        "p_x_m", "p_y_m", "p_z_m", "q_x", "q_y", "q_z", "q_w", "raw_packet_index", "raw_packet_header_ns",
    ], [row + [idx, packets[idx, 3]] for row, idx in zip(odom, packet_of_odom)])
    save_csv(out / "imu.csv", [
        "sequence", "bag_ns", "header_device_ns", "frame", "gyro_x", "gyro_y", "gyro_z",
        "acc_x", "acc_y", "acc_z", "orientation_x", "orientation_y", "orientation_z", "orientation_w",
    ], imu)
    imu_values = np.array([row[4:10] for row in imu])
    vendor_ns = np.array([integer_ns(line.split()[0]) for line in
                          (window / "frame_pose.txt").read_text().splitlines()
                          if line.strip() and not line.lstrip().startswith("#")])
    shift_rows, shift_stats = [], {}
    for label, shift in (("header", 0), ("phaseII", offset_ns)):
        times = rgb_ns + shift
        left, right, gaps, ok = brackets(times, odom_ns)
        closest_imu = nearest(times, imu_ns)
        closest_lidar = nearest(times, packets[:, 6])
        for i, (t, lo, hi, gap, good, j, k) in enumerate(zip(
                times, left, right, gaps, ok, closest_imu, closest_lidar)):
            status = ("ok" if good else "before_lio" if t < odom_ns[0]
                      else "after_lio" if t > odom_ns[-1] else "lio_gap_gt_120ms")
            selected = indexes.get(i, {})
            seq, record, header, frame, fmt = rgb[i]
            if selected:
                assert (seq, record, header) == tuple(int(selected[field]) for field in (
                    "sequence", "record_ns", "header_ns"))
            shift_rows.append([i, seq, frame, fmt, record, header, record - header, label,
                               shift, t, odom_ns[lo] if t >= odom_ns[0] else None,
                               odom_ns[hi] if t <= odom_ns[-1] else None,
                               gap if odom_ns[0] <= t <= odom_ns[-1] else None, status,
                               t - imu_ns[j], t - packets[k, 6], selected.get("image"),
                               selected.get("clock_fit"), selected.get("spatial_fit")])
        shift_stats[label] = {
            "offset_ns": shift, "supported": int(ok.sum()), "excluded": int((~ok).sum()),
            "before_lio": int(np.sum(times < odom_ns[0])), "after_lio": int(np.sum(times > odom_ns[-1])),
            "bracket_ms_min_p50_p90_p95_max": stats(gaps[ok], 1e6),
            "nearest_imu_absolute_ms_min_p50_p90_p95_max": stats(abs(times - imu_ns[closest_imu]), 1e6),
            "nearest_lidar_last_absolute_ms_min_p50_p90_p95_max": stats(abs(times - packets[closest_lidar, 6]), 1e6),
        }
    save_csv(out / "rgb_timing.csv", [
        "raw_index", "sequence", "frame", "format", "bag_ns", "header_device_ns",
        "bag_minus_header_ns", "clock_policy", "added_offset_ns", "query_device_ns",
        "left_odom_ns", "right_odom_ns", "bracket_ns", "status", "query_minus_nearest_imu_ns",
        "query_minus_nearest_lidar_last_ns", "selected_image", "phaseII_clock_fit", "phaseII_spatial_fit",
    ], shift_rows)

    summary = {
        "window": window.name, "partition": metadata["partition"], "candidate": metadata["candidate_id"],
        "bag_sha256": hashes[raw_bag], "bag_bytes": raw_bag.stat().st_size,
        "records": {"rgb": clock_summary([r[1] for r in rgb], rgb_ns),
                    "lidar": clock_summary(packets[:, 2], packets[:, 3]),
                    "imu": clock_summary([r[1] for r in imu], imu_ns),
                    "lio": clock_summary([r[1] for r in odom], odom_ns)},
        "frame_ids": {"rgb": sorted({r[3] for r in rgb}), "imu": sorted({r[3] for r in imu})},
        "raw_bag_topics": topics,
        "raw_lidar": {
            "timebase_minus_header_ns_min_p50_p90_p95_max": stats(packets[:, 4] - packets[:, 3]),
            "last_minus_first_ms_min_p50_p90_p95_max": stats(packets[:, 6] - packets[:, 5], 1e6),
            "last_point_to_associated_odom_ms_min_p50_p90_p95_max": stats(
                (odom_ns - packets[packet_of_odom, 6]), 1e6),
            "matched_lio_beg_minus_raw_header_abs_ns_max": int(max(abs(packets[packet_of_odom, 3] - scan_starts))),
            "packets_without_lio_output": np.setdiff1d(packets[:, 0], packet_of_odom).tolist(),
            "raw": int(packets[:, 8].sum()), "valid_returns": int(packets[:, 10].sum()),
            "sampled": len(pts_ns), "interpolable": int(point_ok.sum()),
            "out_of_lio_time": int(np.sum((pts_ns < odom_ns[0]) | (pts_ns > odom_ns[-1]))),
            "in_range_gap_excluded": int(np.sum(point_gap > MAX_GAP_NS)),
        },
        "raw_imu_acc_norm_min_p50_p90_p95_max": stats(np.linalg.norm(imu_values[:, 3:], axis=1)),
        "raw_imu_gyro_norm_rad_per_s_min_p50_p90_p95_max": stats(np.linalg.norm(imu_values[:, :3], axis=1)),
        "raw_imu_zero_orientation_count": int(np.sum(np.all(np.array([row[-4:] for row in imu]) == 0, axis=1))),
        "vendor_trajectory": {
            "count": len(vendor_ns), "vendor_ns_first_last": vendor_ns[[0, -1]].tolist(),
            "nearest_bag_rgb_abs_ms_min_p50_p90_p95_max": stats(
                abs(vendor_ns - np.array([row[1] for row in rgb])[nearest(vendor_ns, np.array([row[1] for row in rgb]))]), 1e6),
            "vendor_first_minus_rgb_header_first_ns": int(vendor_ns[0] - rgb_ns[0]),
            "matches_a_physical_exposure_timestamp": "UNKNOWN",
        },
        "rgb_lio_queries": shift_stats,
        "intrinsics_check_pass": True,
        "raw_lio_params": params["common"],
    }
    json_save(out / "clock_summary.json", summary)
    np.savez(out / "measurements.npz", pose_ns=odom_ns, pos=pos, quat=quat, imu_ns=imu_ns,
             imu=imu_values, gyro_bias=lio_log[:, 16:19], accel_bias=lio_log[:, 19:22],
             gravity=lio_log[:, 22:25], vel=lio_log[:, 10:13], lidar_ns=pts_ns[point_ok],
             lidar_xyz=pts_xyz[point_ok], lidar_packet=pts_packet[point_ok],
             lidar_first_ns=packets[:, 5], lidar_last_ns=packets[:, 6], rgb_ns=rgb_ns,
             T_imu_from_lidar=T["T_imu_from_lidar"])
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("window", choices=WINDOWS)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    audit(args.window, args.out)
