"""Recover frozen CAL_DEV stereo and deskew original MID-360 samples on CPU."""

import argparse
from bisect import bisect_left
import csv
from functools import lru_cache
import hashlib
import importlib.util
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_types_from_msg, get_typestore
import scipy
from scipy.spatial.transform import Rotation
import yaml

from common import CAPTURES, PHASE9, PREP, REPO, pct, sha256, stamp, write_csv, write_json

sys.path.insert(0, str(REPO / "study/phase3/2026-12-05/S20_calibration"))
sys.path.insert(0, str(REPO / "study/phase2/2026-12-01/M6_navigation"))
from audit_capture_metadata import mcu_ns
from pose_interpolation import Trajectories
from read_recording import read_packet, valid_returns

CAPTURE = CAPTURES / "s20_indoor_floor9_20260729"
WINDOWS = {"high": "cal_dev_high_excitation", "low": "cal_dev_low_excitation_stress"}
WINDOW_REPLAY = PHASE9 / "s20_replay_001"
PROJECTION_SOURCE = PREP / "source_snapshot/src/real2sim/geometry/polynomial_camera.py"
METHOD = "imu_anchored"
POLICY = REPO / "study/phase9/2026-12-11/supplement/floor9/protocol.md"
SIZE = (640, 480)
RECT_FOCAL = 545.0
LEFT = "/camera_agent/img_left/compressed"
RIGHT = "/camera_agent/img_right/compressed"
MIDDLE = "/usb_cam/image_raw/compressed"
LIDAR = "/livox/lidar"
TRIGGER = "/camera_agent/shot_trigger"
MCU = "/sharevins/shot"
POINT_HALF_WINDOW_NS = 250_000_000
DERIVATIVE_WINDOW_NS = 40_000_000
MIN_STEREO_ANGLE_DEG = 0.45
GRID_STEP_PX = 4


def get_matrix(yaml_node):
    return np.array(yaml_node["data"]).reshape(yaml_node["rows"], yaml_node["cols"])


def nearest_index(stamps, key):
    j = bisect_left(stamps, key)
    if j == 0 or j == len(stamps):
        return min(j, len(stamps) - 1)
    return j if stamps[j] - key < key - stamps[j - 1] else j - 1


def by_topics(path, names):
    store = get_typestore(Stores.ROS1_NOETIC)
    with Reader(path) as reader:
        links = [c for c in reader.connections if c.topic in names]
        if {c.topic for c in links} != set(names):
            raise ValueError(f"Missing required topics in {path}")
        for link in links:
            store.register(get_types_from_msg(link.msgdef.data, link.msgtype))
        for conn, record, raw in reader.messages(connections=links):
            yield conn.topic, record, store.deserialize_ros1(raw, conn.msgtype)


@lru_cache
def metadata():
    triggers, mcu = {}, {}
    for topic, record, msg in by_topics(CAPTURE / "metadata/info.bag", (TRIGGER, MCU)):
        if topic == TRIGGER:
            seq = int(msg.header.seq)
            if seq in triggers:
                raise ValueError(f"Duplicate photo trigger sequence {seq}")
            triggers[seq] = (record, stamp(msg), msg.img_view, msg.shutter_mode, msg.interval_set)
        else:
            key = mcu_ns(msg)
            if key in mcu:
                raise ValueError(f"Duplicate cam0 MCU event {key}")
            mcu[key] = (msg.id, msg.photo_num, record)
    return triggers, mcu


def read_images(bag):
    images = {LEFT: {}, RIGHT: {}, MIDDLE: {}}
    for topic, record, msg in by_topics(bag, (LEFT, RIGHT, MIDDLE)):
        if msg.header.seq in images[topic]:
            raise ValueError(f"Duplicate {topic} sequence {msg.header.seq}")
        images[topic][msg.header.seq] = (
            stamp(msg), record, msg.header.frame_id, msg.data.tobytes(),
        )
    return images


def calibration(replay):
    # OpenCV's YAML type tag is not recognized by PyYAML's SafeLoader.
    path = CAPTURE / "metadata/calibration.yaml"
    raw = yaml.safe_load(path.read_text().split("\n", 1)[1].replace("!!opencv-matrix", ""))
    replay_calib = json.loads((replay / "transforms.json").read_text())
    camera, diagnostics = {}, {}
    for name in ("left", "middle", "right"):
        matrix = get_matrix(raw["extrinsic"][f"lidar_{name}camera"])
        r = matrix[:3, :3].copy()
        repaired_r = Rotation.from_matrix(r).as_matrix()
        matrix[:3, :3] = repaired_r
        camera[name] = matrix
        diagnostics[name] = {
            "raw_rotation_det": float(np.linalg.det(r)),
            "raw_rotation_orthogonality_fro": float(np.linalg.norm(r @ r.T - np.eye(3))),
            "T_camera_from_lidar_so3": matrix.tolist(),
            "camera_center_in_lidar_m": (-repaired_r.T @ matrix[:3, 3]).tolist(),
        }
    assert np.allclose(replay_calib["YAML_SO3_projection"], camera["middle"], atol=2e-6)
    body_from_lidar = np.array(replay_calib["T_imu_from_lidar"])
    mid_from_left = camera["middle"] @ np.linalg.inv(camera["left"])
    mid_from_right = camera["middle"] @ np.linalg.inv(camera["right"])
    baseline = mid_from_right[:3, 3] - mid_from_left[:3, 3]
    size = float(np.linalg.norm(baseline))
    axis_x = baseline / size
    axis_y = np.cross([0., 0., 1.], axis_x)
    axis_y /= np.linalg.norm(axis_y)
    axis_z = np.cross(axis_x, axis_y)
    mid_from_rect = np.column_stack((axis_x, axis_y, axis_z))
    assert 0.03 < size < 0.3 and axis_x[0] > 0.95 and np.linalg.det(mid_from_rect) > .999
    camera_intrinsics = np.array(replay_calib["K_undistorted"])
    rect_k = np.array([[RECT_FOCAL, 0, (SIZE[0]-1)/2],
                       [0, RECT_FOCAL, (SIZE[1]-1)/2], [0, 0, 1]])
    diagnostics.update({
        "authority": "Vendor installation transforms, physical baseline survey unavailable",
        "T_mid_from_left": mid_from_left.tolist(), "T_mid_from_right": mid_from_right.tolist(),
        "baseline_mid_xyz_m": baseline.tolist(), "baseline_m": size,
        "R_mid_from_rect": mid_from_rect.tolist(),
        "rectified_forward_vs_cam0_deg": float(np.degrees(np.arccos(axis_z[-1]))),
        "relative_left_to_right_rotation_deg": float(np.degrees(
            Rotation.from_matrix(mid_from_right[:3, :3].T @ mid_from_left[:3, :3]).magnitude())),
        "K_rect": rect_k.tolist(), "K_cam0": camera_intrinsics.tolist(),
        "virtual_cam0_shape_wh": list(SIZE),
        "T_body_from_cam0": (body_from_lidar @ np.linalg.inv(camera["middle"])).tolist(),
    })
    return raw, replay_calib, diagnostics


def polynomial_model(raw, name):
    spec = importlib.util.spec_from_file_location("floor9_vendor_poly", PROJECTION_SOURCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    entry = raw["intrinsic"][f"fisheye_{name}"]
    assert entry["model_type"] == "POLYFISHEYE"
    return module.PolynomialCamera(entry["projection_parameters"], entry["image_width"], entry["image_height"])


def rectification(raw, diagnostics):
    y, x = np.indices(SIZE[::-1], dtype=np.float64)
    k_rect = np.asarray(diagnostics["K_rect"])
    rays = np.stack([x, y, np.ones_like(x)], axis=-1).reshape(-1, 3) @ np.linalg.inv(k_rect).T
    rays_mid = rays @ np.asarray(diagnostics["R_mid_from_rect"]).T
    maps, masks = {}, {}
    for name in ("left", "right"):
        model = polynomial_model(raw, name)
        rays_source = rays_mid @ np.asarray(diagnostics[f"T_mid_from_{name}"])[:3, :3]
        uv, valid = model.project(rays_source)
        masks[name] = valid.reshape(SIZE[::-1])
        uv[~valid] = -4
        # Decode the original JPEG at 1/2 linear resolution, mapping pixel-center coordinates.
        maps[name] = ((uv + .5)/2 - .5).reshape(*SIZE[::-1], 2).astype("f4")
    diagnostics["map_valid_px"] = {name: int(mask.sum()) for name, mask in masks.items()}
    diagnostics["rectified_shared_px"] = int(np.count_nonzero(masks["left"] & masks["right"]))
    return maps, masks


def matchers():
    common = {"numDisparities": 112, "blockSize": 5, "P1": 8 * 25,
              "P2": 32 * 25, "disp12MaxDiff": 1, "uniquenessRatio": 12,
              "speckleWindowSize": 70, "speckleRange": 2,
              "mode": cv2.STEREO_SGBM_MODE_SGBM_3WAY}
    return (cv2.StereoSGBM_create(minDisparity=0, **common),
            cv2.StereoSGBM_create(minDisparity=-111, **common))


def triangulate(xy, disparity, calibration_data):
    k_rect = np.asarray(calibration_data["K_rect"])
    z = k_rect[0, 0] * calibration_data["baseline_m"] / disparity
    ray = np.column_stack((xy, np.ones(len(z)))) @ np.linalg.inv(k_rect).T
    rect = ray * z[:, None]
    second = rect - [calibration_data["baseline_m"], 0., 0.]
    angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(rect, second), axis=1), np.sum(rect*second, axis=1)))
    mid = rect @ np.asarray(calibration_data["R_mid_from_rect"]).T + np.asarray(
        calibration_data["T_mid_from_left"])[:3, 3]
    return mid, angle


def stereo_pair(left, right, maps, masks, calibration_data, stereo, clahe, sift, matcher):
    left, right = [cv2.imdecode(np.frombuffer(data, "u1"),
                cv2.IMREAD_REDUCED_GRAYSCALE_2 | cv2.IMREAD_IGNORE_ORIENTATION) for data in (left, right)]
    assert left.shape == right.shape == (2336, 1752)
    l_rect, r_rect = [cv2.remap(img, maps[name], None, cv2.INTER_LINEAR)
                      for img, name in ((left, "left"), (right, "right"))]
    left, right = clahe.apply(l_rect), clahe.apply(r_rect)
    d_l = stereo[0].compute(left, right).astype("f4") / 16
    d_r = stereo[1].compute(right, left).astype("f4") / 16
    y, x = np.indices(d_l.shape, dtype="f4")
    x_right = x - d_l
    r_interp = cv2.remap(d_r, x_right, y, cv2.INTER_LINEAR, borderValue=-112)
    visible = masks["left"] & (x_right >= 0) & (x_right < SIZE[0] - 1)
    right_mask = masks["right"][y.astype(int), np.rint(np.clip(x_right, 0, SIZE[0]-1)).astype(int)]
    candidate = visible & right_mask & (d_l > 0)
    lr_error = np.abs(d_l + r_interp)
    mutual = candidate & (lr_error <= 1.)
    key_l, feat_l = sift.detectAndCompute(left, None)
    key_r, feat_r = sift.detectAndCompute(right, None)
    if feat_l is None or feat_r is None:
        pairs = []
    else:
        matches = matcher.knnMatch(feat_l, feat_r, k=2)
        reverse = matcher.match(feat_r, feat_l)
        pairs = [(key_l[a.queryIdx].pt, key_r[a.trainIdx].pt)
                 for a, b in matches if a.distance < .75*b.distance and reverse[a.trainIdx].trainIdx == a.queryIdx]
    if pairs:
        left_xy, right_xy = np.asarray(pairs).transpose(1, 0, 2)
        feature_delta = left_xy - right_xy
        epipolar = abs(feature_delta[:, 1])
        feature_ds = feature_delta[:, 0]
        stereo_sparse = (epipolar <= 3) & (feature_ds > 0) & (feature_ds < 112)
        left_xy[:, 1] = (left_xy[:, 1] + right_xy[:, 1])/2
        xyz_sparse, sparse_angle = triangulate(left_xy[stereo_sparse], feature_ds[stereo_sparse], calibration_data)
        sparse_eligible = sparse_angle >= MIN_STEREO_ANGLE_DEG
    else:
        epipolar, feature_ds = np.empty(0), np.empty(0)
        xyz_sparse, sparse_angle = np.empty((0, 3)), np.empty(0)
        stereo_sparse = sparse_eligible = np.empty(0, dtype=bool)
    sample = mutual & (x % GRID_STEP_PX == 2) & (y % GRID_STEP_PX == 2)
    d = d_l[sample].astype("f8")
    xy = np.column_stack((x[sample], y[sample]))
    mid, angle = triangulate(xy, d, calibration_data)
    geom = angle >= MIN_STEREO_ANGLE_DEG
    stats = {
        "positive_disparity_px": int(candidate.sum()), "mutual_disparity_px": int(mutual.sum()),
        "mutual_grid_picks": int(sample.sum()), "mutual_angle_picks": int(geom.sum()),
        "mutual_lr_error_px_P50_P95": pct(lr_error[mutual]),
        "sift_mutual_ratio_matches": len(epipolar), "sift_abs_vertical_px_P50_P95": pct(epipolar),
        "sift_positive_disparity_matches": int(np.count_nonzero(feature_ds > 0.)),
        "sift_reciprocal_stereo_points_after_angle_gate": int(np.count_nonzero(sparse_eligible)),
        "depth_matches_0p5_6_cam0_m": int(np.count_nonzero(geom & (mid[:, 2] >= .5) & (mid[:, 2] < 6))),
    }
    data = {"xyz_cam0": mid[geom], "disparity_px": d[geom], "rectified_xy": xy[geom],
            "angle_deg": angle[geom], "lr_error_px": lr_error[sample][geom],
            "sift_xyz_cam0": xyz_sparse[sparse_eligible],
            "sift_disparity_px": feature_ds[stereo_sparse][sparse_eligible],
            "sift_angle_deg": sparse_angle[sparse_eligible],
            "sift_vertical_error_px": epipolar[stereo_sparse][sparse_eligible]}
    return data, stats, (l_rect, r_rect)


def deskew(bag, trajectory, stereo_ns, body_from_lidar, packet_out):
    window = POINT_HALF_WINDOW_NS
    rows, all_times, all_points, all_frozen = [], [], [], []
    with Reader(bag) as reader:
        connection = [c for c in reader.connections if c.topic == LIDAR]
        assert len(connection) == 1 and connection[0].digest == "e4d6829bdfe657cb6c21a746c86b21a6"
        for _, record, raw in reader.messages(connections=connection):
            seq, header, timebase, points = read_packet(raw)
            first, last = timebase + int(points["offset"][0]), timebase + int(points["offset"][-1])
            i = bisect_left(stereo_ns, first - window)
            use = i < len(stereo_ns) and stereo_ns[i] <= last + window
            row = {"sequence": seq, "record_ns": record, "header_ns": header, "timebase_ns": timebase,
                   "raw_points": len(points), "selected_time_packet": use, "valid_first_returns": 0,
                   "within_250ms_of_stereo": 0, "usable_pose": 0}
            rows.append(row)
            if not use:
                continue
            accepted, _ = valid_returns(points)
            if not len(accepted):
                continue
            t = timebase + points["offset"][accepted].astype("i8")
            near = np.zeros(len(t), dtype=bool)
            for image_ns in stereo_ns[i:bisect_left(stereo_ns, last + window + 1)]:
                near |= abs(t - image_ns) <= window
            row["valid_first_returns"] = len(accepted)
            row["within_250ms_of_stereo"] = int(near.sum())
            ok = near & trajectory.supported(METHOD, t)
            row["usable_pose"] = int(ok.sum())
            body = points["xyz"][accepted[ok]] @ body_from_lidar[:3, :3].T + body_from_lidar[:3, 3]
            t = t[ok]
            if len(t):
                r, p = trajectory.eval(METHOD, trajectory.seconds(t))
                all_times.append(t)
                all_points.append((np.einsum("nij,nj->ni", r, body) + p).astype("f4"))
                # Control uses one pose per scan, at the recorded scan end.
                if trajectory.supported(METHOD, np.array([last]))[0]:
                    r_one, p_one = trajectory.eval(METHOD, trajectory.seconds(np.array([last])))
                    all_frozen.append((body @ r_one[0].T + p_one[0]).astype("f4"))
                else:
                    all_frozen.append(np.full_like(body, np.nan, dtype="f4"))
    write_csv(packet_out, rows)
    times, xyz, frozen = map(np.concatenate, (all_times, all_points, all_frozen))
    order = np.argsort(times, kind="stable")
    return times[order], xyz[order], frozen[order], rows


def metadata_stats(row_list):
    fields = ("left_minus_right_header_ns", "left_record_minus_trigger_record_ns",
              "right_record_minus_trigger_record_ns", "cam0_minus_left_device_ns",
              "cam0_mcu_header_minus_cam0_header_ns")
    return {k: {"min_p50_p95_max": np.percentile([r[k] / 1e6 for r in row_list], [0, 50, 95, 100]).tolist()}
            for k in fields}


def run(window, out, replay_base):
    out.mkdir(parents=True, exist_ok=False)
    pairs_out = out / "frames"
    pairs_out.mkdir()
    cv2.setNumThreads(2)
    cv2.setRNGSeed(20261211)
    replay = replay_base / window
    raw_bag = CAPTURE / "windows" / WINDOWS[window] / "raw.bag"
    registered_window = raw_bag.with_name("window.json")
    window_json = json.loads(registered_window.read_text())
    bag_hash = sha256(raw_bag)
    assert window_json["partition"] == "CAL_DEV" and window_json["bag_sha256"] == bag_hash
    raw, replay_calib, calibration_data = calibration(replay)
    maps, masks = rectification(raw, calibration_data)
    write_json(out / "calibration.json", calibration_data)
    input_images = read_images(raw_bag)
    ids = sorted(input_images[LEFT])
    assert len(ids) == 45 and ids == sorted(input_images[RIGHT]) and np.diff(ids).tolist() == [1]*44
    middle = {item[0]: (seq, item[1], item[2], item[3]) for seq, item in input_images[MIDDLE].items()}
    middle_times = sorted(middle)
    triggers, mcu = metadata()
    left_stamps = [input_images[LEFT][n][0] for n in ids]
    trajectory = Trajectories(np.load(replay / "measurements.npz"))
    stereo = matchers()
    clahe = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8))
    sift, matcher = cv2.SIFT_create(nfeatures=1600), cv2.BFMatcher(cv2.NORM_L2)
    cmaps = cv2.initUndistortRectifyMap(np.asarray(replay_calib["K_raw"]),
                   np.asarray(replay_calib["distortion_brown_conrady"]), None,
                   np.asarray(replay_calib["K_undistorted"]), SIZE, cv2.CV_32FC2)[0]
    fields, stats = [], {}
    for i, seq in enumerate(ids):
        left, left_record, l_id, l_raw = input_images[LEFT][seq]
        right, right_record, r_id, r_raw = input_images[RIGHT][seq]
        trig_record, trig_header, view, shutter, interval = triggers[seq]
        mid_time = middle_times[nearest_index(middle_times, left)]
        mid_seq, mid_record, mid_id, mid_jpeg = middle[mid_time]
        event, photo, mcu_record = mcu[mid_time]
        common_pose = bool(trajectory.supported(METHOD, left + np.arange(-40, 41)*1_000_000).all())
        stereo_pose = trajectory.supported(METHOD, np.array([left, right])).all()
        if stereo_pose:
            rot, pos = trajectory.eval(METHOD, trajectory.seconds(np.array([left, right])))
            delta_deg = float(np.degrees(Rotation.from_matrix(rot[0].T @ rot[1]).magnitude()))
            delta_m = float(np.linalg.norm(pos[0] - pos[1]))
        else:
            delta_deg = delta_m = None
        assert l_id == r_id and abs(left-right) < 10_000_000
        assert trig_record < min(left_record, right_record) and max(left_record, right_record) - trig_record < 1e9
        fields.append({
            "pair": i, "fit_or_time_holdout": "fit" if i < 30 else "holdout", "stereo_sequence": seq,
            "stereo_frame_id": l_id, "left_device_ns": left, "right_device_ns": right,
            "left_record_ns": left_record, "right_record_ns": right_record, "left_minus_right_header_ns": left-right,
            "left_sha256": hashlib.sha256(l_raw).hexdigest(), "right_sha256": hashlib.sha256(r_raw).hexdigest(),
            "trigger_sequence": seq, "trigger_record_ns": trig_record, "trigger_header_ns": trig_header,
            "trigger_view": view, "trigger_shutter_mode": shutter, "trigger_interval_s": interval,
            "left_record_minus_trigger_record_ns": left_record-trig_record,
            "right_record_minus_trigger_record_ns": right_record-trig_record,
            "cam0_sequence": mid_seq, "cam0_frame_id": mid_id, "cam0_device_ns": mid_time,
            "cam0_record_ns": mid_record, "cam0_minus_left_device_ns": mid_time-left, "cam0_mcu_event_id": event,
            "cam0_mcu_photo_num": photo, "cam0_mcu_record_ns": mcu_record,
            "cam0_mcu_header_minus_cam0_header_ns": 0, "supports_common_pose_shift_grid": common_pose,
            "relative_rig_rotation_during_lr_headers_deg": delta_deg, "relative_rig_motion_during_lr_headers_m": delta_m,
        })
        data, stat, (l_rect, r_rect) = stereo_pair(l_raw, r_raw, maps, masks, calibration_data, stereo, clahe, sift, matcher)
        stat["pair"] = i
        stats[str(i)] = stat
        middle_gray = cv2.imdecode(np.frombuffer(mid_jpeg, "u1"), cv2.IMREAD_GRAYSCALE)
        middle_rect = cv2.remap(middle_gray, cmaps, None, cv2.INTER_LINEAR)
        np.savez_compressed(pairs_out / f"{i:02d}.npz", **data)
        cv2.imwrite(str(pairs_out / f"{i:02d}_stereo.jpg"), np.concatenate((l_rect, r_rect), axis=1))
        cv2.imwrite(str(pairs_out / f"{i:02d}_cam0.jpg"), middle_rect)
        print(window, i, stat["mutual_angle_picks"], stat["depth_matches_0p5_6_cam0_m"],
              stat["sift_abs_vertical_px_P50_P95"], flush=True)
    write_csv(out / "frame_binding.csv", fields)
    write_json(out / "stereo_metrics.json", stats)
    print(window, "deskewing", flush=True)
    times, xyz, without, packets = deskew(raw_bag, trajectory, left_stamps,
                    np.asarray(replay_calib["T_imu_from_lidar"]), out / "packets.csv")
    np.savez(out / "deskewed.npz", t_ns=times, xyz_world=xyz, xyz_world_single_pose=without)
    input_paths = (raw_bag, registered_window, CAPTURE / "metadata/info.bag", CAPTURE / "metadata/calibration.yaml",
                   replay / "transforms.json", replay / "measurements.npz", PROJECTION_SOURCE, POLICY)
    source_paths = [Path(__file__).resolve(), REPO / "scripts/phase9/metric_supplement/common.py",
                    REPO / "study/phase2/2026-12-01/M6_navigation/read_recording.py",
                    *[REPO / "study/phase3/2026-12-05/S20_calibration" / f"{f}.py" for f in
                      ("pose_interpolation", "audit_clock", "audit_capture_metadata")]]
    write_json(out / "capture_receipt.json", {
        "window": window, "partition": "CAL_DEV", "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "input_sha256": {str(p): bag_hash if p == raw_bag else sha256(p) for p in input_paths},
        "source_sha256": {str(p): sha256(p) for p in source_paths},
        "environment": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                        "opencv": cv2.__version__, "rosbags": importlib.metadata.version("rosbags")},
        "pair_and_trigger_sequences": len(fields),
        "left_right_header_and_metadata_ms": metadata_stats(fields),
        "paired_cam0_stream_total": len(middle),
        "common_pose_safe_pairs": sum(r["supports_common_pose_shift_grid"] for r in fields),
        "raw_packets": len(packets), "temporal_packets": sum(r["selected_time_packet"] for r in packets),
        "raw_returns_all_packets": sum(r["raw_points"] for r in packets),
        "first_returns_temporal_packets": sum(r["valid_first_returns"] for r in packets),
        "first_returns_within_capture_half_window": sum(r["within_250ms_of_stereo"] for r in packets),
        "first_returns_deskewed": len(times), "first_returns_single_pose_also_valid": int(np.isfinite(without[:, 0]).sum()),
        "query_epoch": "device Header from left JPEG, nearest cam0 Header recorded separately",
        "lidar_pose": "FAST-LIO fixed B IMU-anchored, T_world_from_body continuous",
        "lidar_time": "packet device timebase + per-return offset_time ns",
        "laser_half_window_ns": POINT_HALF_WINDOW_NS, "fit_grid_border_ns": DERIVATIVE_WINDOW_NS,
        "stereo_min_angle_deg": MIN_STEREO_ANGLE_DEG, "stereo_grid_px": GRID_STEP_PX,
        "stereo_exposure_midpoint_known": False, "lidar_used_in_stereo_triangulation": False,
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("window", choices=WINDOWS)
    p.add_argument("out", type=Path)
    p.add_argument("--replay", type=Path, default=WINDOW_REPLAY)
    args = p.parse_args()
    run(args.window, args.out, args.replay)
