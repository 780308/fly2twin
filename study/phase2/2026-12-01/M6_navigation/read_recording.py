"""Decode the frozen CAL_DEV Livox bag and its matched FAST_LIO B replay."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore
from scipy.spatial.transform import Rotation, Slerp
import yaml


LIDAR = "/livox/lidar"
POINTER = np.dtype([
    ("offset", "<u4"), ("xyz", "<f4", (3,)), ("reflectivity", "u1"),
    ("tag", "u1"), ("line", "u1"),
])
FIRST_VALID_M = 0.50
MAX_RANGE_M = 20.0


def stamp_ns(msg):
    return int(msg.sec) * 10**9 + int(msg.nanosec)


def read_odometry(bag):
    store = get_typestore(Stores.ROS1_NOETIC)
    times, positions, quaternions = [], [], []
    with Reader(bag) as reader:
        connections = [connection for connection in reader.connections if connection.topic == "/Odometry"]
        assert len(connections) == 1
        for connection, _, raw in reader.messages(connections=connections):
            msg = store.deserialize_ros1(raw, connection.msgtype)
            assert msg.header.frame_id == "camera_init" and msg.child_frame_id == "body"
            times.append(stamp_ns(msg.header.stamp))
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            positions.append([p.x, p.y, p.z])
            quaternions.append([q.x, q.y, q.z, q.w])
    assert np.all(np.diff(times) > 0)
    assert np.all(np.isfinite(positions))
    assert np.allclose(np.linalg.norm(quaternions, axis=1), 1, rtol=0, atol=1e-6)
    return np.asarray(times, dtype=np.int64), np.array(positions), np.array(quaternions)


def read_packet(raw):
    sequence, sec, ns, frame_size = struct.unpack_from("<IIII", raw)
    fixed_start = 16 + frame_size
    timebase, declared_count, count = struct.unpack_from("<QI4xI", raw, fixed_start)
    assert count == declared_count and len(raw) == fixed_start + 20 + count * POINTER.itemsize
    assert ns < 10**9 and bytes(raw[16:fixed_start]) == b"livox_frame"
    points = np.frombuffer(raw, dtype=POINTER, offset=fixed_start + 20, count=count)
    assert np.all(np.diff(points["offset"].astype("i8")) >= 0)
    return sequence, sec * 10**9 + ns, timebase, points


def valid_returns(points):
    xyz = points["xyz"]
    ranges = np.linalg.norm(xyz, axis=1)
    plausible = np.isfinite(ranges) & (ranges > 0) & (points["line"] < 4)
    # If a timestamp and line are repeated, retain the nearest finite return before
    # filtering confidence or range so a rejected nearer return cannot clear space.
    sample = np.flatnonzero(plausible)
    keys = points["offset"][sample].astype("u8") * 4 + points["line"][sample]
    order = np.lexsort((ranges[sample], keys))
    sorted_keys = keys[order]
    keep_first = np.r_[True, sorted_keys[1:] != sorted_keys[:-1]]
    first = sample[order[keep_first]]
    accepted = first[(points["tag"][first] == 0) &
                     (ranges[first] >= FIRST_VALID_M) & (ranges[first] <= MAX_RANGE_M)]
    return np.sort(accepted), len(sample) - len(first)


def point_poses(times, pose_times, positions, slerp):
    attitude = slerp(times)
    translation = np.column_stack([np.interp(times, pose_times, axis) for axis in positions.T])
    return attitude, translation


def run(raw_bag, lio_run, out, stride):
    out.mkdir(exist_ok=False, parents=True)
    poses_ns, positions, quaternions = read_odometry(lio_run / "records/consumer_topics.bag")
    epoch_ns = int(poses_ns[0])
    pose_times = (poses_ns - epoch_ns) / 1e9
    pose_rotation = Slerp(pose_times, Rotation.from_quat(quaternions))
    params = yaml.safe_load((lio_run / "records/resolved_params.yaml").read_text())
    raw_rotation = np.asarray(params["mapping"]["extrinsic_R"]).reshape(3, 3)
    lidar_to_imu = Rotation.from_matrix(raw_rotation)
    lidar_in_imu = np.asarray(params["mapping"]["extrinsic_T"])
    assert not params["mapping"]["extrinsic_est_en"] and not params["common"]["time_sync_en"]
    # FAST_LIO pos_log columns 23..25 (1-based) contain its gravity state, expressed in camera_init.
    gravity = np.loadtxt(lio_run / "Log/pos_log.txt", usecols=(22, 23, 24))
    assert gravity.shape == positions.shape
    late_gravity = np.median(gravity[-200:], axis=0)
    up = -late_gravity / np.linalg.norm(late_gravity)
    level_rotation, _ = Rotation.align_vectors([[0., 0., 1.]], [up])
    level_positions = level_rotation.apply(positions)
    gravity_angular_error = np.degrees(np.arccos(np.clip(gravity @ late_gravity /
                                     (np.linalg.norm(gravity, axis=1) * np.linalg.norm(late_gravity)), -1, 1)))
    origins, endpoints, packet_indices = [], [], []
    packet_rows = []
    with Reader(raw_bag) as reader:
        connection = [connection for connection in reader.connections if connection.topic == LIDAR]
        assert len(connection) == 1 and connection[0].digest == "e4d6829bdfe657cb6c21a746c86b21a6"
        for packet_idx, (_, record_ns, raw) in enumerate(reader.messages(connections=connection)):
            seq, header_ns, timebase, points = read_packet(raw)
            valid, repeated = valid_returns(points)
            sample = valid[packet_idx % stride::stride]
            point_ns = timebase + points["offset"][sample].astype("i8")
            right = np.searchsorted(poses_ns, point_ns, side="right")
            left = np.clip(right - 1, 0, len(poses_ns) - 1)
            right = np.minimum(right, len(poses_ns) - 1)
            paired = (point_ns >= poses_ns[0]) & (point_ns <= poses_ns[-1])
            paired &= poses_ns[right] - poses_ns[left] <= 120_000_000
            sample, point_ns = sample[paired], point_ns[paired]
            pose, world_imu = point_poses((point_ns - epoch_ns) / 1e9, pose_times, positions, pose_rotation)
            endpoint = pose.apply(lidar_to_imu.apply(points["xyz"][sample]) + lidar_in_imu) + world_imu
            origin = pose.apply(np.broadcast_to(lidar_in_imu, endpoint.shape)) + world_imu
            origins.append(level_rotation.apply(origin).astype("f4"))
            endpoints.append(level_rotation.apply(endpoint).astype("f4"))
            packet_indices.append(np.full(len(sample), packet_idx, dtype="u2"))
            scan_end_ns = header_ns + int(points["offset"][-1])
            j = int(np.searchsorted(poses_ns, scan_end_ns))
            nearest_scan_end_error_ns = min(abs(scan_end_ns - poses_ns[min(j, len(poses_ns) - 1)]),
                                            abs(scan_end_ns - poses_ns[max(j - 1, 0)]))
            packet_rows.append([seq, record_ns, header_ns, timebase, scan_end_ns,
                                len(points), repeated, len(valid), len(paired), len(sample),
                                nearest_scan_end_error_ns])

    packets = np.asarray(packet_rows, dtype="i8")
    assert np.all(np.diff(packets[:, :4], axis=0) > 0)
    np.savetxt(out / "packets.csv", packets, delimiter=",", fmt="%d",
               header="sequence,record_ns,header_ns,timebase_ns,last_raw_point_ns,raw_points,repeated_finite,"
                      "valid_points,sampled_points,used_points,nearest_odom_to_raw_end_abs_ns", comments="")
    np.savez(out / "rays.npz", origins=np.concatenate(origins), endpoints=np.concatenate(endpoints),
             packet_index=np.concatenate(packet_indices), pose_stamp_ns=poses_ns, pose_xyz=level_positions,
             lio_xyz=positions, lio_xyzw=quaternions, gravity_lio=gravity, lidar_T_in_imu=lidar_in_imu,
             lidar_R_to_imu=lidar_to_imu.as_matrix(), world_R_from_lio=level_rotation.as_matrix())
    info = {
        "raw_bag": str(raw_bag.resolve()), "lio_run": str(lio_run.resolve()), "pose_samples": len(poses_ns),
        "pose_header_ns": [int(poses_ns[0]), int(poses_ns[-1])],
        "pose_gap_ms_p50_p95_max": (np.percentile(np.diff(poses_ns), [50, 95, 100]) / 1e6).tolist(),
        "nearest_odom_to_raw_scan_end_ms_p50_p95_max_excluding_edges":
            (np.percentile(packets[5:-5, -1], [50, 95, 100]) / 1e6).tolist(),
        "timebase_minus_header_ns_max_abs": int(np.max(np.abs(packets[:, 3] - packets[:, 2]))),
        "raw_packet_count": len(packets), "used_packet_count": int(np.count_nonzero(packets[:, 9])),
        "raw_points": int(packets[:, 5].sum()), "repeated_finite": int(packets[:, 6].sum()),
        "valid_points": int(packets[:, 7].sum()), "stride": stride, "sampled_points": int(packets[:, 8].sum()),
        "posed_rays": int(packets[:, 9].sum()), "range_m": [FIRST_VALID_M, MAX_RANGE_M],
        "point_stamp": "uint64 lidar timebase + uint32 point offset, integer ns until relative epoch",
        "pose_frame": "FAST_LIO camera_init <- body (IMU), xyzw",
        "T_imu_from_lidar": [row.tolist() + [float(t)] for row, t in zip(raw_rotation, lidar_in_imu)] + [[0, 0, 0, 1]],
        "camera_init_to_level_rotation": level_rotation.as_matrix().tolist(),
        "lio_configured_offset_s": params["common"]["time_offset_lidar_to_imu"],
        "gravity_lio_late_200_m_s2": late_gravity.tolist(),
        "gravity_angle_to_reference_deg_p50_p95_max": np.percentile(gravity_angular_error, [50, 95, 100]).tolist(),
        "gravity_late_200_scatter_deg_p50_p95_max": np.percentile(gravity_angular_error[-200:], [50, 95, 100]).tolist(),
        "gravity_source": "FAST_LIO IMU-derived state (solver-dependent, norm constrained)",
    }
    (out / "recording.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_bag", type=Path)
    parser.add_argument("lio_run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stride", type=int, default=5)
    opts = parser.parse_args()
    run(opts.raw_bag, opts.lio_run, opts.out, opts.stride)
