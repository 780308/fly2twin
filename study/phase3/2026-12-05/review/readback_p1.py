"""Independently read the frozen S20 bags and recalculate Phase III summaries."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from struct import unpack_from

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def digest(path):
    checksum = sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(2**20), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def rows(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def read(path):
    return json.loads(path.read_text())


def ros_messages(path, names):
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore, get_types_from_msg

    store = get_typestore(Stores.ROS1_NOETIC)
    with Reader(path) as reader:
        selected = [c for c in reader.connections if c.topic in names]
        assert len(selected) == len(names)
        for conn in selected:
            store.register(get_types_from_msg(conn.msgdef.data, conn.msgtype))
        for conn, record, raw in reader.messages(connections=selected):
            yield conn.topic, record, store.deserialize_ros1(raw, conn.msgtype)


def ns(time):
    return time.sec * 10**9 + time.nanosec


def sample_returns(buffer, start, count, timebase, packet_index):
    fields = np.dtype([('dt', '<u4'), ('xyz', '<f4', (3,)), ('reflectivity', 'u1'), ('tag', 'u1'), ('line', 'u1')])
    returns = np.frombuffer(buffer, fields, count=count, offset=start)
    ranges = np.linalg.norm(returns['xyz'], axis=1)
    valid = np.flatnonzero(np.isfinite(ranges) & (ranges > 0) & (returns['line'] < 4))
    first = {}
    for index in valid:
        key = int(returns['dt'][index]), int(returns['line'][index])
        if key not in first or ranges[index] < ranges[first[key]]:
            first[key] = index
    near = sorted(i for i in first.values() if returns['tag'][i] == 0 and .5 <= ranges[i] <= 20)
    selected = near[packet_index % 5::5]
    return (len(valid) - len(first), len(near), timebase + returns['dt'][selected].astype('i8'),
            returns['xyz'][selected].copy())


def bag_observations(path):
    from rosbags.rosbag1 import Reader

    rgb, packets, return_samples = [], [], {}
    with Reader(path) as reader:
        topics = {c.topic: c for c in reader.connections}
        names = ('/usb_cam/image_raw/compressed', '/livox/lidar')
        for conn, record, raw in reader.messages(connections=[topics[name] for name in names]):
            seq, sec, nsec, name_len = unpack_from('<4I', raw)
            header = sec * 10**9 + nsec
            if conn.topic == names[0]:
                rgb.append((seq, record, header))
            else:
                start = 16 + name_len
                timebase, count, array_count = unpack_from('<QI4xI', raw, start)
                assert count == array_count and len(raw) == start + 20 + 19 * count
                tail = unpack_from('<I', raw, start + 20 + 19 * (count - 1))[0]
                index = len(packets)
                if index in (100, 450, 800):
                    return_samples[index] = sample_returns(raw, start + 20, count, timebase, index)
                packets.append((seq, record, header, timebase, timebase + tail, count))
    return rgb, packets, return_samples


def timing(window, inputs):
    metadata = next(p for p in inputs if p.name == 'info.bag')
    by_stamp = defaultdict(list)
    side_timing = defaultdict(list)
    for topic, record, msg in ros_messages(metadata, {'/sharevins/shot', '/ssync/sync_time',
                                                       '/livox/base_info', '/camera_agent/shot_trigger'}):
        if topic == '/sharevins/shot':
            timestamp = datetime(msg.year, msg.month, msg.day, msg.hour, msg.minute, msg.second,
                                 msg.microsecond, tzinfo=timezone.utc)
            elapsed = timestamp - datetime(1970, 1, 1, tzinfo=timezone.utc)
            stamp = (elapsed.days * 86400 + elapsed.seconds) * 10**9 + elapsed.microseconds * 1000
            by_stamp[stamp].append((msg.id, msg.photo_num, record))
        else:
            side_timing[topic].append((record, msg))
    assert {len(value) for value in by_stamp.values()} == {1}
    raw_path = next(p for p in inputs if p.name == 'raw.bag')
    rgb, packets, return_samples = bag_observations(raw_path)
    entries = rows(window / 'rgb_mcu_event_link.csv')
    assert len(rgb) == len(entries)
    diffs, records, pair_stamps = [], [], set()
    for idx, ((seq, record, stamp), row) in enumerate(zip(rgb, entries)):
        event_id, photo, event_record = by_stamp[stamp][0]
        assert row['link_status'] == 'exact_unique_mcu_event'
        assert (idx, seq, record, stamp, stamp, event_id, photo, event_record, record - event_record) == tuple(
            int(row[key]) for key in ('raw_rgb_index', 'cam0_ros_sequence', 'cam0_bag_ns',
                                      'cam0_header_device_ns', 'mcu_datetime_ns', 'mcu_id', 'mcu_photo_num',
                                      'mcu_event_bag_ns', 'cam0_bag_minus_mcu_event_bag_ns'))
        pair_stamps.add(stamp)
        diffs.append(seq - event_id)
        records.append(record - event_record)
    unmatched = {stamp: by_stamp[stamp][0][0] for stamp in sorted(set(by_stamp) - pair_stamps)
                 if rgb[0][2] <= stamp <= rgb[-1][2]}
    assert unmatched == {int(row['mcu_datetime_ns']): int(row['mcu_id'])
                         for row in rows(window / 'mcu_unpaired_events.csv')}
    odom = next(p for p in inputs if p.name == 'consumer_topics.bag')
    odom_rows = rows(window / 'odometry.csv')
    packet_rows = rows(window / 'packets.csv')
    for packet, row in zip(packets, packet_rows, strict=True):
        assert packet == tuple(int(row[key]) for key in ('sequence', 'bag_ns', 'header_ns', 'timebase_ns',
                                                         'last_point_device_ns', 'raw_points'))
    pose_ns, position, quat, tail_delta = [], [], [], []
    for (_, record, msg), row in zip(ros_messages(odom, {'/Odometry'}), odom_rows, strict=True):
        stamp = ns(msg.header.stamp)
        assert (msg.header.frame_id, msg.child_frame_id) == ('camera_init', 'body')
        assert (msg.header.seq, record, stamp) == tuple(int(row[k]) for k in ('sequence', 'bag_ns', 'header_device_ns'))
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        xyz, xyzw = (p.x, p.y, p.z), (q.x, q.y, q.z, q.w)
        assert xyz + xyzw == tuple(float(row[k]) for k in ('p_x_m', 'p_y_m', 'p_z_m', 'q_x', 'q_y', 'q_z', 'q_w'))
        packet = packets[int(row['raw_packet_index'])]
        assert packet[2] == int(row['raw_packet_header_ns'])
        tail_delta.append(stamp - packet[4])
        pose_ns.append(stamp)
        position.append(xyz)
        quat.append(xyzw)
    side_count = {}
    pps_offsets = []
    for key, value in side_timing.items():
        use = [(stamp, msg) for stamp, msg in value if rgb[0][1] <= stamp <= rgb[-1][1]]
        side_count[key] = len(use)
        if key == '/ssync/sync_time':
            assert {ns(msg.rtk_time) for _, msg in use} == {0}
            pps_offsets = sorted(ns(msg.pps_time) - ns(msg.sync_time) for _, msg in use)
    supported = sum(pose_bracket(stamp, pose_ns) for _, _, stamp in rgb)
    samples = {}
    with np.load(window / 'measurements.npz') as pack:
        packed_ids, packed_times, packed_xyz = (pack[k] for k in ('lidar_packet', 'lidar_ns', 'lidar_xyz'))
        for index, (repeated, valid, times, xyz) in return_samples.items():
            row = packet_rows[index]
            keep = np.array([pose_bracket(stamp, pose_ns) for stamp in times])
            assert (repeated, valid, len(times), int(keep.sum())) == tuple(int(row[k]) for k in (
                'repeated_finite', 'valid_first_returns', 'sampled', 'interpolable_sampled'))
            loc = np.flatnonzero(packed_ids == index)
            np.testing.assert_array_equal(packed_times[loc], times[keep])
            np.testing.assert_array_equal(packed_xyz[loc], xyz[keep])
            samples[index] = {'valid_first_returns': valid, 'sampled': len(times), 'interpolable': int(keep.sum())}
    transforms = (np.asarray(pose_ns), np.asarray(position), np.asarray(quat))
    return {'raw_rgb': len(rgb), 'exact_unique_matches': len(pair_stamps), 'mcu_only_events': unmatched,
            'rgb_sequence_minus_mcu_id': dict(Counter(diffs)),
            'rgb_minus_event_record_ms_min_p50_p90_max': percentiles(np.asarray(records) / 1e6, (0, 50, 90, 100)),
            'raw_lidar_packets': len(packets), 'raw_lidar_points': sum(p[-1] for p in packets),
            'raw_lidar_sample_packets_return_recompute': samples,
            'lidar_timebase_minus_header_ns_min_max': percentiles([p[3] - p[2] for p in packets], (0, 100)),
            'lio_poses': len(pose_ns), 'lio_scan_end_minus_raw_tail_us_min_p50_max': percentiles(
                np.asarray(tail_delta) / 1e3, (0, 50, 100)), 'raw_rgb_interpolable_at_zero_offset': supported,
            'sidecar_by_topic_over_camera_bag_time': side_count,
            'pps_linux_minus_mcu_integer_ns_min_upper_median_max': [pps_offsets[0], pps_offsets[len(pps_offsets)//2], pps_offsets[-1]],
            'pps_rtk_time_nonzero_count': 0}, transforms


def pose_bracket(stamp, pose_ns):
    hi = bisect_right(pose_ns, stamp)
    return bool(stamp == pose_ns[-1] or (0 < hi < len(pose_ns) and pose_ns[hi] - pose_ns[hi - 1] <= 120_000_000))


def percentiles(values, at=(50, 90)):
    return np.percentile(values, at).tolist() if len(values) else None


def check_transforms(window, inputs):
    import yaml

    params = next(p for p in inputs if p.name == 'resolved_params.yaml')
    settings = yaml.safe_load(params.read_text())
    assert settings['common']['time_offset_lidar_to_imu'] == 0
    assert not settings['common']['time_sync_en'] and not settings['mapping']['extrinsic_est_en']
    body_lidar = np.eye(4)
    body_lidar[:3, :3] = np.asarray(settings['mapping']['extrinsic_R']).reshape(3, 3)
    body_lidar[:3, 3] = settings['mapping']['extrinsic_T']
    calibration = next(p for p in inputs if p.name == 'calibration.yaml')
    locator = cv2.FileStorage(str(calibration), cv2.FILE_STORAGE_READ)
    cam_lidar = locator.getNode('extrinsic').getNode('lidar_middlecamera').mat()
    locator.release()
    rotate_hypothesis = []
    out = read(window / 'transforms.json')
    for key, matrix in (('T_imu_from_camera_phaseII', np.linalg.inv(cam_lidar)),
                        ('T_imu_from_camera_inverse_hypothesis', cam_lidar.copy())):
        matrix[:3, :3] = Rotation.from_matrix(matrix[:3, :3]).as_matrix()
        expected = body_lidar @ matrix
        np.testing.assert_allclose(expected, out[key], atol=1e-14, rtol=0)
        test = np.array([1.7, -.55, .73, 1.])
        np.testing.assert_allclose(np.linalg.inv(expected) @ (body_lidar @ test), np.linalg.inv(matrix) @ test,
                                   atol=1e-14, rtol=0)
        rotate_hypothesis.append(expected[:3, :3])
    return {'direction_hypotheses_separation_deg': np.degrees(Rotation.from_matrix(
        rotate_hypothesis[0].T @ rotate_hypothesis[1]).magnitude()), 'T_imu_from_lidar': body_lidar.tolist(),
        'T_imu_from_camera_phaseII': out['T_imu_from_camera_phaseII']}


def partitions(window, reference):
    frames = rows(reference / 'visual/frames.csv')
    holdout = {n for n, row in enumerate(frames) if row['spatial_fit'] == 'False'}
    assert len(frames) == 600 and len(holdout) == 120
    observations = defaultdict(list)
    for row in rows(window / 'observation_manifest.csv'):
        ids = int(row['left']), int(row['right'])
        observations[row['partition']].append(ids)
        assert tuple(frames[i]['image'] for i in ids) == (row['left_image'], row['right_image'])
        assert tuple(frames[i]['header_ns'] for i in ids) == (row['left_header_ns'], row['right_header_ns'])
    counts = {}
    for name, edges in observations.items():
        if name == 'excluded_clock_support':
            counts[name] = len(edges)
            continue
        with np.load(window / f'pairs_{name}.npz') as record:
            np.testing.assert_array_equal(record['ids'], edges)
            np.testing.assert_array_equal(record['times_ns'], [[int(frames[i]['header_ns']) for i in edge] for edge in edges])
        if name == 'train':
            assert all(not ({a, b} & holdout) and b < 420 for a, b in edges)
        elif name == 'spatial_holdout':
            assert all({a, b} & holdout and a < 420 for a, b in edges)
        else:
            assert name == 'time_holdout' and all(a >= 420 and b >= 420 for a, b in edges)
        counts[name] = len(edges)
    old_edges = [(int(row['start_sample']), int(row['end_sample']))
                 for row in rows(reference / 'visual_clock/pair_residuals.csv') if int(row['end_sample']) < 420]
    old_touches = [edge for edge in old_edges if set(edge) & holdout]
    train_ids = {i for edge in observations['train'] for i in edge}
    return {'train_rgb_count': len(frames) - len(holdout), 'heldout_rgb_count': len(holdout), 'pair_counts': counts,
            'train_edges_unique_rgb_count': len(train_ids), 'train_edges_holdout_intersections': len(train_ids & holdout),
            'phaseII_clock_train_edges_touching_spatial_holdout': len(old_touches),
            'phaseII_clock_train_edges': len(old_edges)}, {frames[i]['image']: frames[i] for i in holdout}


def binding(window, holdout, pose_ns):
    summaries = read(window / 'binding_summary.json')['arms']
    by_arm = defaultdict(list)
    for row in rows(window / 'heldout_binding.csv'):
        by_arm[row['arm']].append(row)
    assert set(by_arm) == set(summaries)
    result = {}
    count_keys = ('matched_rgb_pixels', 'rgb_pixel_outside_image', 'invalid_rgb_landmark_camera_depth',
                  'no_finite_local_sample_7px', 'depth_discontinuity_or_possible_occlusion', 'depth_pairs')
    for arm, mappings in by_arm.items():
        assert len(mappings) == len(holdout) == len({row['image'] for row in mappings})
        assert set(holdout) == {row['image'] for row in mappings}
        if arm == 'mcu_event_fixed':
            assert all(float(row['clock_offset_seconds']) == 0 for row in mappings)
        for row in mappings:
            frame = holdout[row['image']]
            assert row['rgb_header_ns'] == frame['header_ns'] and row['raw_rgb_index'] == frame['raw_rgb_index']
            query = int(row['rgb_header_ns']) + round(float(row['clock_offset_seconds']) * 1e9)
            assert query == int(row['camera_query_ns'])
            if row['pose_supported'] == 'True':
                assert pose_bracket(query, pose_ns)
        valid = [row for row in mappings if row['status'] == 'ok']
        view_status = Counter(row['status'] for row in mappings)
        pnp_status = Counter(row['pnp_status_independent_of_offset'] for row in mappings)
        assert view_status == summaries[arm]['arm_status_counts']
        assert pnp_status == summaries[arm]['separate_PnP_attempt_counts_before_camera_time_gating']
        ledger = {'fixed_pnp': {}, 'sensor_camera': {}}
        for name, prefix in (('fixed_pnp', 'pnp_'), ('sensor_camera', 'sensor_pose_')):
            eligible = [row for row in valid if int(row[prefix + 'depth_pairs']) >= 20]
            scores = percentiles([float(row[prefix + 'depth_error_p50_m']) for row in eligible])
            ledger[name].update({'valid_views': len(eligible), 'error_depth_m_p50_p90': scores})
            ledger[name]['rgb_counts'] = {k: sum(int(row[prefix+k]) for row in valid) for k in count_keys}
            for row in valid:
                assert sum(int(row[prefix+k]) for k in count_keys[1:]) == int(row[prefix+'matched_rgb_pixels'])
                assert sum(int(row[prefix+k]) for k in ('returns_behind_or_near_or_nonfinite',
                    'returns_projected_outside_image', 'returns_projected_inside_image')) == int(row[prefix+'local_returns'])
            if name == 'fixed_pnp':
                assert all(int(row['pnp_matched_rgb_pixels']) == int(row['pnp_inliers']) for row in valid)
                assert len(eligible) == summaries[arm]['valid_heldout_views_ge_20_pairs']
                assert scores == summaries[arm]['heldout_view_medians_m_p50_p90']
                assert (len(eligible) >= 30 and scores[0] <= .10) == summaries[arm]['depth_gate_pass']
            else:
                assert len(eligible) == summaries[arm]['sensor_pose_sensitivity_valid_views']
                assert scores == summaries[arm]['sensor_pose_sensitivity_view_medians_m_p50_p90']
        shift = [float(row['pnp_shifted_error_p50_m']) for row in valid if int(row['pnp_shifted_pairs']) >= 20]
        pose = {field: percentiles([float(row[field]) for row in valid]) for field in
                ('camera_position_error_m', 'camera_rotation_error_deg')}
        assert pose['camera_position_error_m'] == summaries[arm]['holdout_translation_m_p50_p90']
        assert pose['camera_rotation_error_deg'] == summaries[arm]['holdout_SO3_deg_p50_p90']
        assert len(shift) == summaries[arm]['shifted_point_cloud_ge_20_views']
        assert percentiles(shift) == summaries[arm]['shifted_cloud_view_medians_m_p50_p90']
        totals = {}
        for key in ('local_lidar_before_pose_and_decimation', 'local_lidar_excluded_by_lio_time',
                    'local_lidar_excluded_by_interpolator'):
            totals[key] = sum(int(row[key]) for row in valid)
        assert totals == summaries[arm]['local_lidar_before_decimation_totals_over_scored_views']
        for row in valid:
            source, lio_missing, method_missing = (int(row[k]) for k in totals)
            assert int(row['pnp_local_returns']) == (source - lio_missing - method_missing + 1) // 2
        result[arm] = {**ledger, **pose, 'shifted_view_count': len(shift), 'shifted_depth_error_m_p50_p90': percentiles(shift),
                       'view_status': dict(view_status), 'pnp_status': dict(pnp_status), 'returns_before_decimation': totals}
    return result


def check_profiles(window):
    fit = read(window / 'fit.json')
    assert digest(window / 'pairs_train.npz') == fit['train_pairs_sha256']
    profiles = defaultdict(list)
    for row in rows(window / 'extrinsic_time_sweep.csv'):
        if row['stage'] in ('clock_fixed_direction', 'clock_profile_rotation_refit'):
            profiles[(row['stage'], row['hypothesis'])].append((float(row['offset_seconds']), float(row['train_so3_p50_deg'])))
    result = {}
    for key, measurements in profiles.items():
        if len(measurements) < 10:
            continue
        best_s, err = min(measurements, key=lambda pair: pair[1])
        inside = [s for s, e in measurements if e <= err + .2]
        expected = fit['fixed_direction_profile'][key[1]] if key[0] == 'clock_fixed_direction' else fit['profile_with_rotation_refit']
        width = (max(inside) - min(inside)) * 1000
        assert np.allclose([best_s, err, width], [expected['best_s'], expected['best_median_deg'], expected['near_optimal_full_width_ms']])
        result['/'.join(key)] = {'best_ms': best_s * 1000, 'best_rotation_p50_deg': err, 'near_optimal_width_ms': width,
                                 'at_search_boundary': best_s in (measurements[0][0], measurements[-1][0])}
    return result


def cross_motions(root):
    cross = read(root / 'cross_check.json')
    groups = defaultdict(list)
    for row in rows(root / 'relative_motion_validation.csv'):
        groups[row['window'], row['image_pair_partition'], row['arm']].append(row)
    for (window, partition, arm), pairs in groups.items():
        expected = cross['reference_pair_errors'][window][partition]
        supported = [row for row in pairs if row['all_arms_common_support'] == 'True']
        assert len(pairs) == expected['pairs'] and len(supported) == expected['common']
        for k, stat in (('relative_so3_err_deg', 'r_error_deg_min_p50_p90_p95_max'),
                         ('signed_direction_err_deg', 'translation_direction_deg_min_p50_p90_p95_max')):
            assert percentiles([float(row[k]) for row in supported], (0, 50, 90, 95, 100)) == expected['arms'][arm][stat]
    return {'groups': len(groups), 'rows': sum(map(len, groups.values())),
            'C_cross_window_diagnostic': cross['C_cross_window_diagnostic'], 'C_chain_to_E_passed': cross['C_chain_to_E_passed']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    result = {'run': args.root.name}
    for name in ('high', 'low'):
        window = args.root / name
        inputs = {Path(path): sha for sha, path in (line.split('  ', 1) for line in (window / 'inputs.sha256').read_text().splitlines())}
        hashes = {path.name: digest(path) for path, sha in inputs.items() if path.name in
                  ('raw.bag', 'info.bag', 'consumer_topics.bag', 'calibration.yaml', 'resolved_params.yaml')}
        assert all(hashes[path.name] == sha for path, sha in inputs.items() if path.name in hashes)
        raw, transforms = timing(window, inputs)
        reference = next(path.parent.parent for path in inputs if path.name == 'frames.csv')
        split, holdout = partitions(window, reference)
        spec = check_transforms(window, inputs)
        result[name] = {'hashes': hashes, 'timing': raw, 'coordinate_chain': spec, 'split': split,
                        'profiles': check_profiles(window), 'binding': binding(window, holdout, transforms[0])}
    result['cross_motion'] = cross_motions(args.root)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
