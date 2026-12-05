"""Independently verify the Windsor partition and reopen the A and B models."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pycolmap as pc

from readback_p1 import digest, percentiles, read, rows


def verify_frames(a, run):
    v = read(run / 'frozen_input_receipt.json')
    s = read(run / 'training_selection.json')
    for rel in ('windsor.mp4', 'frame_manifest.csv', 'extract/decoded_scan.npz', 'extract/candidates.csv'):
        assert digest(a / rel) == v['files_sha256'][rel]
    for rel, sha in s['algorithm_outputs_sha256'].items():
        assert digest(run / rel) == sha
    assert read(run / 'B/source_manifest.json')['phase3_selection_sha256'] == digest(run / 'training_selection.json')
    historical = rows(a / 'frame_manifest.csv')
    dev = {int(row['pts_bin']): (int(row['source_frame_index']), int(row['source_pts']), row['sfm_rgb_sha256'])
           for row in historical if row['split'] == 'holdout'}
    assert sorted(dev) == list(range(7, 176, 8))
    candidate_rows, training_bins = rows(run / 'candidate_manifest.csv'), defaultdict(list)
    with np.load(a / 'extract/decoded_scan.npz') as scan:
        pts = scan['pts']
        scores = scan['scores']
        assert str(scan['time_base']) == '1/12288'
    packet_pts = [int(packet['pts']) for packet in read(run / 'ffprobe_packets.json')['packets']]
    assert len(pts) == 3400 and packet_pts == list(pts)
    for row in rows(a / 'extract/candidates.csv'):
        i, point, bin_id = (int(row[key]) for key in ('source_frame', 'pts', 'bin'))
        assert pts[i] == point and scores[i] == float(row['laplacian_variance'])
        if bin_id not in dev:
            training_bins[bin_id].append((i, point, scores[i]))
    top3 = {(bin_id, ordinal, i, point, score)
            for bin_id, frames in training_bins.items()
            for ordinal, (i, point, score) in enumerate(sorted(frames, key=lambda x: (-x[2], x[1]))[:3], start=1)}
    assert len(top3) == len(candidate_rows) == 462
    assert top3 == {(int(row['pts_bin']), int(row['sharpness_rank']), int(row['frame_id']), int(row['pts']), float(row['sharpness']))
                    for row in candidate_rows}
    by_frame = {int(row['frame_id']): row for row in candidate_rows}
    for row in rows(run / 'candidate_pairs.csv'):
        assert int(row['from_frame']) in by_frame and int(row['to_frame']) in by_frame
    a_dev = {int(row['pts_bin']): row for row in historical if row['split'] == 'holdout'}
    for labels, folder in [('A', a), ('B', run / 'B')]:
        selected = read(folder / 'selected_source_frames.json')['rows']
        assert [int(row['pts_bin']) for row in selected] == list(range(176))
        assert {int(row['pts_bin']): (int(row['frame_id']), int(row['pts']), row['sfm_image_sha256'])
                for row in selected if row['frozen_split'] == 'holdout'} == dev
        train_rows = [row for row in selected if row['frozen_split'] == 'train']
        assert [int(row['frame_id']) for row in train_rows] == s[f'training_frames_{labels}']
        for row in selected if labels == 'B' else [selected[k] for k in dev]:
            assert digest(Path(row['path'])) == row['sfm_image_sha256']
            if row['frozen_split'] == 'train':
                assert row['sfm_image_sha256'] == by_frame[int(row['frame_id'])]['source_jpeg_sha256']
            else:
                assert row['sfm_image_sha256'] == a_dev[int(row['pts_bin'])]['sfm_rgb_sha256']
    return {'all_source_pts_count': len(pts), 'development_bins': sorted(dev),
            'development': dict(sorted(dev.items())), 'train_bins': len(training_bins), 'train_candidates': len(top3),
            'changed_train_views': sum(a != b for a, b in zip(s['training_frames_A'], s['training_frames_B'], strict=True))}


def metrics(folder):
    plan = read(folder / 'selected_source_frames.json')['rows']
    reconstruction = pc.Reconstruction(folder / 'camera/shared')
    cams = {int(Path(reconstruction.image(i).name).stem): reconstruction.image(i)
            for i in reconstruction.reg_image_ids()}
    points = reconstruction.points3D
    observations = {index: np.array([p.point3D_id for p in camera.get_observation_points2D()], dtype='i8')
                    for index, camera in cams.items()}
    centers = {index: camera.projection_center() for index, camera in cams.items()}
    sizes, angles, steps = [], [], []
    for prev, nxt in zip(plan[:-1], plan[1:]):
        i, j = prev['frame_id'], nxt['frame_id']
        if i not in cams or j not in cams:
            sizes.append(0)
            angles.append(0.)
            continue
        shared = np.intersect1d(observations[i], observations[j])
        sizes.append(len(shared))
        steps.append(np.linalg.norm(centers[i] - centers[j]))
        if len(shared):
            xyz = np.array([points[int(key)].xyz for key in shared])
            left, right = xyz - centers[i], xyz - centers[j]
            theta = np.degrees(np.arctan2(np.linalg.norm(np.cross(left, right), axis=1), (left * right).sum(axis=1)))
            angles.append(float(np.median(theta)))
        else:
            angles.append(0.)
    total_residual, total_obs = 0., 0
    for index, view in cams.items():
        observed = view.get_observation_points2D()
        world_xyz = np.array([points[int(key)].xyz for key in observations[index]])
        projection = view.camera.img_from_cam(view.cam_from_world() * world_xyz)
        reprojection = np.linalg.norm(projection - np.asarray([p.xy for p in observed]), axis=1)
        total_residual += float(reprojection.sum())
        total_obs += len(reprojection)
    lengths = [p.track.length() for p in points.values()]
    assert sum(lengths) == total_obs
    return {'registered': len(cams), 'dev_registered': sum(row['frame_id'] in cams and row['frozen_split'] == 'holdout' for row in plan),
            'edges': len(angles), 'low_or_unsupported_edges': sum(angle < .5 for angle in angles),
            'edge_angle_deg_p10_p50': percentiles(angles, (10, 50)), 'shared_tracks_p10_p50': percentiles(sizes, (10, 50)),
            'sparse_points': len(points), 'sparse_observations': total_obs,
            'sparse_track_length_p10_p50_p90': percentiles(lengths, (10, 50, 90)),
            'weighted_reproj_mean_px': total_residual / total_obs, 'max_relative_step': float(np.max(steps) / np.median(steps))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    args = p.parse_args()
    root = args.run
    a = Path(read(root / 'frozen_input_receipt.json')['source'])
    report = {'frozen_inputs': verify_frames(a, root), 'sparse_models': {arm: metrics(folder)
              for arm, folder in [('A', a), ('B', root / 'B')]}}
    A, B = report['sparse_models'].values()
    recorded = read(root / 'comparison/camera_gate.json')
    for arm, rec in report['sparse_models'].items():
        expected = recorded[arm]
        edges = expected['edge_groups']['all']
        assert rec['registered'] == expected['registered_frames'] and rec['dev_registered'] == expected['registered_development_frames']
        assert rec['low_or_unsupported_edges'] == edges['low_parallax_or_failure_edges']
        assert rec['shared_tracks_p10_p50'] == [edges['shared_sparse_tracks'][k] for k in ('p10', 'p50')]
        assert rec['sparse_points'] == expected['sparse_points'] and rec['sparse_observations'] == expected['sparse_observations']
        np.testing.assert_allclose(rec['weighted_reproj_mean_px'], expected['observation_reprojection_px']['mean'], atol=1e-12, rtol=0)
        np.testing.assert_allclose(rec['edge_angle_deg_p10_p50'], [edges['effective_median_shared_ray_angle_deg'][k]
                                                                for k in ('p10', 'p50')], atol=1e-10, rtol=0)
    a_tracks, b_tracks = np.array(A['shared_tracks_p10_p50']), np.array(B['shared_tracks_p10_p50'])
    ratios = b_tracks / a_tracks
    report['adjacent_tracks_change_pct'] = (100*(ratios-1)).tolist()
    report['track_gate'] = bool(np.min(ratios) >= .95 and np.max(ratios) >= 1.05)
    assert report['track_gate'] == recorded['checks']['adjacent_track_improvement_and_retention']
    report['stated_decision'] = recorded['decision']
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
