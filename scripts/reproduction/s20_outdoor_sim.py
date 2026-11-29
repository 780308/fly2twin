"""Audit the frozen S20 outdoor sandbox and its closed-loop replay."""

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.spatial import cKDTree
import torch

from recon.io.common import digest
from recon.sim.cli import _load
from recon.sim.flight import DepthRenderer
from recon.sim.outdoor import domain_state
from recon.sim.outdoor_flight import segment_status


def quantiles(values):
    return dict(zip(('min', 'p50', 'p95', 'max'), np.quantile(values, [0., .5, .95, 1.]).tolist()))


def candidate_registration(vendor_path, poses, training):
    """Fit exploratory Sim(3) to the vendor positions, without using it to change the scene."""
    raw = np.loadtxt(vendor_path)
    raw = raw[np.argsort(raw[:, 0], kind='stable')]
    stamps, indices = np.unique(raw[:, 0], return_index=True)
    position = raw[indices, 1:4]
    times = poses['timestamp_ns'].astype(np.float64) * 1e-9
    right = np.searchsorted(stamps, times)
    if right.min() == 0 or right.max() == len(stamps):
        raise ValueError('Timestamp interpolation would extrapolate vendor pose')
    nearest = np.minimum(stamps[right] - times, times - stamps[right - 1])
    vendor = np.stack([np.interp(times, stamps, position[:, i]) for i in range(3)], axis=1)
    capture = poses['c2w'][:, :3, 3]
    train_indices = np.flatnonzero(training)
    chron = train_indices[np.argsort(times[train_indices])]
    results = {}
    for key, fit in (('train_80', chron), ('first_60_train', chron[:60])):
        x0, y0 = capture[fit].mean(0), vendor[fit].mean(0)
        x, y = capture[fit] - x0, vendor[fit] - y0
        left, singular, right_t = np.linalg.svd(x.T @ y)
        signs = np.array([1., 1., np.linalg.det(right_t.T @ left.T)])
        rotation = right_t.T @ np.diag(signs) @ left.T
        scale = (singular @ signs) / np.square(x).sum()
        residual = np.linalg.norm((capture - x0) @ rotation.T * scale + y0 - vendor, axis=1)
        results[key] = dict(fit_count=len(fit), nominal_m_per_export_unit=float(scale),
                            vendor_positive_z_in_export=rotation[2].tolist(),
                            fit_residual_in_vendor_units=quantiles(residual[fit]),
                            all_residual_in_vendor_units=quantiles(residual),
                            test_pose_only_residual_in_vendor_units=quantiles(residual[~training]))
    return dict(status='exploratory_only', calibration_applied=False,
                source_archive='/data/jiangpeiyu/data/s20_realworld/室外1（原始数据）.tar',
                source_member='2026-07-30_14-30-39_3DGS/frame_pose.txt',
                vendor_pose_sha256=digest(vendor_path), raw_pose_rows=len(raw), distinct_timestamps=len(stamps),
                matches=len(times), timestamp_nearest_gap_s=quantiles(nearest),
                interpolation_bracket_s=quantiles(stamps[right] - stamps[right - 1]), fits=results,
                evidence_limit='Vendor frame origin, axes and timestamp alignment are unverified. '
                               'Single rigid similarity is unstable across temporal subsets. '
                               'Held-out pose centers are read solely for this diagnostic; no RGB or depth is read.')


def replay_audit(scene, pairs, arrays, summary, raw_points):
    rotation = scene['world_from_export'][:3, :3]
    back = scene['export_from_world']
    roundtrip = scene['points'] @ back[:3, :3].T + back[:3, 3]
    roundtrip_max = float(np.linalg.norm(roundtrip - raw_points, axis=1).max())
    assert len(raw_points) == int(scene['observed_count']) == len(scene['points'])
    assert roundtrip_max < 1e-6
    assert np.linalg.det(rotation) > 0
    assert np.array_equal(arrays['starts'], pairs['starts']) and np.array_equal(arrays['goals'], pairs['goals'])
    assert arrays['depth'].dtype == np.float32
    assert pairs['eligible_clear'] + pairs['eligible_blocked'] + pairs['rejected_unsupported_straight'] == pairs['proposals']
    assert np.all(scene['ground_supported'][scene['active_mask']])
    tree, renderer = cKDTree(scene['points']), DepthRenderer(scene['points'])
    rows = []
    for i, info in enumerate(summary['rows']):
        length = int(arrays['frame_count'][i])
        assert np.array_equal(arrays['valid'][i], np.arange(summary['steps']) < length)
        assert arrays['results'][i] == info['result'] and length == info['frames']
        p = arrays['p'][i, :length]
        assert np.array_equal(p[0], pairs['starts'][i])
        assert np.isfinite(p).all() and np.isfinite(arrays['depth'][i, :length]).all()
        assert np.allclose(np.linalg.norm(p - pairs['goals'][i], axis=1), arrays['distance'][i, :length])
        assert np.allclose(tree.query(p)[0], arrays['clearance'][i, :length])
        support, horizontal, height, active = domain_state(scene, p)
        assert np.array_equal(support, arrays['ground_supported'][i, :length])
        assert np.array_equal(active, arrays['active_valid'][i, :length])
        assert np.allclose(height, arrays['above_ground'][i, :length])
        assert active[:-1].all() and not arrays['collision'][i, :length - 1].any()
        route = pairs['path_points'][pairs['path_offsets'][i]:pairs['path_offsets'][i + 1]]
        if len(route):
            assert np.allclose(route[[0, -1]], [pairs['starts'][i], pairs['goals'][i]])
            assert domain_state(scene, route)[3].all()
            assert tree.query(route)[0].min() >= float(pairs['path_clearance_m']) - 1e-6
        for j in range(length):
            eye, matrix = renderer.camera_pose(p[j], arrays['R'][i, j], info['margin_m'])
            assert np.array_equal(eye, arrays['camera_eye'][i, j]) and np.array_equal(matrix, arrays['camera_R'][i, j])
            assert np.array_equal(renderer.render(eye, matrix), arrays['depth'][i, j])
            event, _, collision, outside, _ = segment_status(scene, tree, p[max(0, j - 1)], p[j], info['margin_m'])
            assert collision == arrays['collision'][i, j] and outside == arrays['outside'][i, j]
            if j == length - 1:
                result = event or ('success' if arrays['distance'][i, j] <= summary['reach_radius_m'] else 'timeout')
                assert info['result'] == result
                assert result != 'timeout' or length == summary['steps']
            else:
                assert event is None and arrays['distance'][i, j] > summary['reach_radius_m']
        depth = arrays['depth'][i, :length]
        no_hit = (depth < 0).mean(axis=(1, 2))
        rows.append(dict(index=i, valid_frames=length, replay_depth_recomputed_exactly=True,
                         missing_depth_fraction=quantiles(no_hit),
                         final_inside_horizontal=bool(horizontal[-1]),
                         final_ground_supported=bool(support[-1])))
    return dict(status='verified', replay_valid_frames=sum(r['valid_frames'] for r in rows),
                max_observed_point_roundtrip_error_export_units=roundtrip_max, episodes=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_run', type=Path)
    parser.add_argument('sim_run', type=Path)
    args = parser.parse_args()
    source, sim = args.source_run / 'export', args.sim_run
    from recon.sim.scene import load_cloud
    points, _ = load_cloud(source, require_meters=False)
    poses = _load(source / 'cameras.npz')
    views = json.loads((args.source_run / 'input' / 'views.json').read_text())
    train_ids = [v['id'] for v in views if v['split'] == 'train']
    split = np.isin(poses['frame_ids'], train_ids)
    scene, pairs, replay = (_load(sim / p) for p in ('scene.npz', 'pairs.npz', 'eval/episodes.npz'))
    summary = json.loads((sim / 'eval/summary.json').read_text())
    assert set(summary['scene']['ground_camera_ids']) == set(train_ids)
    assert not any(r['pair_kind'] != 'qualified' and not r['geometric_control']['pass_check'] for r in summary['rows'])
    calibration = candidate_registration(sim / 'vendor/outdoor1_frame_pose.txt', poses, split)
    (sim / 'candidate_metric_probe.json').write_text(json.dumps(calibration, indent=2, allow_nan=False) + '\n')
    audit = replay_audit(scene, pairs, replay, summary, points)
    artifacts = ('scene.npz', 'pairs.npz', 'prepare.json', 'pairs.json', 'eval/summary.json', 'eval/episodes.npz',
                 'ground_camera_ids.json', 'candidate_metric_probe.json')
    audit.update(artifacts={p: digest(sim / p) for p in artifacts},
                 environment=dict(python=platform.python_version(), numpy=np.__version__,
                                  scipy=scipy.__version__, torch=torch.__version__, device='CPU'))
    (sim / 'verification.json').write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n')
    print(f"Verified {len(audit['episodes'])} episodes, {audit['replay_valid_frames']} exact depth frames.")


if __name__ == '__main__':
    main()
