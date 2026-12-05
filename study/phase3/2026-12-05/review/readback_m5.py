"""Rebuild the M5 score and paired intervals from per-arm integer blocks."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from readback_p1 import digest, read, rows

HISTORY_4M = Path(__file__).resolve().parents[3] / 'phase2/2026-12-01/M5_mesh/confidence_intervals/paired_deltas.csv'


def load_old(old, receipt):
    source = old / 'results/arms'
    paths = list(source.glob('*.npz'))
    assert len(paths) == 32
    blocks = set()
    for path in paths:
        assert digest(path) == receipt['historical_arm_artifacts'][path.name]['sha256']
        with np.load(path) as a:
            blocks.update(a['pred_id'].tolist())
            blocks.update(a['scan_id'].tolist())
    assert len(blocks) == 355
    return blocks


def compute_f(p, r):
    return np.divide(2 * p * r, p + r, out=np.zeros_like(p, dtype='f8'), where=p+r > 0)


def arm_data(metadata, arm_path, reference_count):
    score = read(arm_path)
    points = {direction: score[key] for direction, key in (('pred', 'predicted_voxels'), ('scan', 'scan_voxels'))}
    assert points['scan'] == 6251918
    assert points['pred'] <= score['cropped_samples'] <= score['budget']
    block_path = arm_path.parent / score['blocks_npz']
    if 'blocks_sha256' in score:
        assert digest(block_path) == score['blocks_sha256']
        assert score['frozen_reference_sha256'] == metadata['frozen_reference'][0]['sha256']
    data = {}
    with np.load(block_path, allow_pickle=False) as block:
        for kind, metric in (('pred', 'precision'), ('scan', 'recall')):
            ids, totals, hits, hist = [block[kind + '_' + key] for key in ('id', 'count', 'hits', 'hist')]
            assert (np.diff(ids) > 0).all() and (totals > 0).all()
            assert np.array_equal(hist.sum(axis=1, dtype='i8'), totals)
            assert np.array_equal(np.cumsum(hist[:, :20], axis=1, dtype='i8')[:, [4, 9, 19]], hits)
            assert totals.sum(dtype='i8') == points[kind]
            if kind == 'scan':
                np.testing.assert_array_equal(ids, reference_count[0])
                np.testing.assert_array_equal(totals, reference_count[1])
            for i, mm in enumerate((5, 10, 20)):
                n = int(hits[:, i].sum(dtype='i8'))
                assert n == score[f'{metric}_hits_{mm}mm']
                assert n / points[kind] == score[f'{metric}_{mm}mm']
            data[kind] = (ids, np.column_stack((totals, hits)).astype('i8'))
    p = np.array([score[f'precision_{mm}mm'] for mm in (5, 10, 20)])
    r = np.array([score[f'recall_{mm}mm'] for mm in (5, 10, 20)])
    np.testing.assert_array_equal(compute_f(p, r), [score[f'fscore_{mm}mm'] for mm in (5, 10, 20)])
    return score, data


def bootstrap(records, universe, budgets=(4_000_000, 8_000_000, 16_000_000)):
    m = len(universe)
    rng = np.random.default_rng(20261202)
    weights = rng.multinomial(m, np.repeat(1 / m, m), size=2000)
    assert (weights.sum(axis=1) == m).all()
    report = {}
    for budget in budgets:
        official = {k: np.zeros((3, 3)) for k in ('base_60k', 'base_120k')}
        simulated = {k: np.zeros((3, 2000, 3)) for k in official}
        for i, seed in enumerate((42, 31415, 20261201)):
            for mesh in official:
                arm, stats = records[mesh, budget, seed]
                official[mesh][i] = [arm[f'fscore_{mm}mm'] for mm in (5, 10, 20)]
                rates = []
                for name in ('pred', 'scan'):
                    x = np.zeros((m, 4), dtype='i8')
                    ids, columns = stats[name]
                    x[np.searchsorted(universe, ids)] = columns
                    totals = np.einsum('rc,cv->rv', weights, x, optimize=False)
                    assert totals.dtype == np.int64 and (totals[:, 0] > 0).all()
                    rates.append(totals[:, 1:] / totals[:, :1])
                simulated[mesh][i] = compute_f(*rates)
        exact_pairs = official['base_120k'] - official['base_60k']
        simulated_pairs = (simulated['base_120k'] - simulated['base_60k']).mean(axis=0)
        report[budget] = {mm: {'mean_fscore_by_mesh': {mesh: float(v[:, k].mean()) for mesh, v in official.items()},
                               'sample_sd_by_mesh': {mesh: float(v[:, k].std(ddof=1)) for mesh, v in official.items()},
                               'paired_mean': float(exact_pairs[:, k].mean()), 'paired_seeds': exact_pairs[:, k].tolist(),
                               '95_percent_spatial_interval': np.quantile(simulated_pairs[:, k], [.025, .975]).tolist()}
                          for k, mm in enumerate((5, 10, 20))}
    return report


def confirm_intervals(computed, saved):
    matched = 0
    for row in rows(saved):
        budget = int(row['budget'])
        if budget not in computed or row['metric'] not in ('fscore_5mm', 'fscore_10mm', 'fscore_20mm'):
            continue
        mm = int(row['metric'].split('_')[1].removesuffix('mm'))
        ours = computed[budget][mm]
        np.testing.assert_allclose([ours['paired_mean'], *ours['95_percent_spatial_interval']],
                                   [float(row[k]) for k in ('delta_120k_minus_60k', 'spatial_delta_ci95_low',
                                                            'spatial_delta_ci95_high')], atol=1e-12, rtol=0)
        matched += 1
    assert matched == len(computed) * 3


def evaluate_decision(derived, saved):
    high = (derived[8_000_000], derived[16_000_000])
    decisions = {}
    for mm in (5, 10, 20):
        intervals = [budget[mm]['95_percent_spatial_interval'] for budget in high]
        signs = [1 if lo > 0 else -1 if hi < 0 else 0 for lo, hi in intervals]
        replicate_signs = [int(np.sign(delta)) for stage in high for delta in stage[mm]['paired_seeds']]
        declared = saved['ranking'][str(mm)]
        assert signs == declared['interval_signs_8M_16M']
        stable = len(set(signs + replicate_signs)) == 1 and signs[0] != 0
        name = '120k_stable' if stable and signs[0] > 0 else '60k_stable' if stable else (
            'inconclusive_at_16M' if not signs[-1] else '16M_interval_sign_only')
        assert name == declared['classification']
        decisions[mm] = name
    change_f5 = {key: high[1][5]['mean_fscore_by_mesh'][key] - low_score
                 for key, low_score in high[0][5]['mean_fscore_by_mesh'].items()}
    actual_tolerance = any(abs(delta) > .001 for delta in change_f5.values())
    assert actual_tolerance == saved['F5_above_tolerance_in_at_least_one_mesh']
    return {'ranking': decisions, 'F5_change_times_100': {k: 100 * v for k, v in change_f5.items()},
            'F5_above_0_10_percentage_point_tolerance': actual_tolerance}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('old', type=Path)
    p.add_argument('--partial', action='store_true')
    p.add_argument('--compare-summary', type=Path)
    args = p.parse_args()
    new, old = args.run, args.old
    meta = read(new / 'results/M5_inputs.json')
    old_meta = read(old / 'results/M5_inputs.json')
    receipt = read(new / 'preflight.json')
    for key in ('inputs', 'work_to_scan', 'work_to_scan_scale', 'voxel_m', 'block_m', 'block_origin_scan_m', 'exact_nn', 'mesh_identity'):
        assert meta[key] == old_meta[key]
    for path in receipt['frozen_inputs'].values():
        assert digest(Path(path['path'])) == path['sha256']
    scan_cache, block_cache = (Path(item['path']) for item in meta['frozen_reference'])
    for path in meta['frozen_reference']:
        assert digest(Path(path['path'])) == path['sha256']
    xyz = np.load(scan_cache, mmap_mode='r', allow_pickle=False)
    assert xyz.shape == (6251918, 3) and xyz.dtype == np.float64
    with np.load(block_cache, allow_pickle=False) as block:
        ids, counts = block['ids'], np.bincount(block['inverse'])
    assert counts.sum() == len(xyz)
    previous_universe = load_old(old, receipt)
    universe = set(previous_universe)
    records = {}
    old_arms = sorted((old / 'results/arms').glob('*_area_4000000_*.json'))
    new_arms = sorted((new / 'results/arms').glob('*.json'))
    assert len(old_arms) == 6 and (args.partial or len(new_arms) == 12)
    for path in old_arms + new_arms:
        if path in old_arms:
            assert digest(path) == receipt['historical_arm_artifacts'][path.name]['sha256']
        arm, data = arm_data(meta, path, (ids, counts))
        key = tuple(arm[k] for k in ('mesh', 'budget', 'seed'))
        assert key not in records
        records[key] = arm, data
        for indices, _ in data.values():
            universe.update(indices.tolist())
    observed = dict(sorted(Counter(k[1] for k in records).items()))
    info = {'historical_bootstrap_blocks': len(previous_universe), 'common_bootstrap_blocks': len(universe),
            'scan_occupied_blocks': len(ids), 'arms_checked_by_budget': observed,
            'arm_full_cloud_fscore': {'/'.join(map(str, k)): [score[f'fscore_{t}mm'] for t in (5, 10, 20)]
                                      for k, (score, _) in records.items()}}
    previous_intervals = bootstrap(records, np.array(sorted(previous_universe), dtype='i8'), budgets=(4_000_000,))
    confirm_intervals(previous_intervals, HISTORY_4M)
    info['historical_4m_intervals_with_original_domain'] = previous_intervals[4_000_000]
    complete_budgets = tuple(budget for budget, count in observed.items() if count == 6)
    info['paired_bootstrap'] = bootstrap(records, np.array(sorted(universe), dtype='i8'), complete_budgets)
    if not args.partial:
        if args.compare_summary:
            confirm_intervals(info['paired_bootstrap'], args.compare_summary / 'paired_deltas.csv')
            saved = read(args.compare_summary / 'bootstrap_readback_and_decision.json')
            assert len(universe) == saved['common_blocks'] and len(previous_universe) == saved['historic_blocks_retained']
            info['implementation_intervals_matched'] = True
            info['decision'] = evaluate_decision(info['paired_bootstrap'], saved)
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
