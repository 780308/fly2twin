"""Publish fixed-view results, numerical gates, source observability and paired video."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageOps
import numpy as np

from evaluate import WALK, model_root, old_root, region_box
from prepare import HERE, REPO, identity, read_json, write_json, write_rows
from presentation_video import executable


def read_rows(path):
    with path.open(newline='') as source:
        return list(csv.DictReader(source))


def average(rows, metrics):
    return {key: float(np.mean([float(row[key]) for row in rows])) for key in metrics}


def observed_tracks(run, input_receipt):
    selected = {number for region in input_receipt['candidates'].values() for number in region['selected']}
    fixed = read_json(old_root(run) / 'S80/input/views.json')
    old_names = {view['name'] for view in fixed if view['split'] == 'train'}
    extra_names = {f'left_{number:06d}' for number in selected}
    cameras = read_json(input_receipt['bundle']['path'])['cameras']
    counts = Counter()
    added_counts = Counter()
    for camera in cameras:
        if camera['frame_id'] in old_names:
            counts.update(set(camera['visible_point_ids']))
        elif camera['frame_id'] in extra_names:
            added_counts.update(set(camera['visible_point_ids']))
    more = counts + added_counts
    cards = read_json(run / 'candidate_tracks.json')
    target_tracks = {identifier for card in cards if card['frame'] in selected for identifier in card['track_ids']}
    return dict(old_unique_tracks=len(counts), new_unique_tracks=len(more),
                extra_only_unique_tracks=len(added_counts.keys() - counts.keys()),
                old_tracks_supported_by_at_least_two_train_views=sum(n >= 2 for n in counts.values()),
                new_tracks_supported_by_at_least_two_train_views=sum(n >= 2 for n in more.values()),
                parking_candidate_roi_tracks_with_local_A0_anchor_support=len(target_tracks),
                direct_new_frame_count=len(selected))


def gate_for_seed(summary, added_arms, seed):
    baseline, treatment = (summary[f'{arm}_s{seed}'] for arm in ('A0', 'A2'))
    region_pct_change = {}
    for region in WALK:
        a, b = (row['roi'][region]['rgb_mae'] for row in (baseline, treatment))
        region_pct_change[region] = 100 * (b - a) / a
    psnr = treatment['views']['all']['psnr'] - baseline['views']['all']['psnr']
    lpips = treatment['views']['all']['lpips_alex'] - baseline['views']['all']['lpips_alex']
    passes = [region for region, delta in region_pct_change.items()
              if added_arms[region]['selected'] and delta <= -5
              and all(result <= 5 for other, result in region_pct_change.items() if other != region)
              and lpips <= .01 and psnr >= -.25]
    return dict(roi_mae_relative_pct=region_pct_change, psnr_delta_db=psnr, lpips_delta=lpips,
                passing_target_regions=passes, quantitative_gate_pass=bool(passes))


def summarize(run, report):
    receipt = read_json(run / 'input_receipt.json')
    geometry = read_json(REPO / 'study/phase4/2026-12-08/S_s20/geometry_receipt.json')
    selected = {index for item in receipt["candidates"].values() for index in item["selected"]}
    train_metrics = ('psnr', 'ssim', 'lpips_alex', 'rgb_mae', 'low_alpha_pct', 'point_hit_pct')
    all_views, all_rois, arm_summary = [], [], {}
    for arm in ('A0_s42', 'A1_s42', 'A2_s42', 'A0_s43', 'A2_s43', 'A3_s42', 'A3_s43'):
        rows_path = run / arm / 'fixed/per_view.csv'
        if not rows_path.is_file():
            continue
        rows = read_rows(rows_path)
        rois = read_rows(rows_path.with_name('roi.csv'))
        all_views.extend(rows)
        all_rois.extend(rois)
        root = model_root(run, arm)
        stats = read_json(root / 'train/train_stats.json')
        priors = read_json(root / 'train/prior_pixels.json')
        visits = np.load(root / 'train/frame_sequence.npy', allow_pickle=False)
        geometry_label = 'S55' if arm == 'A1_s42' else 'S80'
        geom_data = geometry[geometry_label]
        depth_with_data = [int(value) for value in priors.values() if value > 0]
        asset_receipt = read_json(rows_path.with_name('receipt.json'))
        arm_summary[arm] = dict(
            views={group: dict(views=len(data), **average(data, train_metrics)) for group, data in (
                ('all', rows), ('early', rows[:4]), ('late', rows[4:]))},
            roi={region: dict(views=len(group), pixels=int(group[0]['valid_pixels']), **average(group, train_metrics))
                for region in WALK if (group := [row for row in rois if row['roi'] == region])},
            train=stats, depth_records=len(depth_with_data), original_rgb_updates=int(sum(int(index) not in selected for index in visits)),
            depth_supervised_updates=int(sum(priors[str(index)] >= 2 for index in visits)),
            train_depth_valid_pixels=sum(priors.values()),
            train_depth_observed_pixels=len(depth_with_data) * int(rows[0]['valid_pixels']),
            total_train_observed_pixels=stats['train_frames'] * int(rows[0]['valid_pixels']),
            native_depth_valid_pixels=geom_data['native_valid_pixels'], fused_points=geom_data['fused_points'],
            fusion_candidates=geom_data['eligible_stride4_pixels'], fusion_supported=geom_data['multiview_supported_pixels'],
            fixed_metric_parity=asset_receipt['historical_metric_parity_max_abs'],
            validation_receipt=identity(rows_path.with_name('receipt.json')),
        )
        arm_summary[arm]['new_rgb_updates'] = len(visits) - arm_summary[arm]['original_rgb_updates']
        if arm.startswith('A3'):
            arm_summary[arm].update(read_json(root / 'geometry_observability.json'))
    if not {'A0_s42', 'A1_s42', 'A2_s42'} <= arm_summary.keys():
        raise ValueError('Missing at least one required fixed-view comparison')
    write_rows(report / 'per_view_metrics.csv', all_views)
    write_rows(report / 'roi_metrics.csv', all_rois)
    gates = {'42': gate_for_seed(arm_summary, receipt['candidates'], 42)}
    if {'A0_s43', 'A2_s43'} <= arm_summary.keys():
        gates['43'] = gate_for_seed(arm_summary, receipt['candidates'], 43)
    second_passed = len(gates) == 2 and bool(set(gates['42']['passing_target_regions'])
                                          & set(gates['43']['passing_target_regions']))
    status = ('eligible_after_visual_review' if second_passed else
              'awaiting_seed43_and_visual_review' if gates['42']['quantitative_gate_pass'] and len(gates) == 1 else
              'stopped_registered_gate')
    write_json(report / 'metrics_summary.json', dict(arms=arm_summary, geometry_and_rgb_tracks=observed_tracks(run, receipt),
               quantitative_gates=gates, a3_gate_status=status,
               projection_denominator='fixed 512×512 observed domain, one-pixel cross from fused input points',
               frame_groups='all=8, early=955–958, late=1049–1052, equal weight within group'))
    for seed, gate in gates.items():
        print(seed, gate)


def sheet(panels, filename, width=380, height=278):
    out = Image.new('RGB', (width * len(panels[0]), (height + 26) * len(panels)), '#141b20')
    draw = ImageDraw.Draw(out)
    for y, row in enumerate(panels):
        for x, (caption, image) in enumerate(row):
            pane = ImageOps.pad(image.convert('RGB'), (width - 6, height), color='#141b20')
            px, py = x * width, y * (height + 26)
            draw.text((px + 8, py + 7), caption, fill='white')
            out.paste(pane, (px + 3, py + 26))
    out.save(filename, quality=93)


def compare_walk(run, report):
    old = old_root(run) / 'S80/walkthrough'
    new = run / 'A2_s42/walkthrough'
    folders = {'A0': old, 'A2': new}
    proof = {arm: read_json(path / 'render_receipt.json') for arm, path in folders.items()}
    if proof['A0']['timeline']['sha256'] != proof['A2']['timeline']['sha256']:
        raise ValueError('Different camera trajectories in the paired walkthrough')
    count = proof['A0']['frame_count']
    if count != 1965 or count != proof['A2']['frame_count']:
        raise ValueError('Unexpected number of frozen route views')
    figures = report / 'figures'
    figures.mkdir(exist_ok=True)
    left, right = (read_rows(path / 'per_frame_quality.csv') for path in folders.values())
    if [row['record_ns'] for row in left] != [row['record_ns'] for row in right]:
        raise ValueError('UTC route clock changed')
    pairs = []
    for a, b in zip(left, right, strict=True):
        if any(a[k] != b[k] for k in ('frame', 'pts_s', 'left_anchor_id', 'right_anchor_id', 'anchor_gap_s')):
            raise ValueError('Route sample or anchor record changed')
        row = {key: a[key] for key in ('frame', 'pts_s', 'record_ns', 'left_anchor_id', 'right_anchor_id', 'anchor_gap_s')}
        for arm, source in [('A0', a), ('A2', b)]:
            for key in ('alpha_below_0_1_fraction', 'mean_alpha_in_domain', 'mean_rgb_change_8bit'):
                row[f'{arm}_{key}'] = source[key]
        pairs.append(row)
    write_rows(run / 'paired_walkthrough_metrics.csv', pairs)

    # Review files carry neutral labels. Mapping accompanies the interpretation receipt.
    comparison = dict(focus={}, blind_labels={'model X': 'A2', 'model Y': 'A0'})
    for region, index in WALK.items():
        path = {'A0': ('parking_08_70' if region == 'parking' else 'ground_60_83'), 'A2': region}
        items = {}
        y, x = region_box(region, 1024, 1024)
        mask = np.asarray(Image.open(proof['A0']['mask_sources'][0]['path']))[y, x] > 0
        for arm, root in folders.items():
            decoded = Image.open(root / 'samples/decoded' / f'frame_{index:04d}.png').convert('RGB')
            alpha = np.asarray(Image.open(root / 'samples' / f'{path[arm]}_{index:04d}_alpha.png'))[y, x]
            crop = Image.fromarray(np.asarray(decoded)[y, x])
            items[arm] = dict(decoded=decoded, crop=crop, mean_alpha=float(alpha[mask].mean() / 255),
                              low_alpha_pct=100 * float((alpha[mask] < 26).mean()))
        comparison['focus'][region] = dict(**pairs[index], roi_pixels=int(mask.sum()), paired_rgb_mae_8bit=float(
                np.abs(np.asarray(items['A0']['crop'], dtype=np.int16) - np.asarray(items['A2']['crop'], dtype=np.int16))[mask].mean()),
            models={arm: {key: data[key] for key in ('mean_alpha', 'low_alpha_pct')} for arm, data in items.items()})
        sheet([[('Model X: full', items['A2']['decoded']), ('Model Y: full', items['A0']['decoded'])],
               [('Model X: fixed crop', items['A2']['crop']), ('Model Y: fixed crop', items['A0']['crop'])]],
               figures / f'walk_{region}.jpg')
        indexes = range(955, 959) if region == 'parking' else range(1049, 1053)
        for i in (min(indexes), min(indexes) + 1):
            images = [Image.open(run / arm / 'fixed' / f'{i}_{label}.png').convert('RGB')
                      for arm, label in [('A0_s42', 'target'), ('A0_s42', 'render'), ('A2_s42', 'render')]]
            yy, xx = region_box(region, 512, 512)
            names = (f'Fixed RGB #{i}', 'A0', 'A2')
            sheet([list(zip(names, images, strict=True)),
                   [(title + ' crop', Image.fromarray(np.asarray(im)[yy, xx]))
                    for title, im in zip(names, images, strict=True)]], figures / f'fixed_{i}.jpg')

    tools = {name: executable(None, name) for name in ('ffmpeg', 'ffprobe')}
    movie = run / 'paired_walkthrough.mp4'
    add_label = lambda index, label: (
        f'[{index}:v]drawtext=text={label}:fontsize=30:fontcolor=white:box=1:boxcolor=black@0.8:'
        f'boxborderw=8:x=20:y=20[out{index}]')
    filters = ';'.join([add_label(0, 'A0 - 80 RGB + 80 Depth'), add_label(1, 'A2 - 84 RGB + 80 Depth'),
                        '[out0][out1]hstack=inputs=2[v]'])
    command = [tools['ffmpeg'], '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
               '-i', proof['A0']['video']['path'], '-i', proof['A2']['video']['path'],
               '-filter_complex_threads', '2', '-filter_complex', filters, '-map', '[v]',
               '-an', '-c:v', 'libx264', '-threads', '3', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', str(movie)]
    subprocess.run(command, check=True)
    probe = json.loads(subprocess.check_output([tools['ffprobe'], '-v', 'error', '-show_streams',
                                                '-of', 'json', str(movie)], text=True))
    stream, = probe['streams']
    if (stream['codec_name'], stream['width'], stream['height'], stream['avg_frame_rate'],
            int(stream['nb_frames'])) != ('h264', 2048, 1024, '30/1', count):
        raise ValueError('Unexpected paired video configuration')
    decoded = subprocess.check_output([tools['ffmpeg'], '-hide_banner', '-loglevel', 'error', '-xerror', '-nostdin',
                                       '-threads', '2', '-i', str(movie), '-map', '0:v:0', '-progress', 'pipe:1',
                                       '-nostats', '-f', 'null', '-'], text=True)
    progress = dict(line.split('=', 1) for line in decoded.splitlines() if '=' in line)
    if (progress['progress'], int(progress['frame'])) != ('end', count):
        raise RuntimeError('Paired video full decode failed')
    comparison.update(arms={arm: {
        'render_receipt': identity(root / 'render_receipt.json'), 'decode_receipt': identity(root / 'decode_receipt.json'),
        'means': average(rows[1:], ('mean_alpha_in_domain', 'mean_rgb_change_8bit', 'alpha_below_0_1_fraction')),
        'mean_low_alpha_fraction': proof[arm]['diagnostics']['mean_low_alpha_fraction'],
        'worst_alpha_frame': proof[arm]['diagnostics']['worst_alpha_frame'],
        'duplicate_raw_rgb_frame_count': proof[arm]['diagnostics']['duplicate_raw_rgb_frame_count'],
    } for (arm, root), rows in zip(folders.items(), (left, right), strict=True)},
        trajectory=proof['A2']['timeline'], video=identity(movie), encode_command=command, probe=probe,
        full_decode=progress, paired_walkthrough_metrics=identity(run / 'paired_walkthrough_metrics.csv'))
    write_json(report / 'paired_walkthrough_receipt.json', comparison)
    print('Paired walkthrough fully decoded:', movie, count, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fixed', 'walkthrough'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=HERE)
    args = parser.parse_args()
    args.report.mkdir(parents=True, exist_ok=True)
    {'fixed': summarize, 'walkthrough': compare_walk}[args.stage](args.run.resolve(), args.report.resolve())
