"""Report paired S20 RGB, support, and video differences with export identities."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

from prepare_ablation import REPO, diagnostics, identity, read_json, write_json, write_rows
import numpy as np
from PIL import Image, ImageOps
from presentation_video import executable


ARMS = ('S55', 'S80')
RGB_METRICS = ('psnr', 'ssim', 'lpips_alex', 'low_alpha_pct', 'strong_alpha_pct')
WALK_METRICS = ('alpha_below_0_1_fraction', 'central_alpha_below_0_1_fraction', 'mean_rgb_change_8bit')


def read_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def stats(values):
    return dict(mean=float(np.mean(values)), **dict(zip(('p10', 'median', 'p90'),
                                                       map(float, np.quantile(values, (.10, .50, .90))), strict=True)))


def frame_panel(run, output, frame):
    dest = [run / arm / 'paired_readback' for arm in ARMS]
    target = Image.open(dest[0] / f'{frame}_target.png')
    if not np.array_equal(np.asarray(target), np.asarray(Image.open(dest[1] / f'{frame}_target.png'))):
        raise ValueError(f'RGB target changed across arms for {frame}')
    labels = (('S55', dest[0]), ('S80', dest[1]))
    base = [(f'{frame} fixed target', target)]
    for arm, folder in labels:
        base += [(f'{arm} render', Image.open(folder / f'{frame}_render.png')),
                 (f'{arm} |RGB error| x3', Image.open(folder / f'{frame}_error.png'))]
    diagnostics.publish_sheet(output / f'figures/fixed_{frame}.jpg', [base])
    return base


def summarize_fixed(run, output):
    arm_configs = [read_json(run / arm / 'train/config.json') for arm in ARMS]
    if arm_configs[0] != arm_configs[1]:
        raise ValueError('Training configuration changed across arms')
    training_ids = [read_json(run / arm / 'train/run_identity.json') for arm in ARMS]
    train_sources = [{source['path']: source['sha256'] for source in receipt['code']} for receipt in training_ids]
    if train_sources[0] != train_sources[1]:
        raise ValueError('Training source code changed across arms')
    sequences = [np.load(run / arm / 'train/frame_sequence.npy', allow_pickle=False) for arm in ARMS]
    if len(sequences[0]) != 2000 or not np.array_equal(*sequences):
        raise ValueError('Actual training frame sequence changed across arms')
    depth_counts = [read_json(run / arm / 'train/prior_pixels.json') for arm in ARMS]
    if any(count != depth_counts[1][frame] for frame, count in depth_counts[0].items() if count):
        raise ValueError('A shared 512×512 prior mask changed before training')
    if [sum(value > 0 for value in counts.values()) for counts in depth_counts] != [55, 80]:
        raise ValueError('Unexpected number of prior-supported training views')
    for name in ('export/cameras.npz',):
        with np.load(run / ARMS[0] / name, allow_pickle=False) as x, np.load(run / ARMS[1] / name, allow_pickle=False) as y:
            if x.files != y.files or any(not np.array_equal(x[key], y[key]) for key in x.files):
                raise ValueError('Exported camera arrays changed across arms')
    rows = []
    sources = [read_rows(run / arm / 'paired_readback/per_view.csv') for arm in ARMS]
    geometry = {row['frame']: row for row in read_rows(output / 'point_projection.csv')}
    for a, b in zip(*sources, strict=True):
        if any(a[key] != b[key] for key in ('frame', 'valid_pixels', 'ssim_centers')):
            raise ValueError('Fixed evaluation camera, mask or metric denominator changed')
        projection = geometry[a['frame']]
        row = dict(frame=int(a['frame']), group=projection['group'], valid_pixels=int(a['valid_pixels']),
                   ssim_centers=int(a['ssim_centers']))
        for key in (*RGB_METRICS, 'point_hit_pct'):
            a_value, b_value = (float(a[key]), float(b[key])) if key in RGB_METRICS else (
                float(projection['S55_hit_pct']), float(projection['S80_hit_pct']))
            row.update({f'S55_{key}': a_value, f'S80_{key}': b_value, f'delta_{key}': b_value - a_value})
        rows.append(row)
    write_rows(output / 'paired_metrics.csv', rows)
    region_tables = [read_rows(run / arm / 'paired_readback/regions.csv') for arm in ARMS]
    regions = []
    for a, b in zip(*region_tables, strict=True):
        keys = ('frame', 'band', 'side', 'pixels', 'ssim_centers')
        if any(a[key] != b[key] for key in keys):
            raise ValueError('Region masks or denominator changed')
        row = {key: a[key] for key in keys}
        for key in ('psnr', 'ssim', 'rgb_mae', 'low_alpha_pct'):
            row.update({f'S55_{key}': float(a[key]), f'S80_{key}': float(b[key]),
                        f'delta_{key}': float(b[key]) - float(a[key])})
        regions.append(row)
    write_rows(output / 'paired_regions.csv', regions)

    worst = {arm: min(rows, key=lambda row: row[f'{arm}_psnr'])['frame'] for arm in ARMS}
    frame_panels = {frame: frame_panel(run, output, frame) for frame in sorted({955, 1050, *worst.values()})}
    for label, frame in (('early', 955), ('late', 1050)):
        # These two fixed image thirds show the upper-left/foreground deficits at the same locations.
        boxes = ((0, 0, 171, 171), (171, 342, 342, 512))
        tiles = [[(f'{title} {region}', picture.crop(box).resize((320, 320), Image.Resampling.NEAREST))
                  for title, picture in frame_panels[frame]] for region, box in zip(('upper left', 'lower center'), boxes, strict=True)]
        diagnostics.publish_sheet(output / f'figures/fixed_crop_{label}_{frame}.jpg', tiles)
    groups = {}
    for group, selected in (('all', rows), ('early', rows[:4]), ('late', rows[4:])):
        groups[group] = {key: {arm: stats([row[f'{arm}_{key}'] for row in selected])
                               for arm in (*ARMS, 'delta')} for key in (*RGB_METRICS, 'point_hit_pct')}
    runs = {}
    for arm, counts in zip(ARMS, depth_counts, strict=True):
        folder = run / arm
        progress = [json.loads(line) for line in (folder / 'process/train.log').read_text().splitlines()
                    if line.startswith('{"step":')]
        if [event['step'] for event in progress] != list(range(250, 2001, 250)):
            raise ValueError('Original training log is missing registered progress measurements')
        runs[arm] = dict(train=read_json(folder / 'train/train_stats.json'),
                         train_seconds_steps_251_to_2000=progress[-1]['seconds'] - progress[0]['seconds'],
                         region_and_rgb_readback=read_json(folder / 'paired_readback/summary.json'),
                         training_prior_valid_pixels=sum(counts.values()), worst_frame=worst[arm],
                         process={stage: identity(folder / f'process/{stage}.status') for stage in ('train', 'evaluate')},
                         device={stage: (folder / f'process/{stage}.gpu_before.csv').read_text().splitlines()[1]
                                 for stage in ('train', 'evaluate')},
                         artifacts={fname: identity(folder / fname) for fname in ('train/config.json', 'train/run_identity.json',
                            'train/frame_sequence.npy', 'train/topology_events.json', 'train/prior_pixels.json', 'train/final.pt',
                            'export/scene.json', 'export/cameras.npz', 'export/cloud.ply')})
    write_json(output / 'paired_fixed_receipt.json', dict(groups=groups, arms=runs, actual_frame_visits_identical=True,
        training_configs_identical=True, training_source_hashes_identical=True, frozen_camera_arrays_identical=True))


def summarize_walkthrough(run, output):
    paths = [run / arm / 'walkthrough' for arm in ARMS]
    receipts = [read_json(path / 'render_receipt.json') for path in paths]
    if receipts[0]['timeline']['sha256'] != receipts[1]['timeline']['sha256']:
        raise ValueError('Frozen walkthrough camera timeline changed across arms')
    historical = REPO / 'weekly/2026-11-29/downloads/walkthrough_cameras.npz'
    with np.load(historical, allow_pickle=False) as old, np.load(paths[0] / 'timeline.npz', allow_pickle=False) as new:
        if set(old.files) != set(new.files) or any(not np.array_equal(old[key], new[key]) for key in old.files):
            raise ValueError('Walkthrough poses, intrinsics or timeline changed from the Week 48 cameras')
    tables = [read_rows(path / 'per_frame_quality.csv') for path in paths]
    numbers = []
    for a, b in zip(*tables, strict=True):
        keys = ('frame', 'pts_s', 'left_anchor_id', 'right_anchor_id', 'anchor_gap_s', 'nearest_train_id',
                'nearest_train_distance_scene_unit', 'nearest_train_rotation_deg', 'within_capture_corridor')
        if any(a[key] != b[key] for key in keys):
            raise ValueError('Walkthrough row route identity changed')
        row = {key: a[key] for key in keys}
        for key in WALK_METRICS:
            if not a[key]:
                if not b[key] and int(a['frame']) == 0:
                    row.update({f'{arm}_{key}': None for arm in (*ARMS, 'delta')})
                    continue
                raise ValueError('Unexpected empty walkthrough metric for nonzero frame')
            row.update({f'S55_{key}': float(a[key]), f'S80_{key}': float(b[key]), f'delta_{key}': float(b[key]) - float(a[key])})
        numbers.append(row)
    write_rows(run / 'paired_walkthrough.csv', numbers)
    focus = {}
    observed = np.asarray(Image.open(receipts[0]['mask_sources'][0]['path']).convert('L')) > 0
    for label in receipts[0]['focus']:
        frame = receipts[0]['focus'][label]['frame']
        paired = []
        crop = (0, 512, 1024, 1024) if label.startswith('ground') else (256, 128, 960, 760)
        x0, y0, x1, y1 = crop
        area = np.s_[y0:y1, x0:x1]
        crop_domain = observed[area]
        decoded_crops = []
        focus_row = dict(numbers[frame], crop_xyxy=list(crop), valid_crop_pixels=int(crop_domain.sum()))
        for arm, path in zip(ARMS, paths, strict=True):
            decoded = Image.open(path / 'samples/decoded' / f'frame_{frame:04d}.png')
            alpha = Image.open(path / 'samples' / f'{label}_{frame:04d}_alpha.png')
            weak = (np.asarray(alpha) < 26) & observed
            focus_row[f'{arm}_crop_low_alpha_pct'] = 100 * int(weak[area].sum()) / int(crop_domain.sum())
            decoded_crops.append(np.asarray(decoded)[area][crop_domain].astype(np.int16))
            noted = np.asarray(decoded).copy()
            noted[weak] = np.rint(.35 * noted[weak] + .65 * np.asarray([241, 69, 98])).astype(np.uint8)
            cropped = (decoded, decoded.crop(crop), Image.fromarray(noted).crop(crop))
            labels = (f'{arm} decoded video', f'{arm} crop', f'{arm} crop | pink: alpha < 0.10')
            paired.append([(title, ImageOps.pad(im, (420, 420), Image.Resampling.LANCZOS, color='#18232d'))
                           for title, im in zip(labels, cropped, strict=True)])
        diagnostics.publish_sheet(output / f'figures/walk_{label}.jpg', paired)
        focus_row['crop_inter_arm_rgb_mae_8bit'] = float(np.abs(decoded_crops[0] - decoded_crops[1]).mean())
        focus[label] = focus_row
    summary = {}
    for arm, path, receipt in zip(ARMS, paths, receipts, strict=True):
        decode = read_json(path / 'decode_receipt.json')
        if decode['video'] != receipt['video'] or int(decode['full_decode_progress']['frame']) != len(numbers):
            raise ValueError('Full-decode receipt does not match actual route and encoded video')
        summary[arm] = dict(render=identity(path / 'render_receipt.json'), decode=identity(path / 'decode_receipt.json'),
                            video=receipt['video'], means={key: stats([row[f'{arm}_{key}'] for row in numbers if row[f'{arm}_{key}'] is not None])
                                                          for key in WALK_METRICS},
                            diagnostics=receipt['diagnostics'], peak_allocated_gib=receipt['peak_allocated_gib'],
                            peak_reserved_gib=receipt['peak_reserved_gib'], wall_seconds=receipt['seconds'])
    paired_video = run / 'paired_walkthrough.mp4'
    video_filter = ('[0:v]drawtext=text=S55:fontsize=32:fontcolor=white:box=1:boxcolor=black@0.7:'
                    'boxborderw=8:x=20:y=20[s55];'
                    '[1:v]drawtext=text=S80:fontsize=32:fontcolor=white:box=1:boxcolor=black@0.7:'
                    'boxborderw=8:x=20:y=20[s80];[s55][s80]hstack=inputs=2[v]')
    command = [executable(None), '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
               '-i', str(paths[0] / 'walkthrough.mp4'), '-i', str(paths[1] / 'walkthrough.mp4'),
               '-filter_complex_threads', '2', '-filter_complex', video_filter, '-map', '[v]', '-an', '-c:v',
               'libx264', '-threads', '2', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', str(paired_video)]
    subprocess.run(command, check=True)
    probe = subprocess.check_output([executable(None, 'ffprobe'), '-v', 'error', '-show_streams', '-of', 'json',
                                     str(paired_video)], text=True)
    stream, = json.loads(probe)['streams']
    if (stream['codec_name'], stream['width'], stream['height'], stream['avg_frame_rate'], int(stream['nb_frames'])) != (
            'h264', 2048, 1024, '30/1', len(numbers)):
        raise ValueError('Side-by-side video does not preserve paired route resolution and frame count')
    write_json(output / 'paired_walkthrough_receipt.json', dict(arms=summary, focus=focus, route_identical=True,
        route_frames=len(numbers), route_identity=receipts[0]['timeline'], historical_route=identity(historical),
        historical_camera_arrays_identical=True, paired_metrics=identity(run / 'paired_walkthrough.csv'),
        side_by_side_video=identity(paired_video), side_by_side_encode_command=command,
        side_by_side_probe={k: stream[k] for k in ('codec_name', 'width', 'height', 'avg_frame_rate', 'nb_frames', 'duration')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fixed', 'walkthrough'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    {'fixed': summarize_fixed, 'walkthrough': summarize_walkthrough}[args.stage](args.run.resolve(), args.report.resolve())


if __name__ == '__main__':
    main()
