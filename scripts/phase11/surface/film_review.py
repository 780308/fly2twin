"""Independently verify the complete RGB C-color native take against the frozen RGB C0."""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
import shlex
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Usd, UsdGeom, UsdShade

from scripts.phase10.film.geometry import MeasuredRoom, camera_from_hydra
from scripts.phase11.surface.atlas import REPO, checked, digest, identity, read, write


WIDTH, HEIGHT = 1920, 1080
WITNESSES = (0, 4, 412, 416, 420, 2404)
POSE_FIELDS = ('t_s', 'x_m', 'y_m', 'z_m', 'qx', 'qy', 'qz', 'qw')
OPTICS = ('hydra_view_matrix', 'hydra_projection_matrix', 'focal_mm', 'shot', 'shot_cut', 'render_configuration')


def load_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def load_jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def save_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def decode_frame(directory, stamp, resolution=(WIDTH, HEIGHT)):
    path = directory / stamp['file']
    checked(path, stamp['sha256'])
    rgb = cv2.imread(str(path), cv2.IMREAD_COLOR)
    width, height = resolution
    if rgb is None or rgb.shape != (height, width, 3):
        raise ValueError(f'Invalid native frame dimensions: {path}')
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)


def stage_check(history, current, case, physics, layout_file):
    paths = (history, current)
    stages = [Usd.Stage.Open(str(folder / 'scene.usda')) for folder in paths]
    mesh = [UsdGeom.Mesh.Get(stage, '/World/RealRoom/Surface') for stage in stages]
    for read_attr in ('GetPointsAttr', 'GetFaceVertexIndicesAttr', 'GetFaceVertexCountsAttr'):
        a, b = [np.asarray(getattr(m, read_attr)().Get()) for m in mesh]
        if not np.array_equal(a, b):
            raise ValueError(f'Surface geometry differs from frozen C0 in {read_attr}')
    with np.load(layout_file) as layout:
        for m in mesh:
            uv = UsdGeom.PrimvarsAPI(m).GetPrimvar('st')
            if not np.array_equal(np.asarray(uv.Get()).reshape(-1, 3, 2), layout['uv']):
                raise ValueError('RGB C-color changed the fixed UV data')
    stage_assets = []
    for folder, scene, m in zip(paths, stages, mesh):
        asset = {k: checked(folder / k, v) for k, v in read(folder / 'package_receipt.json')['sha256'].items()}
        material, _ = UsdShade.MaterialBindingAPI(m).ComputeBoundMaterial()
        root = material.GetPath()
        tex = UsdShade.Shader.Get(scene, root.AppendChild('Texture'))
        surf = UsdShade.Shader.Get(scene, root.AppendChild('Surface'))
        emitter = surf.GetInput('emissiveColor').GetConnectedSource()
        tex_path = Path(tex.GetInput('file').Get().resolvedPath)
        if (tex.GetInput('sourceColorSpace').Get() != 'sRGB' or not tex_path.samefile(folder / 'appearance.png')
                or not emitter or emitter[0].GetPrim().GetPath() != tex.GetPath()):
            raise ValueError(f'Wrong RGB material provenance for {folder}')
        stage_assets.append(asset)
    previous, candidate = ({k: v['sha256'] for k, v in asset.items()} for asset in stage_assets)
    changed = [k for k in previous if previous[k] != candidate[k]]
    if not set(changed) <= {'appearance.png', 'survey_visual.usdc'} or 'appearance.png' not in changed:
        raise ValueError(f'Unexpected asset differences for RGB C-color: {changed}')
    if candidate != case['assets'] or candidate != physics['stage_assets_sha256']:
        raise ValueError('Captured assets do not match reopened RGB C-color USD package')
    return {'same_surface_vertices_faces_uv': True, 'sRGB_emissive_network': True,
            'matching_recorded_assets': candidate, 'changed_files': changed, 'history_assets': previous}


def physics_check(directory, old, capture, report):
    status = report['native_metrics']
    names = (capture['trajectory_file'], status['contact_file'], report['raw_rigid_link_poses_file'])
    hashes = dict(zip(names, (capture['trajectory_sha256'], status['contact_sha256'], report['raw_rigid_link_poses_sha256'])))
    for name, sha in hashes.items():
        checked(directory / name, sha)
        checked(old / name, sha)
    rows = load_csv(directory / names[0])
    xy = np.array([[float(row['x_m']), float(row['y_m'])] for row in rows])
    path_m = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
    errors = np.array([float(r['tracking_error_m']) for r in rows if r['tracking_error_m']])
    rmse = float(np.sqrt((errors ** 2).mean()))
    clearance = min(float(r['map_swept_clearance_m']) for r in rows if r['map_swept_clearance_m'])
    target = np.array(report['planned_waypoints_xy_m'][-1])
    endpoint = float(np.linalg.norm(xy[-1] - target))
    checks = {'path_length_m': path_m, 'tracking_rmse_m': rmse, 'min_map_swept_clearance_m': clearance, 'end_error_m': endpoint}
    for field, value in checks.items():
        if not np.isclose(value, status[field], atol=1e-9, rtol=0):
            raise ValueError(f'Independent route recompute differs for {field}: {value} vs {status[field]}')
    if report['status'] != 'PASS' or not all(report['criteria'].values()):
        raise ValueError('Recorded physical acceptance does not pass')
    checks.update({'contact_rows': len(load_csv(directory / names[1])), 'physics_ticks': len(rows),
                   'guard_stops': status['guard_stops_n'], 'collision_events': status['collision_events_n'],
                   'final_phase': rows[-1]['phase'], 'final_half_second_peak_speed_m_s': report['final_half_second_peak_speed_m_s'],
                   'identical_raw_physics_file_sha256': hashes, 'motion_source': report['motion_source']})
    return rows, load_jsonl(directory / names[2]), checks


def temporal(previous, current, keep):
    delta = np.abs(current[keep].astype('i2') - previous[keep].astype('i2'))
    return float(delta.mean()), float((delta.max(axis=-1) > 12).mean())


def figure(path, witnesses, ticks, crop=None):
    size = (512, 288) if crop is None else (416, 270)
    left = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 19)
    height = size[1] + 30
    canvas = Image.new('RGB', (3 * size[0], 38 + height * len(ticks)), '#111a22')
    draw = ImageDraw.Draw(canvas)
    for i, name in enumerate(('M-RGB C0 原生', 'RGB C-color 原生', '同 tick RGB 变化（×7）')):
        draw.text((i * size[0] + 12, 8), name, font=left, fill='white')
    for row, tick in enumerate(ticks):
        y = 38 + row * height
        draw.text((12, y), f'tick {tick} · {tick / 120:.3f} s', font=left, fill='#d9e8f3')
        a, b = witnesses[tick]
        heat = np.minimum(np.abs(a.astype('i2') - b.astype('i2')).mean(axis=-1) * 7, 255).astype('u1')
        heat = cv2.cvtColor(cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        for i, rgb in enumerate((a, b, heat)):
            panel = Image.fromarray(rgb)
            if crop is not None:
                panel = panel.crop(crop)
            panel.thumbnail(size, Image.Resampling.LANCZOS)
            canvas.paste(panel, (i * size[0] + (size[0] - panel.width) // 2, y + 28))
    canvas.save(path, quality=92)


def run(work, candidate, output, evidence, reference=None, prefix='film'):
    start = perf_counter()
    baseline = read(REPO / 'study/phase11/baseline.json')
    if not candidate.is_relative_to(work / baseline['run']) or not output.is_relative_to(work / baseline['run'] / 'surface'):
        raise ValueError('Native take and audit output must be inside the current run')
    if not evidence.is_relative_to(REPO / 'study/phase11/evidence/surface'):
        raise ValueError('Tracked evidence must stay under study/phase11/evidence/surface')
    old_arm = baseline['native_arms']['M-RGB']
    history = (work / old_arm['frame_ledger']['path']).parent
    old = reference or history
    old_stage = (work / old_arm['stage']['path']).parent
    if reference:
        command_stage = Path(shlex.split((reference / 'command.sh').read_text())[1]).resolve()
        if command_stage.name != 'scene.usda':
            raise ValueError('Matched control command did not open a staged scene.usda')
        old_stage = command_stage.parent
    stage = work / baseline['run'] / 'surface/M-RGB/C-color/C-color-M-RGB'
    layout = work / baseline['surface']['layout']['path']
    mesh = work / baseline['surface']['mesh']['path']
    visibility = history.parents[1] / 'verified/M-RGB/audit/frame_visibility.csv'
    print({'source': str(candidate), 'control': str(old), 'stage': str(stage), 'control_visibility': str(visibility),
           'output': str(output), 'evidence': str(evidence)}, flush=True)
    ordered = (old, candidate)
    config = [read(folder / 'film_config.json') for folder in ordered]
    common = {k: v for k, v in config[0].items() if k not in ('arm', 'mode')}
    if any(v != config[1][k] for k, v in common.items()):
        raise ValueError('Native capture configuration differs from M-RGB C0')
    if common['layout_sha256'] != digest(layout) or common['camera_plan_sha256'] != baseline['film_camera_plan']['sha256']:
        raise ValueError('Capture used a different frozen layout or camera trajectory')
    takes, receipts = [], []
    for folder in ordered:
        capture = read(folder / 'capture_receipt.json')
        if (capture['mode'] not in ('record', 'record-only') or capture['capture_resolution'] != [WIDTH, HEIGHT]
                or capture['native_capture_fps'] != 30):
            raise ValueError(f'Unexpected full native film contract: {folder}')
        ledger = folder / capture['frame_ledger_file']
        checked(ledger, capture['frame_ledger_sha256'])
        checked(folder / 'physics_validation.json', capture['physics_validation_sha256'])
        takes.append(load_jsonl(ledger))
        receipts.append(capture)
    matching_execution = {}
    if reference is None:
        checked(old / receipts[0]['frame_ledger_file'], old_arm['frame_ledger']['sha256'])
    else:
        if config[0]['mode'] != config[1]['mode']:
            raise ValueError('Matched control must use the same recording mode')
        old_assets = old_arm['relative_asset_sha256']
        if (read(old / 'case_spec.json')['assets'] != old_assets
                or read(old / 'physics_validation.json')['stage_assets_sha256'] != old_assets):
            raise ValueError('Matched control did not use the frozen C0 assets')
        checked(old / receipts[0]['trajectory_file'], old_arm['trajectory']['sha256'])
        for name in ('code.sha256', 'isaac_image_id.txt'):
            matching_execution[name] = checked(old / name, digest(candidate / name))['sha256']
    physics = read(candidate / 'physics_validation.json')
    stage_result = stage_check(old_stage, stage, read(candidate / 'case_spec.json'), physics, layout)
    solver, links, motion = physics_check(candidate, old, receipts[1], physics)
    ticks = list(range(0, len(solver), 4))
    if any([r['tick'] for r in take] != ticks for take in takes) or any(r['frame_count'] != len(ticks) for r in receipts):
        raise ValueError('Native ledger is not a complete four-solver-tick capture')
    historic_cad = {int(v['tick']): json.loads(v['cad_visible_bbox_xyxy']) for v in load_csv(visibility)}
    room = MeasuredRoom(mesh, layout)

    @lru_cache(maxsize=2)
    def static_support(v, p):
        camera, intrinsic = camera_from_hydra(np.asarray(v).reshape(4, 4), np.asarray(p).reshape(4, 4), WIDTH, HEIGHT)
        _, _, supported, assigned = room.view(camera, intrinsic, WIDTH, HEIGHT)
        return (supported[::4, ::4] & assigned[::4, ::4])

    rows, temporal_rows, witnesses = [], [], {}
    prev, prev_optics = None, None
    prior_frame_numbers = None
    for i, tick in enumerate(ticks):
        old_row, new_row = takes[0][i], takes[1][i]
        old_stamp, new_stamp = old_row['render'], new_row['render']
        state = solver[tick]
        if (new_row['index'] != i or old_row['index'] != i or int(state['tick']) != tick
                or new_row['phase'] != state['phase'] or new_row['rigid_physx_xyzw'] != links[tick]['links_xyzw']
                or any(float(state[field]) != new_row[field] for field in POSE_FIELDS)
                or any(new_row[k] != old_row[k] for k in ('rigid_physx_xyzw', 'rigid_live_usd_xyzw',
                                                           'appearance_live_usd_world_matrices', 'wheel_velocity_rad_s'))
                or any(new_stamp.get(k) != old_stamp.get(k) for k in OPTICS)):
            raise ValueError(f'Live motion or Hydra camera identity differs at tick {tick}')
        frame_numbers = [stamp['hydra_frame_number'] for stamp in (old_stamp, new_stamp)]
        if prior_frame_numbers and any(a <= b for a, b in zip(frame_numbers, prior_frame_numbers)):
            raise ValueError(f'Nonmonotone Hydra frame ledger at {tick}')
        prior_frame_numbers = frame_numbers
        a = decode_frame(old, old_stamp)
        b = decode_frame(candidate, new_stamp)
        absdiff = np.abs(a.astype('i2') - b.astype('i2'))
        pair = {'index': i, 'tick': tick, 'time_s': new_row['t_s'], 'phase': new_row['phase'],
                'shot': new_stamp['shot'], 'focal_mm': new_stamp['focal_mm'],
                'same_tick_rgb_mae8': float(absdiff.mean()),
                'same_tick_fraction_any_channel_over12': float((absdiff.max(axis=-1) > 12).mean()),
                'baseline_sha256': old_stamp['sha256'], 'candidate_sha256': new_stamp['sha256']}
        rows.append(pair)
        if tick in WITNESSES:
            witnesses[tick] = a, b
        optics = tuple(tuple(np.asarray(new_stamp[key]).ravel()) for key in OPTICS[:2])
        down = a[::4, ::4], b[::4, ::4]
        if optics == prev_optics:
            keep = static_support(*optics).copy()
            for left, top, right, bottom in (historic_cad[tick - 4], historic_cad[tick]):
                keep[max(0, top-32)//4:(min(HEIGHT, bottom+32)+3)//4,
                     max(0, left-32)//4:(min(WIDTH, right+32)+3)//4] = False
            base_mae, base_frac = temporal(prev[0], down[0], keep)
            cand_mae, cand_frac = temporal(prev[1], down[1], keep)
            temporal_rows.append({'first_tick': tick - 4, 'last_tick': tick, 'shot': new_stamp['shot'],
                                  'sample_px': int(keep.sum()), 'baseline_mae8': base_mae, 'candidate_mae8': cand_mae,
                                  'baseline_fraction_over12': base_frac, 'candidate_fraction_over12': cand_frac})
        prev, prev_optics = down, optics
        if i % 100 == 0:
            print(f'Read two native PNGs at tick {tick}, frame {i+1}/{len(ticks)}', flush=True)

    output.mkdir(parents=True)
    evidence.mkdir(parents=True, exist_ok=True)
    save_csv(evidence / f'{prefix}_same_tick.csv', rows)
    save_csv(evidence / f'{prefix}_fixed_camera.csv', temporal_rows)
    figure(evidence / f'{prefix}_selected_ticks.webp', witnesses, WITNESSES)
    figure(evidence / f'{prefix}_floor_crop.webp', witnesses, (412, 416, 420), crop=(580, 450, 1460, 1024))
    base, cand = (np.array([r[key] for r in temporal_rows]) for key in ('baseline_mae8', 'candidate_mae8'))
    static = {'pairs': len(temporal_rows), 'moving_camera_pairs': len(ticks)-1-len(temporal_rows),
              'pixels': sum(r['sample_px'] for r in temporal_rows), 'first': temporal_rows[0],
              'baseline_mean': float(base.mean()), 'candidate_mean': float(cand.mean()),
              'baseline_p95': float(np.quantile(base, .95)), 'candidate_p95': float(np.quantile(cand, .95)),
              'largest_candidate': max(temporal_rows, key=lambda r: r['candidate_mae8'])}
    result = {'frames_each': len(ticks), 'resolution': [WIDTH, HEIGHT], 'fps': 30,
              'start_tick': ticks[0], 'last_recorded_tick': ticks[-1], 'recorded_seconds': len(ticks)/30,
              'recording_modes': [rec['mode'] for rec in receipts],
              'matching_execution_files': matching_execution,
              'motion': motion, 'stage': stage_result, 'render_pair_optical_pose_and_settings_identical': True,
              'frame_ledgers': [identity(folder / rec['frame_ledger_file']) for folder, rec in zip(ordered, receipts)],
              'candidate_capture': identity(candidate / 'capture_receipt.json'),
              'historical_visibility_bounds': identity(visibility), 'tsdf': identity(mesh), 'layout': identity(layout),
              'same_tick_frame_mean_MAE8': float(np.mean([r['same_tick_rgb_mae8'] for r in rows])),
              'max_same_tick_frame_MAE8': max(rows, key=lambda r: r['same_tick_rgb_mae8']),
              'witness_ticks': [r for r in rows if r['tick'] in WITNESSES], 'fixed_camera_temporal': static,
              'sampling': 'All-frame same-tick metrics use 2,073,600 pixels. Within-film adjacent-pair temporal stats '
                          'use only identical Hydra matrices, fixed measured/assigned TSDF rays every fourth pixel '
                          'per axis, and omit the archived CAD boxes at both ticks plus 32px margins. '
                          'Animation/moving camera pairs enter only the same-tick rows.',
              'seconds': perf_counter() - start}
    write(output / 'receipt.json', result)
    write(evidence / f'{prefix}_rgb_color_review.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'candidate', 'output', 'evidence'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--prefix', choices=['film', 'film_matched'], default='film')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    run(*(getattr(args, key).resolve() for key in ('work', 'candidate', 'output', 'evidence')),
        reference=args.reference.resolve() if args.reference else None, prefix=args.prefix)
