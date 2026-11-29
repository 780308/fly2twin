"""Run the same S20 fusion parameters and compare fixed-view coverage with round one."""
import argparse
from importlib.metadata import version
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

import s20_diagnostics as diagnostics
import s20_geometry as geometry
from s20_prepare import checked, identity, read_json, write_json
from recon.io.ply import read_ply


def prepare(root, baseline):
    geometry.prepare(root)
    path = root / 'input/depth_alignment.json'
    alignment = read_json(path)
    prior = identity(baseline / 'input/depth_alignment.json')
    old = read_json(prior['path'])
    for key in ('working_units_per_scene_unit', 'native_fusion_depth_range_scene_unit', 'native_base_voxel_scene_unit'):
        if alignment[key] != old[key]:
            raise ValueError(f'Fusion numerical setting changed from round one: {key}')
    alignment['working_origin_scene_unit'] = old['working_origin_scene_unit']
    alignment['working_origin_authority'] = 'Exactly fixed to the first-round numerical working origin.'
    alignment['input_identities']['first_round_alignment'] = prior
    alignment['source'] = '80 fixed FINAL PGSR training views, including 55 archived and 25 newly rendered; chronological windows use the same 24/16/8 schedule.'
    write_json(path, alignment)

def publish_inputs(root, views):
    diagnostics.export_depths(root, views)
    path = root / 'depth/report.json'
    report = read_json(path)
    report['source'] = '55 archived and 25 newly rendered maps from the same historical S20 outdoor1 FINAL PGSR model.'
    write_json(path, report)
    diagnostics.trajectory(views, root / 'input/trajectory.png')
    by_id = {view['id']: view for view in views}
    showcase = ((935, 962, 992, 1000, 1010), (1017, 1024, 1032, 1046, 1065),
                (955, 956, 957, 958), (1049, 1050, 1051, 1052))
    panels = []
    for ids in showcase:
        row = []
        for i in ids:
            view = by_id[i]
            with Image.open(view['image']) as photo:
                label = 'RGB + camera-z' if view['split'] == 'train' else 'dev evaluation'
                row.append((f'{i} {label}', photo.convert('RGB').resize((192, 192), Image.Resampling.LANCZOS)))
        row += [('', Image.new('RGB', (192, 192), '#18232d'))] * (5 - len(row))
        panels.append(row)
    diagnostics.publish_sheet(root / 'input/fixed_input_views.jpg', panels)


def cloud_inputs(run):
    clouds, records = {}, {}
    for mode in diagnostics.MODES:
        report_path = run / 'geometry' / mode / 'report.json'
        arm = read_json(report_path)
        checked(arm['cloud'])
        with np.load(checked(arm['initial'])['path'], allow_pickle=False) as data:
            clouds[mode] = (data['points'], data['colors'])
        records[mode] = {'points': arm['point_count'], 'cloud': arm['cloud'], 'report': identity(report_path)}
    return clouds, records


def compare_fixed_coverage(root, baseline, views):
    old_views = read_json(baseline / 'input/views.json')
    eval_views = [view for view in views if view['split'] == 'test']
    if eval_views != [view for view in old_views if view['split'] == 'test'] or len(eval_views) != 8:
        raise ValueError('Projection comparison requires identical fixed evaluation camera and RGB records')
    workflows = {'round_one': cloud_inputs(baseline), 'coverage': cloud_inputs(root)}
    output = root / 'geometry/coverage'
    output.mkdir(parents=True, exist_ok=True)
    comparison, panels = [], []
    stride = geometry.STRIDE
    for view in eval_views:
        pose, K = np.asarray(view['c2w']), np.asarray(view['K'])
        K[:2] /= stride
        domain = geometry.load_image(view['mask'], 'L')[::stride, ::stride] != 0
        rgb = geometry.load_image(view['image'], 'RGB')[::stride, ::stride]
        count = int(domain.sum())
        row = {'id': view['id'], 'name': view['name'], 'image_domain_pixels': count, 'runs': {}}
        bands = dict(zip(('upper', 'middle', 'lower'), np.array_split(np.arange(domain.shape[0]), 3)))
        tiles = [(f'{view["name"]} RGB', Image.fromarray(rgb))]
        for label, (clouds, _) in workflows.items():
            row['runs'][label] = {}
            for mode, cloud in clouds.items():
                z, picture = diagnostics.render_points(*cloud, pose, K, domain.shape)
                hit_mask = np.isfinite(z) & domain
                hits = int(hit_mask.sum())
                row['runs'][label][mode] = {
                    'hit_pixels': hits, 'missing_pixels': count - hits, 'hit_fraction': hits / count,
                    'row_bands': {
                        name: {'image_domain_pixels': int(domain[rows].sum()), 'hit_pixels': int(hit_mask[rows].sum()),
                               'hit_fraction': float(hit_mask[rows].sum() / domain[rows].sum())}
                        for name, rows in bands.items()},
                }
                panel = np.array(picture)
                panel[~domain] = (10, 14, 18)
                tiles.append((f'{label.replace("_", " ")} {mode.upper()} | {hits / count:.1%}', Image.fromarray(panel)))
        row['coverage_minus_round_one_pp'] = {
            mode: 100 * (row['runs']['coverage'][mode]['hit_fraction'] - row['runs']['round_one'][mode]['hit_fraction'])
            for mode in diagnostics.MODES}
        panel_path = output / f'{view["id"]}.jpg'
        diagnostics.publish_sheet(panel_path, [tiles])
        row['figure'] = identity(panel_path)
        comparison.append(row)
        panels.append(tiles)
    for name, tiles in zip(('early', 'late'), (panels[:4], panels[4:])):
        diagnostics.publish_sheet(output / f'{name}.jpg', tiles)
    groups = {}
    for name, rows in zip(('early', 'late', 'all'), (comparison[:4], comparison[4:], comparison)):
        groups[name] = {
            mode: {label: float(np.mean([row['runs'][label][mode]['hit_fraction'] for row in rows]))
                   for label in workflows} for mode in diagnostics.MODES}
    write_json(output / 'report.json', {
        'schema': 'fly2twin-s20-fixed-camera-point-coverage/v1',
        'authority': 'Descriptive point projection occupancy only. No evaluation depth or independent 3D ground truth was used.',
        'rasterization': 'Fixed 512×512 pixel-center grid and radius-1 cross, minimum positive camera-z. Original observed image domain is the denominator in each view.',
        'row_bands': {name: {'first_row': int(rows[0]), 'last_row': int(rows[-1])} for name, rows in bands.items()},
        'row_band_authority': 'Three fixed image-row bands represent image location only, without semantic labels.',
        'cloud_inputs': {label: records for label, (_, records) in workflows.items()},
        'early_figure': identity(output / 'early.jpg'), 'late_figure': identity(output / 'late.jpg'),
        'mean_hit_fraction': groups, 'views': comparison,
    })


def compare_base_voxel(root, views):
    _, train, factor, center, ids, poses, K, depth, good, owners = geometry.fusion_inputs(root)
    projection = read_json(root / 'geometry/coverage/report.json')
    geometry_report = read_json(root / 'geometry/report.json')
    selection = read_json(root / 'input/selection.json')
    by_id = {view['id']: view for view in views}
    by_name = {view['name']: view for view in views}
    region_results = {row['region']: row for row in geometry_report['regions']}
    view_results, roi_results, counts = {}, {}, {}
    for mode in diagnostics.MODES:
        arm = read_json(root / 'geometry' / mode / 'report.json')
        corrections = np.asarray([frame['log_revisit_scale'] for frame in arm['frames']])
        mode_depth = depth * np.exp(corrections).astype(np.float32)[:, None, None]
        points, colors, _ = geometry.fuse_frames(train, ids, poses, K, mode_depth, good, owners, corrections)
        xyz, rgb, cloud = geometry.fusion.cloud_from_frames(points, colors, max_points=0)
        xyz = (xyz / factor + center).astype(np.float32)
        rgb = rgb.astype(np.float32)
        if cloud['points'] != arm['base_voxel_points']:
            raise ValueError(f'Base voxel sensitivity matches a different fusion path for {mode}')
        counts[mode] = len(xyz)
        for row in projection['views']:
            view = by_id[row['id']]
            mask = geometry.load_image(view['mask'], 'L')[::geometry.STRIDE, ::geometry.STRIDE] != 0
            intrinsics = np.asarray(view['K'])
            intrinsics[:2] /= geometry.STRIDE
            z, _ = diagnostics.render_points(xyz, rgb, np.asarray(view['c2w']), intrinsics, mask.shape)
            hit = int((mask & np.isfinite(z)).sum())
            total = int(mask.sum())
            view_results.setdefault(row['id'], {})[mode] = {
                'hit_pixels': hit, 'image_domain_pixels': total, 'hit_fraction': hit / total,
                'round_one_hit_fraction': row['runs']['round_one'][mode]['hit_fraction'],
                'adaptive_voxel_hit_fraction': row['runs']['coverage'][mode]['hit_fraction'],
            }
        anchor_projection = {}
        for roi in selection['regions']:
            view = by_name[roi['frame_id']]
            if view['name'] not in anchor_projection:
                camera_z, valid = diagnostics.camera_depth(view)
                z = camera_z[::geometry.STRIDE, ::geometry.STRIDE]
                mask = valid[::geometry.STRIDE, ::geometry.STRIDE]
                intrinsics = np.asarray(view['K'])
                intrinsics[:2] /= geometry.STRIDE
                point_z, _ = diagnostics.render_points(xyz, rgb, np.asarray(view['c2w']), intrinsics, z.shape)
                anchor_projection[view['name']] = mask & (np.abs(point_z - z) <= geometry_report['threshold_scene_unit'])
            region = roi['roi_id']
            sample = geometry.load_image(checked(roi['mask'])['path'], 'L')[::geometry.STRIDE, ::geometry.STRIDE] != 0
            n_good = int((sample & anchor_projection[view['name']]).sum())
            total = region_results[region]['sampled_roi_pixels']
            roi_results.setdefault(region, {})[mode] = {
                'agreed_pixels': n_good, 'image_domain_pixels': total, 'agreement_fraction': n_good / total,
                'adaptive_voxel_agreement_fraction': region_results[region]['variants'][mode]['projection_agreement_fraction_of_sampled_roi'],
            }
    write_json(root / 'geometry/coverage/base_voxel_sensitivity.json', {
        'scope': 'Diagnostic recomputation with the same native base voxel as round one and adaptive point cap disabled. The training initialization is the capped cloud.',
        'voxel_scene_unit': geometry.fusion.VOXEL_M / factor, 'points': counts, 'views': view_results, 'regions': roi_results,
    })


def publish_artifacts(root, baseline):
    views = read_json(root / 'input/views.json')
    publish_inputs(root, views)
    diagnostics.diagnose(root, views)
    compare_fixed_coverage(root, baseline, views)


def verify_exports(root):
    windows = read_json(root / 'geometry/windows.json')['variants']
    results = {}
    for mode in diagnostics.MODES:
        arm = read_json(root / 'geometry' / mode / 'report.json')
        full = read_ply(checked(arm['cloud'])['path'])
        last = read_ply(checked(windows[mode][-1]['cloud'])['path'])
        if not np.array_equal(full, last):
            raise ValueError(f'Full and last cumulative PLY differ for {mode}')
        with np.load(checked(arm['initial'])['path'], allow_pickle=False) as data:
            xyz = np.column_stack([full[key] for key in ('x', 'y', 'z')])
            rgb = np.column_stack([full[key] for key in ('red', 'green', 'blue')])
            if len(xyz) != arm['point_count'] or not np.array_equal(xyz, data['points']):
                raise ValueError(f'PLY geometry differs from initialization for {mode}')
            max_rgb_difference = int(np.max(np.abs(rgb.astype(int) - np.rint(data['colors'] * 255).astype(int))))
            if max_rgb_difference > 1:
                raise ValueError(f'PLY colors differ from initialization for {mode}')
        results[mode] = {'points': len(full), 'full_and_last_window_ply_vertex_records_exact': True,
                         'full_ply_and_initial_positions_exact': True, 'rgb_max_difference_u8': max_rgb_difference}
    return results


def verify_split(root):
    views = read_json(root / 'input/views.json')
    selection = read_json(root / 'input/selection.json')
    refs = selection['source_files']
    baseline = read_json(checked(refs['first_round_views'])['path'])
    evaluation = [view for view in views if view['split'] == 'test']
    if evaluation != [view for view in baseline if view['split'] == 'test']:
        raise ValueError('Fixed development evaluation contract changed')
    ledger = read_json(checked(refs['split_ledger'])['path'])['rows']
    bundle = read_json(checked(refs['training_bundle'])['path'])
    admission_ref = checked(bundle['admission'])
    admission = read_json(admission_ref['path'])
    image_ref = checked(admission['image_collection'])
    images = read_json(image_ref['path'])
    admitted = {row['frame_id'] for row in images['admitted']}
    quarantined = {row['frame_id'] for row in images['quarantined']}
    protected_hashes = {
        row['image_sha256'] for row in ledger
        if row['frame_id'] in quarantined or (row['original_role'], row['assigned_role']) != ('train', 'train')}
    train = {view['name'] for view in views if view['split'] == 'train'}
    if not train <= admitted or train & quarantined:
        raise ValueError('Training includes an image outside the frozen admission')
    if {row['image_sha256'] for row in ledger if row['frame_id'] in train} & protected_hashes:
        raise ValueError('Training RGB duplicates a protected source image')
    return {'same_fixed_development_view_records': len(evaluation), 'training_views_in_frozen_admission': len(train),
            'historical_quarantine_records_checked': len(quarantined), 'protected_source_rgb_sha256_overlap': 0,
            'admission': admission_ref, 'admission_images': image_ref}


def publish_manifest(root):
    repo = Path(__file__).resolve().parents[2]
    source_files = (Path(__file__), Path(__file__).with_name('s20_coverage.py'),
                    Path(__file__).with_name('s20_prepare.py'), Path(geometry.__file__), Path(diagnostics.__file__),
                    repo / 'recon/depth/backends.py', repo / 'recon_core/fusion.py', repo / 'recon_core/revisit.py',
                    repo / 'recon_core/ply.py')
    report_paths = ('input/depth_alignment.json', 'input/selection.json', 'input/views.json', 'depth/report.json',
                    'geometry/off/report.json', 'geometry/on/report.json', 'geometry/report.json',
                    'geometry/windows.json', 'geometry/coverage/report.json', 'teacher/protocol.json',
                    'geometry/coverage/base_voxel_sensitivity.json', 'teacher/render_config.json',
                    'teacher/render/result.json', 'logs/teacher_gpu_before.csv')
    write_json(root / 'geometry/artifact_manifest.json', {
        'schema': 'fly2twin-s20-coverage-geometry-artifacts/v1',
        'git_base_commit': subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip(),
        'source_files': [identity(path) for path in source_files],
        'environment': {'executable': sys.executable, 'python': sys.version, 'numpy': np.__version__,
                        'opencv': diagnostics.cv2.__version__, 'pillow': version('Pillow'), 'scipy': version('scipy'),
                        'teacher_torch': version('torch'), 'OPENBLAS_NUM_THREADS': os.environ.get('OPENBLAS_NUM_THREADS'),
                        'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS')},
        'validation': {'ply_readback': verify_exports(root), 'frozen_split': verify_split(root), 'locked_test_pixel_access': False,
                       'gpu_used_by_geometry': False, 'gpu_used_by_teacher': True},
        'artifacts': {key: identity(root / key) for key in report_paths},
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--stage', choices=('prepare', 'off', 'on', 'windows', 'diagnostics', 'sensitivity', 'audit'), required=True)
    args = parser.parse_args()
    root, baseline = args.root.resolve(), args.baseline.resolve()
    if root == baseline:
        parser.error('coverage requires a distinct run directory')
    if args.stage == 'prepare':
        prepare(root, baseline)
    elif args.stage == 'windows':
        geometry.export_windows(root)
    elif args.stage == 'diagnostics':
        publish_artifacts(root, baseline)
    elif args.stage == 'sensitivity':
        compare_base_voxel(root, read_json(root / 'input/views.json'))
        publish_manifest(root)
    elif args.stage == 'audit':
        publish_manifest(root)
        print('Verified the frozen split, PLY readback, final windows, and artifact hashes.', flush=True)
    else:
        geometry.fuse(root, args.stage)
