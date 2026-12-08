"""Freeze the exact archived S20 outdoor1 depth nesting and run CPU geometry."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts/reproduction'))

import numpy as np
from PIL import Image
import s20_diagnostics as diagnostics
import s20_geometry as geometry
from s20_coverage_geometry import verify_split
from s20_prepare import TEST_SEQUENCES, camera_to_view, checked, identity, read_json, write_json
from recon.io.ply import read_ply


def write_rows(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def freeze(work, run, report):
    base = work / 's20/20261128_v1'
    coverage = work / 's20/20261128_coverage'
    old, full = (read_json(root / 'input/views.json') for root in (base, coverage))
    source = read_json(coverage / 'input/selection.json')
    refs = source['source_files']
    old_ids = {row['id'] for row in old if row['split'] == 'train' and row['depth']}
    retained = {row['id'] for row in full if row['split'] == 'train'} & old_ids
    full_ids = {row['id'] for row in full if row['split'] == 'train' and row['depth']}
    added = full_ids - retained
    if retained != old_ids or (len(retained), len(full_ids), len(added), len(full)) != (55, 80, 25, 88):
        raise ValueError('Historical depth sets do not form the registered 55/80 nesting')
    if [row for row in full if row['id'] in retained] != [row for row in old if row['id'] in old_ids]:
        raise ValueError('Historical common depth, RGB, camera or timestamp record changed')
    dev = [row for row in full if row['split'] == 'test']
    if tuple(row['id'] for row in dev) != TEST_SEQUENCES or dev != [row for row in old if row['split'] == 'test']:
        raise ValueError('Fixed development records differ')

    model = checked(refs['historical_gaussian_model_reference'])
    configs = [read_json(checked(refs[key])['path']) for key in ('depth_render_config', 'coverage_teacher_render_config')]
    permitted = {'local_surface_protocol', 'output_root', 'progress_root'}
    differences = {key for key in configs[0].keys() | configs[1].keys() if configs[0].get(key) != configs[1].get(key)}
    if differences != permitted:
        raise ValueError(f'Unexpected historical teacher render configuration changes: {sorted(differences)}')
    archive_ref = checked(refs['depth_result'])
    extension_ref = checked(refs['coverage_teacher_render_result'])
    sources = []
    for config, result_ref in zip(configs, (archive_ref, extension_ref)):
        result = read_json(result_ref['path'])
        attributes = [result[key] for key in ('method', 'mode', 'status', 'model_stage', 'coordinate_unit', 'training_changed')]
        if attributes != ['pgsr', 'local_surface_depth', 'COMPLETED', 'FINAL', 'scene_unit', False]:
            raise ValueError(f'Invalid PGSR production receipt: {result_ref["path"]}')
        if result['gaussian_ply'] != config['gaussian_ply'] or result['gaussian_ply']['sha256'] != model['sha256']:
            raise ValueError('PGSR weights changed across caches')
        if result['source_bundle'] != config['bundle'] or result['local_surface_protocol'] != config['local_surface_protocol']:
            raise ValueError('PGSR production receipt does not match the frozen camera protocol')
        protocol = read_json(checked(config['local_surface_protocol'])['path'])
        if [r['camera'] for r in result['records']] != protocol['cameras']:
            raise ValueError('PGSR output cameras differ from the production protocol')
        sources.append({row['frame_id']: row for row in result['records']})
    archive, extension = sources
    control_name = 'left_000992'
    control = [checked(source_rows[control_name]['depth']) for source_rows in sources]
    if control[0]['sha256'] != control[1]['sha256']:
        raise ValueError('The 992 teacher render control differs byte-for-byte')

    split = verify_split(coverage)
    records = {row['name']: row for row in source['frames']}
    frame_rows = []
    for view in full:
        name, frame = view['name'], view['id']
        record = records[name]
        rgb, mask = (checked(record[key]) for key in ('rgb', 'mask'))
        if [view['image'], view['mask']] != [rgb['path'], mask['path']]:
            raise ValueError(f'Image or mask differs from its recorded identity: {name}')
        depth, provenance = None, ''
        if frame in full_ids:
            produced = (archive if frame in retained else extension)[name]
            depth = checked(produced['depth'])
            provenance = 'archive' if frame in retained else 'same_teacher_extension'
            expected = camera_to_view(frame, produced['camera'], 'train', {'rgb': rgb, 'mask': mask, 'depth': depth})
            if expected != view or depth != checked(record['depth']):
                raise ValueError(f'Depth record camera or SHA differs from frozen RGB camera: {name}')
        elif view['depth'] is not None:
            raise ValueError(f'Development view has depth: {name}')
        frame_rows.append(dict(frame=frame, name=name, split='development' if view['split'] == 'test' else 'train',
                               record_ns=view['record_ns'], rgb_sha256=rgb['sha256'], mask_sha256=mask['sha256'],
                               s55_depth_sha256=depth['sha256'] if frame in retained else '',
                               s80_depth_sha256=depth['sha256'] if depth else '', depth_provenance=provenance))

    frozen = {}
    for count in (55, 80):
        name = f'S{count}'
        folder = run / name / 'input'
        folder.mkdir(parents=True)
        views = [dict(view, depth=None) if count == 55 and view['id'] in added else view for view in full]
        arm_selection = dict(source, depth_count=count, rgb_only_count=80 - count)
        arm_selection['training_selection'] = 'The historical coverage run fixes all 80 RGB cameras in both arms.'
        arm_selection['depth'] = f'{count} nested optical camera-z priors from one historical FINAL PGSR teacher.'
        arm_selection['frames'] = [{key: value for key, value in record.items() if not key.startswith('depth')}
                                   if count == 55 and view['id'] in added else record
                                   for view, record in zip(views, source['frames'], strict=True)]
        if [row['name'] for row in views] != [row['name'] for row in arm_selection['frames']]:
            raise ValueError('Input manifest order changed')
        write_json(folder / 'views.json', views)
        write_json(folder / 'selection.json', arm_selection)
        frozen[name] = {key: identity(folder / f'{key}.json') for key in ('views', 'selection')}
    write_rows(report / 'frame_manifest.csv', frame_rows)
    receipt = dict(base_git_sha=subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
                   historical_manifests={root.name: identity(root / 'input/views.json') for root in (base, coverage)},
                   historical_normalization=identity(base / 'train/config.json'),
                   historical_fusion_alignment=identity(base / 'input/depth_alignment.json'),
                   teacher_model=model, teacher_training_bundle=checked(refs['training_bundle']),
                   teacher_source_snapshot=checked(refs['coverage_teacher_source_snapshot']),
                   teacher_entrypoint=checked(refs['coverage_teacher_entrypoint']),
                   teacher_production_receipts=[archive_ref, extension_ref], teacher_control_992=control,
                   teacher_config_differences=sorted(differences), frozen_split=split, arms=frozen,
                   development_ids=list(TEST_SEQUENCES), identical_historical_depth_ids=sorted(retained),
                   added_depth_ids=sorted(added), frame_manifest=identity(report / 'frame_manifest.csv'),
                   locked_test_rgb_decoded=False)
    write_json(report / 'input_receipt.json', receipt)
    print(f'Verified exact historical depth nesting, {len(retained)}/{len(full_ids)}, with 80 identical RGB and 8 development views.', flush=True)


def fuse(run, report):
    receipt = read_json(report / 'input_receipt.json')
    historical = read_json(checked(receipt['historical_fusion_alignment'])['path'])
    samples, figures, clouds, coverage_rows = {}, [], {}, []
    diagnostics.cv2.setNumThreads(1)
    for arm in ('S55', 'S80'):
        root = run / arm
        geometry.prepare(root)
        alignment_path = root / 'input/depth_alignment.json'
        aligned = read_json(alignment_path)
        for key in ('working_units_per_scene_unit', 'native_fusion_depth_range_scene_unit', 'native_base_voxel_scene_unit'):
            if aligned[key] != historical[key]:
                raise ValueError(f'Historical fusion parameter changed: {key}')
        aligned['working_origin_scene_unit'] = historical['working_origin_scene_unit']
        aligned['working_origin_authority'] = 'Fixed historical origin in both arms.'
        aligned['source'] = f'{arm}: same-teacher native optical camera-z; revisit disabled.'
        write_json(alignment_path, aligned)
        geometry.fuse(root, 'off')
        fused = read_json(root / 'geometry/off/report.json')
        with np.load(checked(fused['initial'])['path'], allow_pickle=False) as initial:
            cloud = (initial['points'], initial['colors'])
        vertices = read_ply(checked(fused['cloud'])['path'])
        if not np.array_equal(np.column_stack([vertices[key] for key in 'xyz']), cloud[0]):
            raise ValueError(f'Fused PLY readback differs from initialization coordinates: {arm}')
        clouds[arm] = cloud
        with np.load(checked(aligned['input_identities']['cache'])['path'], allow_pickle=False) as cache:
            eligible = cache['good'][:, ::2, ::2].sum(axis=(1, 2))
        counts = []
        for frame, retained, n in zip(aligned['frames'], fused['frames'], eligible, strict=True):
            if frame['frame'] != retained['frame']:
                raise ValueError(f'Depth and multiview frame identities differ: {arm}')
            counts.append(dict(arm=arm, frame=frame['frame'], source_valid_pixels=frame['source_valid_pixels'],
                               source_alpha_p05=frame['source_valid_alpha']['p05'],
                               source_alpha_p50=frame['source_valid_alpha']['p50'],
                               source_alpha_p95=frame['source_valid_alpha']['p95'],
                               eligible_stride4_pixels=int(n), multiview_supported_pixels=retained['pre_voxel_points'],
                               support_fraction=retained['pre_voxel_points'] / n if n else 0,
                               neighbor_ids=' '.join(map(str, retained['fusion_neighbor_frame_ids']))))
        coverage_rows += counts
        candidate_pixels = sum(row['eligible_stride4_pixels'] for row in counts)
        supported = sum(row['multiview_supported_pixels'] for row in counts)
        valid = sum(row['source_valid_pixels'] for row in counts)
        samples[arm] = dict(depth_views=len(counts), rgb_views=fused['train_rgb_views'], native_valid_pixels=valid,
                            maximum_roundtrip_uv_px=max(r['max_roundtrip_uv_px'] for r in aligned['frames']),
                            maximum_roundtrip_z_scene_unit=max(r['max_roundtrip_camera_z_scene_unit'] for r in aligned['frames']),
                            eligible_stride4_pixels=candidate_pixels, multiview_supported_pixels=supported,
                            pooled_support_fraction=supported / candidate_pixels, base_voxel_points=fused['base_voxel_points'],
                            fused_points=fused['point_count'], final_voxel_scene_unit=fused['voxel_scene_unit'],
                            normalization=receipt['historical_normalization'], cloud=fused['cloud'], initial=fused['initial'],
                            alignment=identity(alignment_path), fusion=identity(root / 'geometry/off/report.json'))

    for arm, history in (('S55', '20261128_v1'), ('S80', '20261128_coverage')):
        old_initial = Path(receipt['historical_manifests'][history]['path']).parents[1] / 'geometry/off/initial.npz'
        with np.load(old_initial, allow_pickle=False) as old:
            exact = all(np.array_equal(actual, old[key]) for actual, key in zip(clouds[arm], ('points', 'colors'), strict=True))
        samples[arm]['historical_geometry_exact'] = exact
        samples[arm]['historical_geometry'] = identity(old_initial)
        samples[arm]['historical_geometry_npz_byte_exact'] = samples[arm]['historical_geometry']['sha256'] == samples[arm]['initial']['sha256']

    rows = []
    for view in read_json(run / 'S80/input/views.json'):
        if view['split'] != 'test':
            continue
        stride = geometry.STRIDE
        K = np.asarray(view['K'])
        K[:2] /= stride
        rgb = geometry.load_image(view['image'], 'RGB')[::stride, ::stride]
        mask = geometry.load_image(view['mask'], 'L')[::stride, ::stride] != 0
        row = dict(frame=view['id'], group='early' if view['id'] < 1000 else 'late', observed_pixels=int(mask.sum()))
        tiles = [(f'{view["id"]} RGB', Image.fromarray(rgb))]
        for arm, cloud in clouds.items():
            z, image = diagnostics.render_points(*cloud, np.asarray(view['c2w']), K, mask.shape)
            hit = np.isfinite(z) & mask
            row[f'{arm}_hit_pixels'] = int(hit.sum())
            row[f'{arm}_hit_pct'] = 100 * hit.sum() / mask.sum()
            for label, take in zip(('top', 'middle', 'bottom'), np.array_split(np.arange(mask.shape[0]), 3), strict=True):
                row[f'{arm}_{label}_hit_pct'] = 100 * hit[take].sum() / mask[take].sum()
            pixels = np.array(image)
            pixels[~mask] = (10, 14, 18)
            tiles.append((f'{arm} | {row[f"{arm}_hit_pct"]:.2f}%', Image.fromarray(pixels)))
        row['S80_minus_S55_pp'] = row['S80_hit_pct'] - row['S55_hit_pct']
        rows.append(row)
        figures.append(tiles)
    for tag, tiles in (('early', figures[:4]), ('late', figures[4:])):
        diagnostics.publish_sheet(report / f'figures/point_projection_{tag}.jpg', tiles)
    write_rows(report / 'depth_support.csv', coverage_rows)
    write_rows(report / 'point_projection.csv', rows)
    write_json(report / 'geometry_receipt.json', samples)
    print('Paired fusion and point projection completed. Exact historical geometry: '
          + ', '.join(f'{arm}={samples[arm]["historical_geometry_exact"]}' for arm in clouds), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'fuse'))
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if args.stage == 'freeze':
        freeze(args.work.resolve(), args.run.resolve(), args.report.resolve())
    else:
        fuse(args.run.resolve(), args.report.resolve())


if __name__ == '__main__':
    main()
