"""Freeze the single-left-camera S20 outdoor1 development slice."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

TRAIN_SEQUENCES = range(961, 1033)
TEST_SEQUENCES = (*range(955, 959), *range(1049, 1053))
ANCHORS = (962, 975, 989, 1000, 1010, 1017)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    temporary.replace(path)


@lru_cache(maxsize=None)
def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def identity(path):
    path = Path(path).resolve(strict=True)
    return {'path': str(path), 'sha256': sha256(path), 'bytes': path.stat().st_size}


def checked(ref):
    actual = identity(ref['path'])
    if actual['sha256'] != ref['sha256']:
        raise ValueError(f'Historical artifact identity changed: {ref["path"]}')
    return actual


def frame_name(sequence):
    return f'left_{sequence:06d}'


def camera_to_view(sequence, row, split, assets):
    rotation, translation = np.asarray(row['w2c_R']), np.asarray(row['w2c_t'])
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8) or not np.isclose(np.linalg.det(rotation), 1., atol=1e-8):
        raise ValueError(f'Invalid historical rotation: {row["frame_id"]}')
    c2w = np.eye(4)
    c2w[:3, :3] = rotation.T
    c2w[:3, 3] = -rotation.T @ translation
    if not np.allclose(c2w[:3, 3], row['camera_center'], atol=1e-9):
        raise ValueError(f'Historical camera center disagrees with w2c: {row["frame_id"]}')

    fx, fy, cx, cy = row['K_index']
    width, height = row['width'], row['height']
    if not np.allclose([fx, fy, cx + .5, cy + .5], row['K_colmap'], atol=1e-9):
        raise ValueError(f'Pixel-center mismatch: {row["frame_id"]}')
    if not np.allclose([cx, cy], [(width - 1) * .5, (height - 1) * .5], atol=1e-9):
        raise ValueError(f'Unexpected virtual principal point: {row["frame_id"]}')
    for key in ('rgb', 'mask'):
        with Image.open(assets[key]['path']) as image:
            if image.size != (width, height):
                raise ValueError(f'{key} dimensions disagree for {row["frame_id"]}')
    return {
        'id': sequence, 'name': row['frame_id'], 'split': split,
        'image': assets['rgb']['path'], 'mask': assets['mask']['path'],
        'depth': assets['depth']['path'] if 'depth' in assets else None,
        'depth_to_world_scale': 1.0,
        'c2w': c2w.tolist(), 'K': [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
        'K_colmap': [[fx, 0, cx + .5], [0, fy, cy + .5], [0, 0, 1]],
        'width': width, 'height': height, 'record_ns': row['record_ns'],
    }


def make_contact_sheet(folder, views):
    selected = [*ANCHORS, *TEST_SEQUENCES]
    by_id = {view['id']: view for view in views}
    columns, tile, caption = 5, 192, 24
    rows = (len(selected) + columns - 1) // columns
    sheet = Image.new('RGB', (tile * columns, (tile + caption) * rows), '#151b21')
    draw = ImageDraw.Draw(sheet)
    for index, sequence in enumerate(selected):
        view = by_id[sequence]
        x, y = index % columns * tile, index // columns * (tile + caption)
        with Image.open(view['image']) as image:
            sheet.paste(image.convert('RGB').resize((tile, tile), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 6, y + tile + 5), f'{view["name"]}  {view["split"]}', fill='white')
    sheet.save(folder / 'fixed_input_views.jpg', quality=91)


def main(historical, output):
    folder = output / 'input'
    folder.mkdir(parents=True, exist_ok=True)
    surface_path = historical / 'surface/local_surface_protocol.json'
    render_path = historical / 'surface/render_config.json'
    depth_result_path = historical / 'surface/depth/result.json'
    eval_path = historical / 'evaluation/views/evaluation_bundle.json'
    eval_protocol_path = historical / 'evaluation/protocol.json'
    surface, render, depth_result, evaluation, eval_protocol = map(
        read_json, (surface_path, render_path, depth_result_path, eval_path, eval_protocol_path))
    train_ref = surface['training_bundle']
    if not all(ref == train_ref for ref in (render['bundle'], depth_result['source_bundle'], evaluation['training_bundle'], eval_protocol['training_bundle'])):
        raise ValueError('Historical derived inputs use different training bundles')
    if depth_result['local_surface_protocol'] != {k: identity(surface_path)[k] for k in ('path', 'sha256')}:
        raise ValueError('Depth producer used a different local surface protocol')
    if depth_result['status'] != 'COMPLETED' or depth_result['model_stage'] != 'FINAL' or depth_result['method'] != 'pgsr':
        raise ValueError('Depth requires the completed historical FINAL PGSR run')
    if not render['gaussian_ply'] == depth_result['gaussian_ply'] == surface['gaussian_ply'] == eval_protocol['gaussian_ply']:
        raise ValueError('Depth/render/evaluation model identities disagree')
    render_identity_path = historical / 'surface/depth/render_identity.json'
    token = hashlib.sha256(json.dumps(render, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if read_json(render_identity_path)['config_content_sha256'] != token:
        raise ValueError('Historical depth render configuration changed')

    train = read_json(checked(train_ref)['path'])
    poses = read_json(checked(evaluation['source_poses'])['path'])
    ledger = read_json(checked(train['input_identities']['ledger'])['path'])
    normalization = train['normalization']
    if any(item['normalization'] != normalization or item['coordinate_unit'] != 'scene_unit'
           for item in (train, surface, evaluation, poses)):
        raise ValueError('Historical camera/depth normalization mismatch')
    train_by_name = {r['frame_id']: r for r in train['cameras']}
    eval_by_name = {r['frame_id']: r for r in evaluation['cameras']}
    status_by_name = {r['frame_id']: r for r in evaluation['ledger']}
    pose_by_name = {r['frame_id']: r for r in poses['records']}
    ledger_by_name = {r['frame_id']: r for r in ledger['rows']}
    protocol_by_name = {r['frame_id']: r for r in surface['cameras']}
    source_depth = {r['frame_id']: r for r in depth_result['records']}
    expected_depth = {frame_name(i) for i in range(962, 1018) if i != 965}
    if set(source_depth) != expected_depth | {'right_000963'} or set(source_depth) != set(protocol_by_name):
        raise ValueError('Historical depth support identities changed')

    views, selection = [], []
    for sequences, split, role, table in ((TRAIN_SEQUENCES, 'train', 'train', train_by_name),
                                         (TEST_SEQUENCES, 'test', 'evaluation', eval_by_name)):
        for sequence in sequences:
            name = frame_name(sequence)
            row, old = table[name], ledger_by_name[name]
            if row['physical_camera'] != 'left' or row['role'] != role or old['original_role'] != role or old['assigned_role'] != role:
                raise ValueError(f'Frame lacks the original admitted role: {name}')
            if old['record_ns'] != row['record_ns'] or old['camera'] != 'left':
                raise ValueError(f'Frame identity disagrees with the source ledger: {name}')
            refs = {key: checked(row[key]) for key in ('rgb', 'mask')}
            record = {'name': name, 'historical_role': role, 'historical_image_id': row['image_id'], **refs}
            if split == 'test':
                pose = pose_by_name[name]
                if pose['status'] != 'LOCALIZED' or status_by_name[name]['status'] != 'READY' or name in train_by_name or name in source_depth:
                    raise ValueError(f'Frame is not an independent historical development pose: {name}')
                for key in ('w2c_R', 'w2c_t', 'camera_center', 'image_id', 'source_rgb'):
                    if row[key] != pose[key]:
                        raise ValueError(f'Pinhole evaluation frame differs from frozen PnP: {name} {key}')
                record['pnp'] = {'ransac_inliers': pose['ransac_inliers'],
                                 'ransac_residual_2048_px': pose['residual_2048_px']['ransac_inliers']}
            if split == 'train' and name in source_depth:
                depth_row = source_depth[name]
                if depth_row['camera'] != protocol_by_name[name] or depth_row['camera'] != row:
                    raise ValueError(f'Historical PGSR render used a different camera: {name}')
                refs['depth'] = record['depth'] = checked(depth_row['depth'])
                record['depth_counts'] = {key: depth_row[key] for key in ('valid_pixels', 'image_domain_pixels', 'total_pixels')}
            views.append(camera_to_view(sequence, row, split, refs))
            selection.append(record)

    train_positions = np.asarray([v['c2w'] for v in views if v['split'] == 'train'])[:, :3, 3]
    for view, record in zip(views, selection):
        if view['split'] == 'test':
            center = np.asarray(view['c2w'])[:3, 3]
            record['nearest_train_distance_scene_unit'] = float(np.linalg.norm(train_positions - center, axis=1).min())

    source_root = Path(render['source_root'])
    producer_paths = ('gaussian_renderer/__init__.py',
                      'submodules/diff-plane-rasterization/cuda_rasterizer/forward.cu')
    producer = [checked({'path': str(source_root / relative), 'sha256': expected['sha256']})
                for relative in producer_paths for expected in render['source_files']
                if expected['relative_path'] == relative]
    if len(producer) != len(producer_paths):
        raise ValueError('Missing historical PGSR source fingerprints')

    manifest = {
        'schema': 'fly2twin-s20-reproduction-input/v1',
        'coordinate_unit': 'scene_unit',
        'metric_authority': 'UNKNOWN', 'gravity_authority': 'UNKNOWN',
        'normalization': normalization,
        'world_coordinates': '(raw SfM xyz - center) / radius; historical orientation is retained',
        'camera_coordinates': 'OpenCV c2w; x right, y down, z forward',
        'intrinsics': 'K uses integer pixel centers (PGSR K_index). K_colmap adds 0.5 to the principal point.',
        'depth': 'Historical PGSR plane_depth sampled at integer pixel centers. CUDA ray=(x,y,1), so its plane intersection parameter is camera z in model scene_unit.',
        'depth_input_validity': 'historical input image domain and z > historical min_camera_z and alpha > 0',
        'historical_min_camera_z': render['numerical_settings']['min_camera_z'],
        'training_selection': '72 contiguous admitted left train frames, 961–1032, including all 55 left views of the local PGSR depth export.',
        'evaluation_selection': 'Four nearest by sequence on each side from the historically localized and prepared left development evaluation views.',
        'locked_split': 'Every selected row has identical original and assigned role in the frozen source ledger. Only selected train and development evaluation pixel files were opened.',
        'training_count': len(TRAIN_SEQUENCES), 'evaluation_count': len(TEST_SEQUENCES),
        'depth_count': len(expected_depth), 'rgb_only_count': len(TRAIN_SEQUENCES) - len(expected_depth),
        'source_files': {
            'training_bundle': checked(train_ref), 'evaluation_bundle': identity(eval_path),
            'evaluation_pose': checked(evaluation['source_poses']), 'evaluation_protocol': identity(eval_protocol_path),
            'split_ledger': checked(train['input_identities']['ledger']),
            'local_surface_protocol': identity(surface_path), 'depth_render_config': identity(render_path),
            'depth_render_identity': identity(render_identity_path), 'depth_result': identity(depth_result_path),
            'historical_gaussian_model_reference': render['gaussian_ply'], 'historical_pgsr_source': producer,
            'historical_roi_sfm_support': checked(surface['selection']['support']),
        },
        'regions': [{**roi, 'mask': checked(roi['mask'])} for roi in surface['rois']],
        'historical_local_surface_bbox': surface['spatial_bbox'],
        'historical_surface_voxel_scene_unit': surface['surface']['voxel_size'],
        'frames': selection,
    }
    make_contact_sheet(folder, views)
    write_json(folder / 'selection.json', manifest)
    write_json(folder / 'views.json', views)
    print(f'{len(TRAIN_SEQUENCES)} train, {len(TEST_SEQUENCES)} conditional development evaluation, {len(expected_depth)} depth: {folder / "views.json"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--historical', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.historical, args.output)
