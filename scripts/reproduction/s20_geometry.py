"""Adapt historical PGSR camera-z and run the Fly2Twin CPU fusion ablation."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter, minimum_filter

from s20_prepare import checked, identity, read_json, write_json

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recon.depth.backends import plan_windows
from recon_core import fusion, revisit
from recon_core.ply import write_ply

STRIDE = 2
WORKING_UNITS_PER_SCENE_UNIT = 16.0
MAX_POINTS = 300_000


def quantiles(data):
    if not len(data):
        return {}
    return dict(zip(('min', 'p05', 'p50', 'p90', 'p95', 'p99', 'max'),
                    map(float, np.quantile(data, (0, .05, .5, .9, .95, .99, 1)))))


def load_image(path, mode):
    with Image.open(path) as image:
        return np.asarray(image.convert(mode))


def backproject(rows, cols, depth, pose, K):
    ray = np.stack(((cols - K[0, 2]) / K[0, 0], (rows - K[1, 2]) / K[1, 1], np.ones_like(depth)), axis=1)
    return (ray * depth[:, None]) @ pose[:3, :3].T + pose[:3, 3]


def project(points, pose, K):
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    u = K[0, 0] * camera[:, 0] / camera[:, 2] + K[0, 2]
    v = K[1, 1] * camera[:, 1] / camera[:, 2] + K[1, 2]
    return camera[:, 2], u, v


def inspect_depth(view, record, near_z):
    source = checked(record['depth'])
    with np.load(source['path'], allow_pickle=False) as item:
        z, alpha, domain, valid = (item[k] for k in ('depth_z', 'alpha', 'image_domain_mask', 'valid'))
    if z.shape != (view['height'], view['width']) or any(a.shape != z.shape for a in (alpha, domain, valid)):
        raise ValueError(f'Depth/image dimensions differ for {view["name"]}')
    if any(a.dtype != np.bool_ for a in (domain, valid)):
        raise ValueError(f'Historical masks must be bool for {view["name"]}')
    if not np.array_equal(domain, load_image(view['mask'], 'L') != 0):
        raise ValueError(f'Depth/export mask differs from RGB domain for {view["name"]}')
    if not (np.isfinite(z[domain]).all() and np.isfinite(alpha[domain]).all()):
        raise ValueError(f'Historical nonfinite camera-z/alpha for {view["name"]}')
    if not np.array_equal(valid, domain & (z > near_z) & (alpha > 0)):
        raise ValueError(f'CAMERA-Z/alpha valid predicate differs for {view["name"]}')
    expected = record['depth_counts']
    if int(valid.sum()) != expected['valid_pixels'] or int(domain.sum()) != expected['image_domain_pixels']:
        raise ValueError(f'Historical counts disagree for {view["name"]}')

    pose, K = np.asarray(view['c2w']), np.asarray(view['K'])
    rows, cols = np.nonzero(valid[::32, ::32])
    rows *= 32
    cols *= 32
    depth = z[rows, cols].astype(np.float64)
    points = backproject(rows, cols, depth, pose, K)
    recovered_z, u, v = project(points, pose, K)
    px_error = float(np.max(np.hypot(u - cols, v - rows)))
    z_error = float(np.abs(recovered_z - depth).max())
    if px_error > 1e-7 or z_error > 1e-10:
        raise ValueError(f'Camera-z backprojection round trip failed for {view["name"]}')
    return z, alpha, valid, {'roundtrip_pixels': len(depth), 'max_roundtrip_uv_px': px_error,
                             'max_roundtrip_camera_z_scene_unit': z_error}


def prepare(root):
    started = time.monotonic()
    folder = root / 'input'
    views_path, selection_path = folder / 'views.json', folder / 'selection.json'
    views, manifest = read_json(views_path), read_json(selection_path)
    views = [view for view in views if view['split'] == 'train' and view['depth']]
    records = {item['name']: item for item in manifest['frames']}
    if len(views) != manifest['depth_count'] or any(view['depth_to_world_scale'] != 1. for view in views):
        raise ValueError('Unexpected train depth coverage or scale')
    poses = np.asarray([view['c2w'] for view in views])
    K = np.asarray([view['K'] for view in views])
    K[:, :2, :] /= STRIDE
    depths, good_masks, inspected = [], [], []
    factor = WORKING_UNITS_PER_SCENE_UNIT
    near, far = np.asarray(fusion.DEPTH_RANGE_M) / factor
    for view in views:
        z, alpha, valid, check = inspect_depth(view, records[view['name']], manifest['historical_min_camera_z'])
        sampled_z, sampled_valid = z[::STRIDE, ::STRIDE], valid[::STRIDE, ::STRIDE]
        clipped = sampled_valid & (sampled_z > near) & (sampled_z < far)
        # Compare edge depths only where the whole stencil has real depth.
        clean_z = np.where(sampled_valid, sampled_z, 0).astype(np.float32)
        stencil_valid = minimum_filter(sampled_valid, size=3)
        range_z = maximum_filter(clean_z, size=3) - minimum_filter(clean_z, size=3)
        good = clipped & stencil_valid & (range_z <= fusion.EDGE_REL * clean_z)
        depths.append(clean_z)
        good_masks.append(good)
        inspected.append({'frame': view['name'], **check,
                          'source_valid_pixels': int(valid.sum()), 'sampled_valid_pixels': int(sampled_valid.sum()),
                          'sampled_near_far_pixels': int(clipped.sum()), 'sampled_fusion_candidates': int(good.sum()),
                          'source_valid_z_scene_unit': quantiles(sampled_z[sampled_valid]),
                          'source_valid_alpha': quantiles(alpha[::STRIDE, ::STRIDE][sampled_valid])})

    ids = np.asarray([v['id'] for v in views])
    windows = plan_windows(ids, first=24, new=16, overlap=8)
    owners = np.full(len(ids), -1)
    for code, window in enumerate(windows):
        owners[np.searchsorted(ids, window['new'])] = code
    if (owners < 0).any() or len(windows) < 2:
        raise ValueError('Every training depth needs a chronological window owner')

    output_path = folder / 'prepared_camera_z.npz'
    temporary = output_path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, ids=ids, poses=poses, K=K, depth=np.asarray(depths),
                        good=np.asarray(good_masks), owners=owners)
    temporary.replace(output_path)
    center = poses[:, :3, 3].mean(axis=0)
    write_json(folder / 'depth_alignment.json', {
        'authority': 'camera/depth identity check and numerical round trip; both PnP and depth inherit the historical scene bundle',
        'input_identities': {'views': identity(views_path), 'selection': identity(selection_path),
                             'cache': identity(output_path)},
        'coordinate_unit': 'scene_unit', 'working_units_per_scene_unit': factor,
        'working_origin_scene_unit': center.tolist(), 'native_fusion_depth_range_scene_unit': [float(near), float(far)],
        'native_base_voxel_scene_unit': fusion.VOXEL_M / factor,
        'scale_authority': 'single internal numerical similarity for the metre-oriented core. The 4-unit ceiling becomes 0.25 scene_unit, above the four frozen anchor-ROI p99s, and cloud coordinates are restored to scene_unit.',
        'coverage': {'train_views': manifest['training_count'], 'view_count': len(views), 'stride': STRIDE,
                     'selected_grid': 'full-resolution sample at (2u, 2v); divide K first two rows by 2'},
        'original_source_mask': 'exact full-resolution image-domain equality and exact original valid = domain & camera-z > min-camera-z & alpha > 0, checked for all depth views',
        'sample_filter': 'original valid mask, native camera-z working interval, valid 3x3 stencil and native relative depth-edge filter; no median cutoff on PGSR alpha',
        'windows': [{'id': w['id'], 'new': w['new'], 'members': w['idx']} for w in windows],
        'source': '55 historical PGSR FINAL depth views, single pass, chronological windows. Only gradient-supported cross-window constraints are available.',
        'frames': inspected,
        'wall_seconds': time.monotonic() - started,
    })
    print(f'Prepared {len(ids)} verified camera-z maps in {time.monotonic() - started:.1f}s', flush=True)


def save_initial(path, points, colors):
    temporary = path.with_suffix('.tmp.npz')
    np.savez(temporary, points=points.astype(np.float32), colors=colors.astype(np.float32))
    temporary.replace(path)


def fusion_inputs(root):
    source = read_json(root / 'input/depth_alignment.json')
    views = {v['id']: v for v in read_json(checked(source['input_identities']['views'])['path'])}
    checked(source['input_identities']['selection'])
    with np.load(checked(source['input_identities']['cache'])['path'], allow_pickle=False) as item:
        ids, poses, K, depth, good, owners = (item[k] for k in ('ids', 'poses', 'K', 'depth', 'good', 'owners'))
    factor, center = source['working_units_per_scene_unit'], np.asarray(source['working_origin_scene_unit'])
    poses[:, :3, 3] = (poses[:, :3, 3] - center) * factor
    depth *= factor
    return source, views, factor, center, ids, poses, K, depth, good, owners


def fuse_frames(views, ids, poses, K, depth, good, owners, corrections):
    neighbors = fusion.partners(poses)
    point_frames, color_frames, frame_reports = [], [], []
    for i, view_id in enumerate(ids):
        points, keep = fusion.frame_points(i, poses, K, depth, good, neighbors)
        bgr = load_image(views[view_id]['image'], 'RGB')[::STRIDE * 2, ::STRIDE * 2, ::-1]
        point_frames.append(points)
        color_frames.append(fusion.frame_colors(bgr, keep))
        frame_reports.append({'frame': views[view_id]['name'], 'window': int(owners[i]), 'log_revisit_scale': float(corrections[i]),
                              'revisit_depth_factor': float(np.exp(corrections[i])), 'pre_voxel_points': len(points),
                              'fusion_neighbor_frame_ids': [int(ids[j]) for j in neighbors[i]]})
    return point_frames, color_frames, frame_reports


def fuse(root, mode):
    started = time.monotonic()
    source, views, factor, center, ids, poses, K, depth, good, owners = fusion_inputs(root)
    output = root / 'geometry' / mode
    output.mkdir(parents=True, exist_ok=True)
    corrections = np.zeros(len(ids))
    revisit_report = None
    if mode == 'on':
        corrections, raw = revisit.frame_log_scale_corrections(poses, K, depth, good, owners)
        depth *= np.exp(corrections).astype(np.float32)[:, None, None]
        revisit_report = {key: value for key, value in raw.items() if key != 'rounds'}
        revisit_report['rounds'] = [
            {'gate_scene_unit': row['gate_m'] / factor, 'matches': row['matches'],
             'residual_median_scene_unit': row['residual_median_m'] / factor} for row in raw['rounds']]
    point_frames, color_frames, frame_reports = fuse_frames(views, ids, poses, K, depth, good, owners, corrections)
    xyz, rgb, info = fusion.cloud_from_frames(point_frames, color_frames, MAX_POINTS)
    xyz = xyz / factor + center
    if len(xyz) < 4 or not (np.isfinite(xyz).all() and np.isfinite(rgb).all()) or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError('Invalid fused initialization')
    path = output / 'initial.npz'
    save_initial(path, xyz, rgb)
    write_ply(output / 'cloud.ply', xyz, rgb, 'S20 outdoor1 historical normalized scene_unit; gravity and metric scale unknown')
    report = {'mode': mode, 'revisit_enabled': mode == 'on', 'revisit': revisit_report,
              'coordinate_unit': 'scene_unit', 'geometry_views': len(ids), 'train_rgb_views': source['coverage']['train_views'],
              'point_count': len(xyz), 'base_voxel_points': info['points_2cm'], 'voxel_scene_unit': info['voxel_m'] / factor,
              'bounds_scene_unit': [xyz.min(axis=0).tolist(), xyz.max(axis=0).tolist()],
              'max_points': MAX_POINTS, 'frames': frame_reports,
              'input_alignment': identity(root / 'input/depth_alignment.json'),
              'initial': identity(path), 'cloud': identity(output / 'cloud.ply'),
              'wall_seconds': time.monotonic() - started}
    write_json(output / 'report.json', report)
    print(f'{mode}: {len(xyz)} points; {time.monotonic() - started:.1f}s', flush=True)


def export_windows(root):
    source, views, factor, center, ids, poses, K, depth, good, owners = fusion_inputs(root)
    results = {}
    for mode in ('off', 'on'):
        output = root / 'geometry' / mode / 'windows'
        output.mkdir(parents=True, exist_ok=True)
        arm = read_json(output.parent / 'report.json')
        corrections = np.asarray([row['log_revisit_scale'] for row in arm['frames']])
        mode_depth = depth * np.exp(corrections).astype(np.float32)[:, None, None]
        points, colors, _ = fuse_frames(views, ids, poses, K, mode_depth, good, owners, corrections)
        results[mode] = []
        for code, window in enumerate(source['windows']):
            stop = int(np.searchsorted(owners, code, side='right'))
            xyz, rgb, info = fusion.cloud_from_frames(points[:stop], colors[:stop], MAX_POINTS)
            xyz = xyz / factor + center
            path = output / f'window_{code:03d}.ply'
            write_ply(path, xyz, rgb, 'S20 cumulative window-owned samples in historical normalized scene_unit')
            results[mode].append({'window_id': window['id'], 'through_frame': int(ids[stop - 1]),
                                  'frames': stop, 'added_depth_frames': window['new'],
                                  'points': info['points'], 'voxel_scene_unit': info['voxel_m'] / factor,
                                  'cloud': identity(path)})
        with np.load(checked(arm['initial'])['path'], allow_pickle=False) as final:
            if not (np.array_equal(final['points'], xyz.astype(np.float32)) and np.array_equal(final['colors'], rgb.astype(np.float32))):
                raise ValueError(f'Last cumulative window differs from original {mode} result')
    write_json(root / 'geometry' / 'windows.json', {
        'description': 'Cumulative windows from the final per-frame support, with fixed scale per arm. All windows are available during neighbor tests and the correction solve, so this evidence describes contribution growth.',
        'coordinate_unit': 'scene_unit', 'variants': results,
    })
    print('Cumulative window clouds exported and checked against both final arms.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', required=True, choices=('prepare', 'off', 'on', 'windows'))
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.root)
    elif args.stage == 'windows':
        export_windows(args.root)
    else:
        fuse(args.root, args.stage)
