# SPDX-License-Identifier: Apache-2.0
"""Decode pre-associated RGB-D in the colour camera's optical convention."""
from pathlib import Path

import numpy as np

from recon.geometry.transforms import resize_K
from recon.io.common import dump


def _read(path, frame_id, field, resolution):
    import cv2

    path = Path(path)
    try:
        if path.suffix.lower() == '.npy':
            values = np.load(path, allow_pickle=False)
        elif path.suffix.lower() == '.png':
            values = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        else:
            raise ValueError('expected NPY or single-channel PNG')
    except (OSError, ValueError, cv2.error) as exc:
        raise ValueError(f'Frame {frame_id} {field} cannot be decoded at {path}: {exc}') from exc
    if values is None or values.shape != tuple(reversed(resolution)) or values.dtype.kind not in 'buif':
        raise ValueError(f'Frame {frame_id} {field} needs a numeric single-channel array of RGB resolution {resolution}: {path}')
    return values


def _native_depth(row, spec, resolution, K):
    frame = row['frame_id']
    values = _read(row['depth_path'], frame, 'depth_path', resolution)
    valid = np.isfinite(values) & (values > 0)
    if row.get('mask_path'):
        mask = _read(row['mask_path'], frame, 'mask_path', resolution)
        if not np.isin(mask, (0, 1, 255)).all():
            raise ValueError(f'Frame {frame} mask_path needs a binary mask with values 0/1 or 0/255')
        valid &= mask != 0
    scale = {'m': 1, 'mm': .001, 'encoded': spec.get('scale_to_m')}[spec['unit']]
    z = np.zeros_like(values, dtype=np.float64)
    z[valid] = values[valid] * scale
    if spec['convention'] == 'ray_distance':
        yy, xx = np.nonzero(valid)
        ray_norm = np.sqrt(1 + ((xx-K[0, 2])/K[0, 0])**2 + ((yy-K[1, 2])/K[1, 1])**2)
        z[valid] /= ray_norm
    if not np.isfinite(z).all() or np.any(z > np.finfo(np.float32).max):
        raise ValueError(f'Frame {frame} depth values overflow metres; check manifest.depth unit and scale_to_m')
    return z, int(np.count_nonzero(valid))


def _change_camera(z, K, rgb_pose, depth_pose):
    """Forward-project measured samples into the colour exposure; keep the nearest z."""
    vv, uu = np.nonzero(z)
    optical_z = z[vv, uu]
    xyz = np.column_stack(((uu-K[0, 2])/K[0, 0], (vv-K[1, 2])/K[1, 1], np.ones(len(uu))))
    relative = np.linalg.solve(rgb_pose, depth_pose)
    xyz = (xyz * optical_z[:, None]) @ relative[:3, :3].T + relative[:3, 3]
    xyz = xyz[xyz[:, 2] > 0]
    tx = np.rint(K[0, 0]*xyz[:, 0]/xyz[:, 2] + K[0, 2])
    ty = np.rint(K[1, 1]*xyz[:, 1]/xyz[:, 2] + K[1, 2])
    height, width = z.shape
    inside = (tx >= 0) & (tx < width) & (ty >= 0) & (ty < height)
    result = np.full(z.shape, np.inf)
    np.minimum.at(result, (ty[inside].astype(int), tx[inside].astype(int)), xyz[inside, 2])
    result[~np.isfinite(result)] = 0
    return result


def build(cfg, out, data):
    manifest = data['manifest']
    if 'input_calibration' not in manifest or 'depth' not in manifest:
        raise ValueError('Registered depth requires a version 1 calibrated manifest with a depth section')
    if data['arbitrary_scale']:
        raise ValueError('Registered metric depth requires metric external poses; provide a known pose scale')
    spec = manifest['depth']
    sw, sh = manifest['resolution']
    width, height = cfg.get('resolution', [sw, sh])
    cols = np.rint((np.arange(width)+.5)*sw/width-.5).astype(int)
    rows = np.rint((np.arange(height)+.5)*sh/height-.5).astype(int)
    frames = manifest['frames']
    shape = (len(frames), height, width)
    depths = np.lib.format.open_memmap(out/'depth_m.npy', mode='w+', dtype='float32', shape=shape)
    masks = np.lib.format.open_memmap(out/'good.npy', mode='w+', dtype='bool', shape=shape)
    depths[:] = 0
    masks[:] = False
    minimum = cfg.get('min_valid_fraction', .01)
    frame_reports = []
    for ix in data['train_indices']:
        row = frames[ix]
        frame = row['frame_id']
        if 'depth_path' not in row:
            raise ValueError(f'Frame {frame} training depth_path is missing; supply registered depth or explicitly update the split')
        K = data['K_native'][ix]
        z, native_count = _native_depth(row, spec, [sw, sh], K)
        uses_pose = 'depth_c2w' in row
        if uses_pose:
            if not np.allclose(row['depth_c2w'], data['c2w_m'][ix], rtol=0, atol=1e-12):
                z = _change_camera(z, K, data['c2w_m'][ix], np.asarray(row['depth_c2w']))
        resized = z[np.ix_(rows, cols)].astype(np.float32)
        valid = resized > 0
        count = int(valid.sum())
        if count/valid.size < minimum:
            raise ValueError(f'Frame {frame} has {count}/{valid.size} valid registered depth pixels; '
                             f'need depth.min_valid_fraction={minimum}. Check scale, mask, sync and registration')
        depths[ix], masks[ix] = resized, valid
        frame_reports.append(dict(frame_id=frame, native_valid_pixels=native_count, valid_pixels=count,
                                  native_pixels=sw*sh, pixels=valid.size, used_depth_pose=uses_pose,
                                  delta_ns=row['depth_timestamp_ns']-row['timestamp_ns']))
    depths.flush()
    masks.flush()
    np.savez(out/'frames.npz', frame_ids=data['frame_ids'],
             K=resize_K(data['K_native'], width, height, sw, sh))
    dump(out/'report.json', dict(backend='registered', source_units=spec['unit'], source_depth_convention=spec['convention'],
                                depth_convention='optical_z', units='meters', resolution=[width, height],
                                frame_reports=frame_reports, withheld_depth_ids=data['frame_ids'][data['test_indices']].tolist()))
