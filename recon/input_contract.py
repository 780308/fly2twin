# SPDX-License-Identifier: Apache-2.0
"""Version 1 calibrated RGB/RGB-D adapter to the legacy optical pinhole slots."""
from pathlib import Path

import numpy as np

from .geometry.transforms import resize_K


_I64_MAX = np.iinfo(np.int64).max


def _keys(value, required, optional, label):
    if not isinstance(value, dict):
        raise ValueError(f'{label} must be a mapping')
    missing = set(required)-value.keys()
    extra = value.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f'{label}: missing fields {sorted(missing)}; unrecognized fields {sorted(extra)}')


def _ints(value, count, minimum, label):
    if not isinstance(value, (tuple, list)) or len(value) != count or any(
            type(v) is not int or v < minimum or v > _I64_MAX for v in value):
        raise ValueError(f'{label} requires {count} integers >= {minimum} within int64')
    return value


def validate_K(K, label='K'):
    K = np.asarray(K, dtype=float)
    if (K.shape[-2:] != (3, 3) or not np.isfinite(K).all() or
            np.any(K[..., (0, 1), (0, 1)] <= 0) or not np.allclose(K[..., 2, :], [0, 0, 1], atol=1e-9) or
            not np.allclose(K[..., (0, 1), (1, 0)], 0, atol=1e-9)):
        raise ValueError(f'{label} must be a finite zero-skew pinhole calibration with positive fx/fy')
    return K


def canonical_pose(raw, direction, units, label):
    pose = np.asarray(raw, dtype=float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all() or
            not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-8)):
        raise ValueError(f'{label} must be a finite homogeneous 4x4 pose')
    rotation = pose[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6):
        raise ValueError(f'{label} must have a proper rotation')
    if direction == 'w2c':
        pose = np.linalg.inv(pose)
    if units == 'mm':
        pose[:3, 3] /= 1000
    return pose.tolist()


def adapt_manifest(manifest, path, cfg):
    _keys(manifest, ('schema_version', 'resolution', 'calibration', 'frames', 'K', 'world_up'),
          ('depth',), 'manifest')
    if type(manifest['schema_version']) is not int or manifest['schema_version'] != 1:
        raise ValueError('manifest.schema_version must be 1')
    if cfg.get('cameras') or cfg.get('body_poses') or cfg.get('pose', {}).get('provider', 'external') != 'external':
        raise ValueError('Version 1 manifest embeds calibrated poses; remove conflicting cameras/body_poses and use external pose')
    if cfg.get('pose', {}).get('refine', 'none') != 'none':
        raise ValueError('Version 1 manifest uses its declared calibration; remove pose.refine before import')
    calibration = manifest['calibration']
    _keys(calibration, ('camera_axes', 'distortion', 'pixel_centers', 'pose_direction', 'pose_units', 'scale_source', 'world_frame'),
          ('source_resolution', 'crop'), 'manifest.calibration')
    if calibration['camera_axes'] != 'opencv' or calibration['distortion'] != 'none':
        raise ValueError('Version 1 requires undistorted optical cameras with camera_axes: opencv (right/down/forward)')
    centers = calibration['pixel_centers']
    direction, units = calibration['pose_direction'], calibration['pose_units']
    if centers not in ('integer', 'half_integer') or direction not in ('c2w', 'w2c') or units not in ('m', 'mm', 'relative'):
        raise ValueError('Invalid calibration pixel_centers, pose_direction or pose_units; use integer/half_integer, c2w/w2c, m/mm/relative')
    for field in ('scale_source', 'world_frame'):
        if not isinstance(calibration[field], str) or not calibration[field].strip():
            raise ValueError(f'manifest.calibration.{field} is required')
    if units != 'relative' and calibration['scale_source'].strip().casefold() == 'unknown':
        raise ValueError('A metric pose requires a known scale_source; declare pose_units: relative if scale is unknown')
    if 'scale_source' in cfg.get('pose', {}):
        raise ValueError('Version 1 manifest already declares its scale_source; remove pose.scale_source from the configuration')
    if cfg.get('pose', {}).get('metric'):
        raise ValueError('Version 1 uses its declared scale source; do not also provide pose.metric')
    pose_units = 'arbitrary' if units == 'relative' else 'meters'
    if cfg.get('pose', {}).get('units', pose_units) != pose_units:
        raise ValueError('pose.units contradicts manifest.calibration.pose_units')
    up = np.asarray(manifest['world_up'], float)
    if up.shape != (3,) or not np.isfinite(up).all() or not np.isclose(np.linalg.norm(up), 1, atol=1e-7):
        raise ValueError('manifest.world_up must be a finite unit vector in the declared world_frame')
    width, height = _ints(manifest['resolution'], 2, 1, 'manifest.resolution')
    sw, sh = _ints(calibration.get('source_resolution', [width, height]), 2, 1, 'calibration.source_resolution')
    if 'crop' in calibration and 'source_resolution' not in calibration:
        raise ValueError('calibration.crop requires calibration.source_resolution')
    x, y, cw, ch = _ints(calibration.get('crop', [0, 0, sw, sh]), 4, 0, 'calibration.crop')
    if not cw or not ch or x+cw > sw or y+ch > sh:
        raise ValueError('calibration.crop must be a positive crop inside source_resolution')
    K = validate_K(manifest['K'], 'manifest.K')
    if K.shape != (3, 3):
        raise ValueError('manifest.K must be a single 3x3 matrix')
    K[:2, 2] -= np.asarray([x, y]) + (.5 if centers == 'half_integer' else 0)
    K = resize_K(K, width, height, cw, ch)

    depth = manifest.get('depth')
    if depth is not None:
        _keys(depth, ('unit', 'convention', 'registered_to_rgb', 'max_time_delta_ns'), ('scale_to_m',), 'manifest.depth')
        if depth['unit'] not in ('m', 'mm', 'encoded') or depth['convention'] not in ('optical_z', 'ray_distance'):
            raise ValueError('manifest.depth needs unit m/mm/encoded and convention optical_z/ray_distance')
        if depth['registered_to_rgb'] is not True:
            raise ValueError('Provide depth registered to the RGB optical intrinsics')
        _ints([depth['max_time_delta_ns']], 1, 0, 'depth.max_time_delta_ns')
        if depth['unit'] == 'encoded':
            scale = depth.get('scale_to_m')
            if type(scale) not in (int, float) or not np.isfinite(scale) or scale <= 0:
                raise ValueError('Encoded depth requires a positive, finite scale_to_m')
        elif 'scale_to_m' in depth:
            raise ValueError('scale_to_m applies only to depth.unit encoded; m/mm already set the conversion')

    if not isinstance(manifest['frames'], list):
        raise ValueError('manifest.frames must be an array')
    rows, ids = [], set()
    for row in manifest['frames']:
        _keys(row, ('frame_id', 'timestamp_ns', 'path', 'pose'),
              ('depth_path', 'depth_timestamp_ns', 'depth_pose', 'mask_path'), 'manifest frame')
        i, timestamp = _ints([row['frame_id'], row['timestamp_ns']], 2, 0, 'frame_id and timestamp_ns')
        if i in ids:
            raise ValueError(f'Duplicate frame_id {i}; provide one row per frame')
        ids.add(i)
        if not isinstance(row['path'], str) or not row['path']:
            raise ValueError(f'Frame {i} path must be a nonempty RGB path')
        item = dict(frame_id=i, timestamp_ns=timestamp, path=row['path'],
                    c2w=canonical_pose(row['pose'], direction, units, f'Frame {i} pose'))
        if set(row) & {'depth_path', 'depth_timestamp_ns', 'depth_pose', 'mask_path'}:
            if depth is None:
                raise ValueError(f'Frame {i} has depth fields but manifest.depth is missing')
            if 'depth_path' not in row or 'depth_timestamp_ns' not in row:
                raise ValueError(f'Frame {i} requires both depth_path and depth_timestamp_ns')
            ds = _ints([row['depth_timestamp_ns']], 1, 0, f'Frame {i} depth_timestamp_ns')[0]
            if abs(ds-timestamp) > depth['max_time_delta_ns']:
                raise ValueError(f'Frame {i} depth_timestamp_ns differs from RGB by {abs(ds-timestamp)} ns; '
                                 f"limit is {depth['max_time_delta_ns']} ns. Check clock domains or re-associate")
            item['depth_timestamp_ns'] = ds
            for key in ('depth_path', 'mask_path'):
                if key in row:
                    if not isinstance(row[key], str) or not row[key]:
                        raise ValueError(f'Frame {i} {key} must be a nonempty path')
                    item[key] = str((Path(path).resolve().parent/Path(row[key]).expanduser()).resolve())
            if 'depth_pose' in row:
                item['depth_c2w'] = canonical_pose(row['depth_pose'], direction, units, f'Frame {i} depth_pose')
        rows.append(item)
    rows.sort(key=lambda r: r['frame_id'])
    result = dict(schema_version=1, resolution=[width, height], world_up=up.tolist(), K=K.tolist(), frames=rows,
                  input_calibration=dict(source=calibration, pose_units=pose_units, rgb_order='RGB',
                                       pixel_centers='integer', camera_axes='opencv', pose_direction='c2w'))
    if depth is not None:
        result['depth'] = depth
    return result


def validate_split(selection, ids):
    """Validate exact integer membership before any cast, slicing or set comparison."""
    if not isinstance(selection, dict):
        raise ValueError('Frozen split must be a JSON mapping')

    def vector(field):
        values = selection.get(field)
        if (not isinstance(values, list) or any(type(v) is not int for v in values)
                or len(values) != len(set(values))):
            raise ValueError(f'Frozen split {field} requires a list of unique integers')
        return values

    for key in ('train', 'test'):
        indices = vector(key + '_indices')
        if any(i < 0 or i >= len(ids) for i in indices):
            raise ValueError(f'Frozen split {key}_indices outside prepared frame range [0,{len(ids)})')
        field = key + '_frame_ids'
        if field in selection and vector(field) != ids[indices].tolist():
            raise ValueError(f'Frozen split {field} disagrees with {key}_indices after frame selection')
    if set(selection['train_indices']).intersection(selection['test_indices']):
        raise ValueError('Frozen split has overlapping train_indices and test_indices')
    subsets = set()
    for field in ('holdout_frame_ids', 'interpolation_frame_ids'):
        if field in selection:
            values = vector(field)
            if subsets.intersection(values):
                raise ValueError('Frozen split holdout and interpolation subsets overlap')
            subsets.update(values)
