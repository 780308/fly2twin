"""Onboard delivery package (drone3d_onboard.export) as a recon input.

Frames are the package keyframes in package order; K is the shared CameraInfo K.
Poses are the landing-BA cameras when the package records a completed onboard BA,
otherwise the onboard LIO frame_pose poses. Both are metric camera-to-world.
"""
from pathlib import Path
import json
import numpy as np

from recon_core.io import digest


def _metadata(package):
    meta = json.loads((package/'manifest.json').read_text())
    if (not isinstance(meta, dict) or type(meta.get('schema_version')) is not int or
            meta['schema_version'] != 1 or meta.get('units') != 'meters' or
            meta.get('pose_convention', 'camera_to_world') != 'camera_to_world' or
            meta.get('world_up', '+Z') != '+Z'):
        raise ValueError('Expected a metric onboard delivery schema 1 with camera_to_world poses and +Z up')
    if (meta.get('pose_time_offset_stage', 'capture') != 'capture' or
            meta.get('backend_additional_offset_ms', 0) != 0):
        raise ValueError('delivery pose clock correction must be applied once at capture; check time offsets')
    rows = meta.get('frames')
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        raise ValueError('delivery.frames must list the package keyframes')
    size = meta.get('resolution')
    if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
        raise ValueError('delivery.resolution requires positive integer width and height')
    ba = meta.get('onboard_ba', {})
    if not isinstance(ba, dict) or type(ba.get('completed', False)) is not bool:
        raise ValueError('delivery.onboard_ba.completed must be boolean')
    declared = meta.get('hashes', {})
    if not isinstance(declared, dict):
        raise ValueError('delivery.hashes must be a map of relative paths to SHA-256 digests')
    names = ['poses.npz', *(r.get('path') for r in rows)]
    if ba.get('completed'):
        names.append(ba.get('poses'))
    for name in [*names, *declared]:
        if (not isinstance(name, str) or not name or Path(name).is_absolute() or '..' in Path(name).parts
                or not (package/name).resolve().is_relative_to(package)):
            raise ValueError(f'delivery file must stay inside its package: {name!r}')
    if declared and set(names) - declared.keys():
        raise ValueError(f'delivery.hashes missing package inputs: {sorted(set(names)-declared.keys())}')
    return meta, sorted(set(names).union(declared))


def _check_camera_info(meta, K):
    if 'camera_info' not in meta:
        return
    cameras = meta['camera_info']
    if not isinstance(cameras, list) or len(cameras) != len(K):
        raise ValueError('delivery.camera_info requires one entry per keyframe')
    for index, camera in enumerate(cameras):
        label = f'delivery.camera_info[{index}]'
        if (not isinstance(camera, dict) or
                [camera.get('width'), camera.get('height')] != meta['resolution']):
            raise ValueError(f'{label} must match delivery.resolution')
        try:
            matrix = np.asarray(camera.get('K'), dtype=float)
            distortion = np.asarray(camera.get('D', []), dtype=float)
        except (ValueError, TypeError) as exc:
            raise ValueError(f'{label} requires numeric K and D') from exc
        if (matrix.shape not in ((9,), (3, 3)) or
                not np.allclose(matrix.reshape(3, 3), K[index], rtol=0, atol=1e-8)):
            raise ValueError(f'{label}.K differs from poses.npz; restore consistent calibration')
        # Match the rectified pinhole requirement of drone3d_onboard.ba.
        if (distortion.ndim != 1 or not np.isfinite(distortion).all() or
                np.any(np.abs(distortion) > 1e-10)):
            raise ValueError(f'{label}.D requires zero distortion; rectify images and update K first')


def files(package):
    package = Path(package).resolve()
    _, names = _metadata(package)
    return [package/'manifest.json', *(package/name for name in names)]


def load(package):
    """Read the onboard camera table, checking the identities before joining any rows."""
    package = Path(package).resolve()
    meta, _ = _metadata(package)
    for name, expected in meta.get('hashes', {}).items():
        if digest(package/name) != expected:
            raise ValueError(f'delivery hash mismatch for {name}; restore the original package')
    with np.load(package/'poses.npz', allow_pickle=False) as z:
        ids, stamps, c2w, K = z['frame_ids'], z['timestamp_ns'], z['c2w'], z['K']
    rows = meta['frames']
    n = len(rows)
    if (ids.shape != (n,) or stamps.shape != (n,) or ids.dtype.kind not in 'iu' or
            stamps.dtype.kind not in 'iu' or K.shape != (n, 3, 3) or c2w.shape != (n, 4, 4)):
        raise ValueError('delivery.frames and poses.npz require matching counts, integer IDs and clocks, K and c2w')
    _check_camera_info(meta, K)
    for index, row in enumerate(rows):
        if type(row.get('frame_id')) is not int or row['frame_id'] != int(ids[index]):
            raise ValueError(f'delivery.frames[{index}].frame_id differs from poses.npz')
        if 'timestamp_ns' in row and (type(row['timestamp_ns']) is not int or
                                      row['timestamp_ns'] != int(stamps[index])):
            raise ValueError(f'delivery.frames[{index}].timestamp_ns differs from poses.npz')
    source = 'onboard LIO frame_pose'
    ba = meta.get('onboard_ba')
    if ba and ba.get('completed'):
        with np.load(package/ba['poses'], allow_pickle=False) as z:
            if z['frame_ids'].dtype.kind not in 'iu' or not np.array_equal(z['frame_ids'], ids):
                raise ValueError('Landing BA cameras do not match delivery frame IDs')
            if 'timestamp_ns' in z and not np.array_equal(z['timestamp_ns'], stamps):
                raise ValueError('Landing BA cameras do not match delivery timestamps')
            c2w = z['c2w']
            if c2w.shape != (n, 4, 4):
                raise ValueError('Landing BA delivery must contain one 4x4 pose per keyframe')
        source = 'landing global BA'
    if not np.allclose(K, K[0], rtol=0, atol=1e-8):
        raise ValueError('Onboard delivery frames do not share one camera')
    frames = [dict(frame_id=int(i), timestamp_ns=int(t), path=str(package/row['path']), c2w=pose.tolist())
              for i, t, row, pose in zip(ids, stamps, rows, c2w, strict=True)]
    return dict(K=K[0].tolist(), resolution=meta['resolution'], frames=frames,
                delivery_verified_hashes=len(meta.get('hashes', {}))), source
