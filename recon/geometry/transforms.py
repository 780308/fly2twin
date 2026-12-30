# SPDX-License-Identifier: Apache-2.0
"""T_AB maps B coordinates into A; optical camera axes are right/down/forward."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def transform(translation, quaternion_xyzw):
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat(quaternion_xyzw).as_matrix()
    out[:3, 3] = translation
    return out


def deduplicate(times, positions, quaternions):
    """Drop identical consecutive poses, never discard a pure rotation."""
    r = Rotation.from_quat(quaternions).as_matrix()
    keep = np.r_[True, np.any(np.diff(positions, axis=0) != 0, axis=1) |
                 np.any(np.abs(np.diff(r, axis=0)) > 1e-12, axis=(1, 2))]
    return times[keep], positions[keep], quaternions[keep]


def _nanoseconds(samples, label):
    samples = np.asarray(samples)
    if (samples.ndim != 1 or samples.dtype.kind not in 'iu' or
            (samples.dtype.kind == 'u' and np.any(samples > np.iinfo(np.int64).max))):
        raise ValueError(f'{label} must be a vector of int64 nanosecond timestamps')
    return samples.astype(np.int64, copy=False)


def trajectory_samples(times, positions, quaternions):
    """Keep stationary intervals. Collapse only identical samples at the same instant."""
    times = _nanoseconds(times, 'body_poses.timestamp_ns')
    positions, quaternions = np.asarray(positions, float), np.asarray(quaternions, float)
    if (len(times) < 2 or positions.shape != (len(times), 3) or quaternions.shape != (len(times), 4)
            or not np.isfinite(positions).all() or not np.isfinite(quaternions).all()
            or (np.linalg.norm(quaternions, axis=1) < 1e-12).any()):
        raise ValueError('body_poses needs at least two samples with finite XYZ and nonzero xyzw quaternions')
    if np.any(times[1:] < times[:-1]):
        raise ValueError('body_poses.timestamp_ns must be in chronological order')
    repeated = times[1:] == times[:-1]
    if repeated.any():
        rotations = Rotation.from_quat(quaternions).as_matrix()
        changed = (np.any(np.diff(positions, axis=0) != 0, axis=1) |
                   np.any(np.abs(np.diff(rotations, axis=0)) > 1e-12, axis=(1, 2)))
        if (repeated & changed).any():
            timestamp = times[np.flatnonzero(repeated & changed)[0]]
            raise ValueError(f'Conflicting body poses at timestamp_ns={timestamp}; check the trajectory clock')
    keep = np.r_[True, ~repeated]
    return times[keep], positions[keep], quaternions[keep]


def interpolate(query_ns, times_ns, positions, quaternions, body_from_camera=None, offset_ms=0):
    times_ns = _nanoseconds(times_ns, 'pose timestamps')
    if len(times_ns) < 2 or np.any(times_ns[1:] <= times_ns[:-1]):
        raise ValueError('Need at least two strictly increasing pose timestamps')
    limits = np.iinfo(np.int64)
    if int(times_ns[-1]) - int(times_ns[0]) > limits.max:
        raise ValueError('Pose duration exceeds the int64 range; check timestamp units')
    query = _nanoseconds(query_ns, 'image timestamps')
    if not np.isfinite(offset_ms) or abs(offset_ms) > limits.max / 1e6:
        raise ValueError('time_offset_ms must be finite and within the int64 clock range')
    delta = round(float(offset_ms) * 1e6)
    if (not limits.min <= delta <= limits.max or
            (query.size and (int(query.min())+delta < limits.min or int(query.max())+delta > limits.max))):
        raise ValueError('time_offset_ms would overflow the timestamp range; check the clock domains')
    query = query + delta
    valid = (query >= times_ns[0]) & (query <= times_ns[-1])
    a = (times_ns - times_ns[0]) / 1e9
    b = (np.clip(query, times_ns[0], times_ns[-1]) - times_ns[0]) / 1e9
    poses = np.tile(np.eye(4), (len(query), 1, 1))
    poses[:, :3, :3] = Slerp(a, Rotation.from_quat(quaternions))(b).as_matrix()
    poses[:, :3, 3] = np.stack([np.interp(b, a, positions[:, k]) for k in range(3)], 1)
    if body_from_camera is not None:
        poses = poses @ np.asarray(body_from_camera)
    return poses, valid


def resize_K(K, width, height, source_width, source_height):
    sx, sy = width / source_width, height / source_height
    return np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]]) @ K


def normalization(poses, train, fixed=None):
    if fixed is not None:
        center = np.asarray(fixed['normalization_center'], dtype=np.float64)
        meters, scale = float(fixed['meters_per_unit']), float(fixed['scene_scale'])
    else:
        centers = poses[train, :3, 3]
        center = centers.mean(0)
        meters = float(np.linalg.norm(centers-center, axis=1).max())
        locations = (poses[:, :3, 3]-center)/meters if meters > 0 else centers
        scale = float(np.linalg.norm(locations-locations.mean(0), axis=1).max()) * 1.1
    if not np.isfinite(center).all() or not np.isfinite([meters, scale]).all() or min(meters, scale) <= 0:
        raise ValueError('Degenerate normalization; supply a valid fixed normalization')
    return center, meters, scale
