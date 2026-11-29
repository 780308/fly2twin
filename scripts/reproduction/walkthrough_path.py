"""Build the S20 walkthrough timeline from the frozen left training cameras."""
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from recon.geometry.transforms import interpolate, resize_K
from s20_prepare import checked, read_json

FPS = 30
SIZE = 1024
FRAME_COUNT = 1965
FIRST, LAST = 934, 1065
SCENE = Path('s20/20261128_coverage')


def write_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def renderer_K(native_K, width, height):
    intrinsics = resize_K(native_K, width, height, SIZE, SIZE)
    intrinsics[..., :2, 2] += 0.5
    return intrinsics


def renderer_pose(c2w, center, scale):
    pose = c2w.copy()
    pose[..., :3, 3] = (c2w[..., :3, 3] - center) / scale
    return pose


def frozen_input(root):
    views = read_json(root / 'input/views.json')
    selection = read_json(root / 'input/selection.json')
    ledger_ref = checked(selection['source_files']['split_ledger'])
    ledger = {int(row['frame_id'].split('_')[1]): row for row in read_json(ledger_ref['path'])['rows']
              if row['camera'] == 'left'}
    with np.load(root / 'export/cameras.npz', allow_pickle=False) as file:
        source = dict(file)
    view_ids = [row['id'] for row in views]
    for key, expected in [('frame_ids', view_ids), ('timestamp_ns', [row['record_ns'] for row in views]),
                          ('K', [row['K'] for row in views]), ('c2w', [row['c2w'] for row in views])]:
        if not np.array_equal(source[key], expected):
            raise ValueError(f'Export camera {key} differs from frozen input')
    if source['resolution'].tolist() != [SIZE, SIZE] or any(
            (row['width'], row['height']) != (SIZE, SIZE) for row in views):
        raise ValueError('Expected 1024×1024 frozen input cameras')
    start, end = ledger[FIRST]['record_ns'], ledger[LAST]['record_ns']
    for row in views:
        ledger_row = ledger[row['id']]
        role = {'train': 'train', 'test': 'evaluation'}[row['split']]
        if (ledger_row['original_role'], ledger_row['assigned_role'], ledger_row['record_ns']) != (
                role, role, row['record_ns']):
            raise ValueError(f'Frozen camera disagrees with role or timestamp ledger: {row["id"]}')
    train = np.array([i for i, row in enumerate(views) if row['split'] == 'train'])
    train = train[np.argsort(source['timestamp_ns'][train])]
    if len(train) != 80 or source['frame_ids'][train[[0, -1]]].tolist() != [FIRST, LAST]:
        raise ValueError('Expected the frozen 80-camera training route from 934 to 1065')
    return source, train, views, ledger, ledger_ref, start, end


def build(root, scene):
    source, train, views, ledger, ledger_ref, start, end = frozen_input(root)
    norm = scene['world_from_normalized']
    center, scale = np.asarray(norm['center']), float(norm['meters_per_unit'])
    config = read_json(root / 'train/config.json')
    if not np.array_equal(center, config['normalization_center']) or scale != config['meters_per_unit']:
        raise ValueError('Scene export normalization differs from frozen training')
    anchor_ids = source['frame_ids'][train]
    anchor_ns = source['timestamp_ns'][train]
    anchor_pose = source['c2w'][train]
    anchor_K = source['K'][train]
    frame_count = round((end - start) * FPS / 1e9)
    if frame_count != FRAME_COUNT:
        raise ValueError(f'Walkthrough route should take {FRAME_COUNT} frames, got {frame_count}')
    frame = np.arange(frame_count, dtype=np.int64)
    # Include both original endpoint poses while keeping an exactly constant 30 fps video clock.
    timestamp = start + np.rint(frame * ((end - start) / (frame_count - 1))).astype(np.int64)
    rotations = Rotation.from_matrix(anchor_pose[:, :3, :3])
    c2w, valid = interpolate(timestamp, anchor_ns, anchor_pose[:, :3, 3], rotations.as_quat())
    if not valid.all() or not np.allclose(c2w[[0, -1]], anchor_pose[[0, -1]], rtol=0, atol=1e-12):
        raise ValueError('Walkthrough must stay between, and include, both frozen endpoints')
    c2w[[0, -1]] = anchor_pose[[0, -1]]
    anchor_upper = np.searchsorted(anchor_ns, timestamp, side='right').clip(1, len(train) - 1)
    anchor_lower = anchor_upper - 1
    alpha = (timestamp - anchor_ns[anchor_lower]) / (anchor_ns[anchor_upper] - anchor_ns[anchor_lower])
    K = anchor_K[anchor_lower] + alpha[:, None, None] * (anchor_K[anchor_upper] - anchor_K[anchor_lower])
    if any(not np.isfinite(array).all() for array in (K, c2w)) or (np.linalg.det(c2w[:, :3, :3]) <= 0).any():
        raise ValueError('Generated camera poses or intrinsics are invalid')
    distance = np.linalg.norm(c2w[:, None, :3, 3] - anchor_pose[None, :, :3, 3], axis=-1)
    # The Frobenius inner product gives the trace of the relative SO(3) rotation.
    traces = np.einsum('fij,aij->fa', c2w[:, :3, :3], anchor_pose[:, :3, :3])
    angles = np.degrees(np.arccos(np.clip((traces - 1) / 2, -1, 1)))
    closest = np.argmin(distance, axis=1)
    within = ((distance <= scene['capture_corridor']['recommended_max_distance']) &
              (angles <= scene['capture_corridor']['recommended_max_angle_deg'])).any(axis=1)
    lower, upper = anchor_ids[anchor_lower], anchor_ids[anchor_upper]
    timeline = dict(
        frame=frame, pts_s=frame / FPS, record_ns=timestamp, capture_elapsed_s=(timestamp - start) / 1e9,
        c2w=c2w, c2w_normalized=renderer_pose(c2w, center, scale).astype(np.float32),
        K=K, K_gsplat=renderer_K(K, SIZE, SIZE).astype(np.float32),
        left_anchor_id=lower, right_anchor_id=upper, interpolation_fraction=alpha,
        anchor_gap_s=(anchor_ns[anchor_upper] - anchor_ns[anchor_lower]) / 1e9,
        nearest_train_id=anchor_ids[closest], nearest_train_distance_scene_unit=distance[frame, closest],
        nearest_train_rotation_deg=angles[frame, closest], within_capture_corridor=within,
    )
    gaps = []
    for index, (left, right) in enumerate(zip(anchor_ids[:-1], anchor_ids[1:])):
        missing = range(int(left) + 1, int(right))
        present = (lower == left) & (upper == right)
        video_frames = frame[present]
        gaps.append(dict(
            left_anchor_id=int(left), right_anchor_id=int(right), gap_s=(anchor_ns[index + 1] - anchor_ns[index]) / 1e9,
            left_record_ns=int(anchor_ns[index]), right_record_ns=int(anchor_ns[index + 1]),
            left_capture_elapsed_s=(anchor_ns[index] - start) / 1e9,
            right_capture_elapsed_s=(anchor_ns[index + 1] - start) / 1e9,
            first_video_frame=int(video_frames[0]), last_video_frame=int(video_frames[-1]),
            interpolated_video_frames=int(present.sum()),
            endpoint_distance_scene_unit=float(np.linalg.norm(anchor_pose[index, :3, 3] - anchor_pose[index + 1, :3, 3])),
            endpoint_rotation_deg=float(np.degrees((rotations[index].inv() * rotations[index + 1]).magnitude())),
            skipped_source_roles=' '.join(f'{identifier}:{ledger[identifier]["assigned_role"]}' for identifier in missing),
            outside_capture_corridor_frames=int((present & ~within).sum()),
        ))
    anchors = [dict(id=views[i]['id'], name=views[i]['name'], record_ns=views[i]['record_ns'],
                    capture_elapsed_s=(views[i]['record_ns'] - start) / 1e9,
                    role='train', c2w=views[i]['c2w'], K=views[i]['K']) for i in train]
    return timeline, gaps, anchors, [row for row in views if row['split'] == 'test'], ledger_ref
