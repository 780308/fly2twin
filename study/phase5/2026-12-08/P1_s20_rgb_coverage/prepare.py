"""Verify source capture identities and freeze one training-only RGB candidate batch."""
import argparse
import csv
import hashlib
import importlib.util
from pathlib import Path
import sys
import tarfile

import cv2
import numpy as np
import pycolmap

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / 'scripts/reproduction'))
from s20_prepare import camera_to_view, checked, identity, read_json, write_json

FOCUS = {
    'parking': (941, 962, (256, 128, 960, 760)),
    'ground': (1046, 1061, (0, 512, 1024, 1024)),
}
DEVELOPMENT = (955, 956, 957, 958, 1049, 1050, 1051, 1052)


def write_rows(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as output:
        writer = csv.DictWriter(output, columns)
        writer.writeheader()
        writer.writerows(rows)


def number(name):
    return int(name.split('_')[1])


def source_policy(row, admitted, protected_hashes):
    if (row['original_role'], row['assigned_role']) != ('train', 'train'):
        return 'protected_role'
    if row['frame_id'] not in admitted:
        return 'outside_admission'
    if row['image_sha256'] in protected_hashes or not row['is_canonical_physical_file']:
        return 'duplicate_or_protected_source'
    return 'eligible'


def inspect_bag(records, ledger_path):
    # The historical reader streams compressed ROS chunks directly from the tar member.
    config_path = ledger_path.with_name('resolved_config.json')
    config = read_json(config_path)
    reference = checked(config['reader_sources'][0])
    sys.path.insert(0, str(Path(reference['path']).parent))
    spec = importlib.util.spec_from_file_location('frozen_ros1_reader', reference['path'])
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    specs = {row['message_index']: row for row in records}
    archive = Path(config['archive'])
    member = config['member']
    checked_rows = []
    with tarfile.open(archive, 'r:') as tar:
        inventory = [{'name': part.name, 'bytes': part.size} for part in tar.getmembers()]
        entry = tar.getmember(member)
        if (archive.stat().st_size, entry.size) != (config['archive_bytes'], config['member_bytes']):
            raise ValueError('Raw archive or capture member size changed')
        stream = reader.LimitedReader(tar.extractfile(entry), entry.size - config['footer_bytes'])
        max_index = max(specs)
        for index, (topic, kind, md5, stamp, raw) in enumerate(reader.messages(stream)):
            if index in specs:
                expected = specs[index]
                seq, header_ns, position = reader.header(raw)
                format_length = int.from_bytes(raw[position:position + 4], 'little')
                position += 4 + format_length
                size = int.from_bytes(raw[position:position + 4], 'little')
                payload = raw[position + 4:]
                digest = hashlib.sha256(payload).hexdigest()
                if (topic, kind, md5, stamp, seq, header_ns, size, len(payload), digest) != (
                        expected['topic'], 'sensor_msgs/CompressedImage', config['compressed_image_md5'],
                        expected['record_ns'], expected['sequence'], expected['header_ns'], expected['image_bytes'],
                        expected['image_bytes'], expected['image_sha256']):
                    raise ValueError(f'Raw ROS1 message mismatch for {expected["frame_id"]}')
                checked_rows.append(dict(frame=expected['frame_id'], message_index=index, record_ns=stamp,
                                         header_ns=expected['header_ns'], sequence=seq, sha256=digest, bytes=size))
            if index == max_index:
                break
    if len(checked_rows) != len(specs):
        raise RuntimeError('Some requested training-source messages did not appear')
    return dict(archive=str(archive), archive_bytes=config['archive_bytes'], bag_member=member,
                bag_member_bytes=config['member_bytes'], member_sha256_from_historical_full_scan=config['member_sha256'],
                capture_config=identity(config_path), member_inventory=inventory, reader=reference,
                verified_messages=checked_rows, source_video_pts_exists=False)


def point_angle(first, second):
    denominator = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    ratio = np.divide(np.einsum('ij,ij->i', first, second), denominator, out=np.ones_like(denominator),
                      where=denominator > 0)
    return np.degrees(np.arccos(ratio.clip(-1, 1)))


def gray_thumbnail(view):
    image = cv2.imread(view['image'], cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(view['mask'], cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None or image.shape != mask.shape:
        raise ValueError(f'Missing normalized RGB/mask for {view["name"]}')
    shape = (128, 128)
    valid = cv2.resize(mask, shape, interpolation=cv2.INTER_NEAREST) > 0
    gray = cv2.resize(image, shape, interpolation=cv2.INTER_AREA).astype(np.float32)
    return gray, valid, cv2.Laplacian(image, cv2.CV_64F)[mask > 0].var()


def thumbnail_distance(a, b):
    return float(np.abs(a[0] - b[0])[a[1] & b[1]].mean())


def inspect_tracks(reconstruction, camera, view, anchors, anchor_cameras, normalization, box):
    image = reconstruction.find_image_with_name(camera['source_image_name'])
    if image is None or image.image_id != camera['image_id']:
        raise ValueError(f'SfM image and frozen camera identity mismatch for {camera["frame_id"]}')
    raw_pose = image.cam_from_world()
    sfm_rotation = raw_pose.rotation.matrix()
    frozen_rotation = np.asarray(camera['w2c_R'])
    center = np.asarray(normalization['center'])
    radius = normalization['radius']
    position = np.asarray(camera['camera_center'])
    if not np.allclose((image.projection_center() - center) / radius, position, atol=1e-10):
        raise ValueError(f'Frozen camera center does not map from the source SfM solution: {image.name}')
    visible = set(camera['visible_point_ids'])
    pixels = [(point.point3D_id, point.xy) for point in image.points2D if point.point3D_id in visible]
    ids = np.asarray([key for key, _ in pixels])
    xy = np.asarray([value for _, value in pixels])
    xyz = (np.asarray([reconstruction.point3D(int(key)).xyz for key in ids]) - center) / radius
    camera_xyz = (xyz - position) @ frozen_rotation.T
    optical_xy = reconstruction.camera(image.camera_id).cam_from_img(xy)
    rays = np.column_stack((optical_xy, np.ones(len(optical_xy)))) @ (frozen_rotation @ sfm_rotation.T).T
    K = np.asarray(view['K'])
    observed = (rays / rays[:, 2, None]) @ K.T
    predicted = (camera_xyz / camera_xyz[:, 2, None]) @ K.T
    low_x, low_y, high_x, high_y = box
    in_roi = ((observed[:, 0] >= low_x) & (observed[:, 0] < high_x) & (observed[:, 1] >= low_y)
              & (observed[:, 1] < high_y) & (camera_xyz[:, 2] > 0) & (rays[:, 2] > 0))
    residual = np.linalg.norm(observed[:, :2] - predicted[:, :2], axis=1)
    angles = np.full((len(anchors), len(ids)), -1.)
    supports = {}
    for i, anchor in enumerate(anchors):
        shared = np.isin(ids, anchor_cameras[anchor['id']]['visible_point_ids']) & in_roi
        reference = np.asarray(anchor['c2w'])[:3, 3]
        angles[i, shared] = point_angle(xyz[shared] - position, xyz[shared] - reference)
        supports[anchor['id']] = int(shared.sum())
    supported = (angles >= 0).any(axis=0)
    supported_ids = set(map(int, ids[supported]))
    nearest = min(anchors, key=lambda anchor: abs(anchor['record_ns'] - view['record_ns']))
    displacement = np.asarray(nearest['c2w'])[:3, 3] - position
    forward = np.asarray(view['c2w'])[:3, 2]
    lateral = displacement - (displacement @ forward) * forward
    result = dict(
        roi_visible_tracks=int(in_roi.sum()), roi_shared_tracks=len(supported_ids),
        anchor_support=json_join(supports), supporting_anchors=sum(n >= 30 for n in supports.values()),
        registration_median_px=float(np.median(residual[supported])) if supported.any() else None,
        triangulation_median_max_deg=float(np.median(angles.max(axis=0)[supported])) if supported.any() else None,
        nearest_temporal_anchor=nearest['id'], baseline_scene_unit=float(np.linalg.norm(displacement)),
        lateral_baseline_scene_unit=float(np.linalg.norm(lateral)),
        relative_rotation_deg=float(np.degrees(np.arccos(
            ((np.trace(np.asarray(nearest['c2w'])[:3, :3].T @ np.asarray(view['c2w'])[:3, :3]) - 1) / 2).clip(-1, 1)))),
    )
    return result, supported_ids


def json_join(counts):
    return ' '.join(f'{identifier}:{count}' for identifier, count in counts.items())


def prepare(run, report):
    cv2.setNumThreads(1)
    report.mkdir(parents=True, exist_ok=True)
    work = run.parents[1]
    historical = work / 'phase4_20261208/s_ablation_01'
    phase4 = REPO / 'study/phase4/2026-12-08/S_s20'
    old_views = read_json(historical / 'S80/input/views.json')
    selection = read_json(historical / 'S80/input/selection.json')
    baseline = read_json(phase4 / 'input_receipt.json')
    geometry = read_json(phase4 / 'geometry_receipt.json')
    refs = selection['source_files']
    old_train = {v['id']: v for v in old_views if v['split'] == 'train'}
    old_test = [v for v in old_views if v['split'] == 'test']
    assert len(old_train) == 80 and tuple(v['id'] for v in old_test) == DEVELOPMENT
    histogram = {}
    for arm, count in [('S55', 55), ('S80', 80)]:
        old_root = historical / arm
        paths = {key: checked(value) for key, value in baseline['arms'][arm].items()}
        files = {key: identity(old_root / path) for key, path in {
            'model': 'export/gaussians.ply', 'scene': 'export/scene.json', 'cameras': 'export/cameras.npz',
            'train_config': 'train/config.json', 'train_stats': 'train/train_stats.json',
            'fixed_metrics': 'paired_readback/per_view.csv', 'video': 'walkthrough/walkthrough.mp4',
            'route': 'walkthrough/timeline.npz'}.items()}
        histogram[arm] = dict(**paths, **files, cloud=checked(geometry[arm]['cloud']),
                              initial=checked(geometry[arm]['initial']), depth_count=count)
    predecessor = {row['name']: row for row in selection['frames']}
    assert len(predecessor) == len(old_views)
    for view in old_views:
        record = predecessor[view['name']]
        for key, field in [('rgb', 'image'), ('mask', 'mask'), ('depth', 'depth')]:
            if view[field] is not None:
                assert checked(record[key])['path'] == view[field]
    old55 = read_json(historical / 'S55/input/views.json')
    depth55 = {view['id']: view['depth'] for view in old55 if view['depth']}
    assert len(depth55) == 55 and all(old_train[key]['depth'] == path for key, path in depth55.items())
    teacher = checked(baseline['teacher_model'])
    ledger_ref = checked(refs['split_ledger'])
    ledger = read_json(ledger_ref['path'])
    left = {number(row['frame_id']): row for row in ledger['rows'] if row['camera'] == 'left'}
    bundle_ref = checked(refs['training_bundle'])
    bundle = read_json(bundle_ref['path'])
    admission_ref = checked(bundle['admission'])
    admission = read_json(admission_ref['path'])
    admission_images = checked(admission['image_collection'])
    image_roles = read_json(admission_images['path'])
    admitted = {row['frame_id'] for row in image_roles['admitted']}
    isolated = {row['frame_id'] for row in image_roles['quarantined']}
    protected_hashes = {row['image_sha256'] for row in ledger['rows'] if row['frame_id'] in isolated
                        or (row['original_role'], row['assigned_role']) != ('train', 'train')}
    training_cameras = {number(c['frame_id']): c for c in bundle['cameras'] if c['physical_camera'] == 'left'}
    assert all(source_policy(left[i], admitted, protected_hashes) == 'eligible' for i in old_train)
    assert all((left[v['id']]['assigned_role'], left[v['id']]['record_ns']) == ('evaluation', v['record_ns']) for v in old_test)

    candidates, candidates_by_region, scorecards = [], {}, []
    train_refs = []
    selected_ids = []
    origin = left[934]['record_ns']
    sfm_files = [checked(ref) for ref in bundle['input_identities']['model']]
    sparse = Path(sfm_files[0]['path']).parent
    reconstruction = pycolmap.Reconstruction(sparse)
    for region, (first, last, box) in FOCUS.items():
        anchors = [old_train[i] for i in sorted(old_train) if i <= first][-3:]
        anchors += [old_train[i] for i in sorted(old_train) if i >= last][:3]
        thumbnails = {anchor['id']: gray_thumbnail(anchor) for anchor in anchors}
        pool, views = [], {}
        for i in range(first + 1, last):
            row = left[i]
            status = source_policy(row, admitted, protected_hashes)
            out = dict(region=region, source_frame=i, ros_sequence=row['sequence'],
                       bag_message_index=row['message_index'], topic_message_index=row['topic_message_index'],
                       record_ns=row['record_ns'], header_ns=row['header_ns'],
                       capture_elapsed_s=(row['record_ns'] - origin) / 1e9, source_pts_s='',
                       original_role=row['original_role'], assigned_role=row['assigned_role'],
                       admitted=row['frame_id'] in admitted, source_rgb_sha256=row['image_sha256'],
                       source_sharpness_gradient_energy=row['diagnostic']['gradient_energy'], status=status)
            candidates.append(out)
            if status != 'eligible':
                continue
            train_refs.append(row)
            camera = training_cameras[i]
            assert camera['record_ns'] == row['record_ns'] and camera['role'] == 'train'
            rgb, mask, raw = (checked(camera[key]) for key in ('rgb', 'mask', 'source_rgb'))
            if (raw['sha256'], raw['path']) != (row['image_sha256'], row['image_path']):
                raise ValueError(f'Raw file and admitted camera mismatch: {row["frame_id"]}')
            view = camera_to_view(i, camera, 'train', dict(rgb=rgb, mask=mask))
            views[i] = view
            thumbs = thumbnails[i] = gray_thumbnail(view)
            match, tracks = inspect_tracks(reconstruction, camera, view, anchors, training_cameras,
                                           bundle['normalization'], box)
            position = np.asarray(camera['camera_center'])
            dup = min(thumbnail_distance(thumbs, thumbnails[anchor['id']]) for anchor in anchors)
            out.update(rgb_sha256=rgb['sha256'], mask_sha256=mask['sha256'], frozen_sfm_image_id=camera['image_id'],
                       camera_center_scene_unit=' '.join(f'{x:.12g}' for x in position),
                       laplacian_variance_1024=float(thumbs[-1]), nearest_anchor_thumbnail_mae_8bit=dup, **match)
            supports_gate = match['roi_shared_tracks'] >= 30 and match['supporting_anchors'] >= 2
            quality_gate = (supports_gate and match['registration_median_px'] <= 2
                            and match['triangulation_median_max_deg'] >= 1)
            out['status'] = ('accepted_pool' if quality_gate and dup >= 1 else
                             'insufficient_tracks_pose_or_parallax' if not quality_gate else 'near_duplicate_anchor')
            scorecards.append(dict(frame=i, region=region, camera=view, statistics=out, track_ids=sorted(tracks)))
            if out['status'] == 'accepted_pool':
                pool.append(out)
        picked = []
        references = [np.asarray(v['c2w'])[:3, 3] for v in anchors]
        while pool and len(picked) < 4:
            rank = max(pool, key=lambda row: (
                min(np.linalg.norm(np.asarray(views[row['source_frame']]['c2w'])[:3, 3] - other)
                    for other in references), row['roi_shared_tracks'], -row['source_frame']))
            pool.remove(rank)
            index = rank['source_frame']
            if any(thumbnail_distance(thumbnails[index], thumbnails[other]) < 1 for other in picked):
                rank['status'] = 'near_duplicate_selected'
                continue
            picked.append(index)
            rank['status'] = 'selected'
            rank['selection_rank'] = len(picked)
            references.append(np.asarray(views[index]['c2w'])[:3, 3])
        for rejected in pool:
            rejected['status'] = 'outside_fixed_batch_quota'
        selected_ids.extend(picked)
        candidates_by_region[region] = dict(bounds=[first, last], selected=picked,
                                            frozen_anchor_ids=[anchor['id'] for anchor in anchors])

    # Verify raw bytes in the original capture for every eligible candidate and bounding training frame.
    train_refs += [left[i] for i in [934, 941, 962, 1046, 1061, 1065]]
    bag = inspect_bag(train_refs, Path(ledger_ref['path']))
    write_rows(report / 'candidate_frames.csv', candidates)
    write_json(run / 'candidate_tracks.json', scorecards)
    winners = {card['frame']: card['camera'] for card in scorecards if card['frame'] in selected_ids}
    added_train = sorted([*old_train.values(), *winners.values()], key=lambda view: view['id'])
    admission_receipt = dict(historical_inputs=histogram, capture=bag, split_ledger=ledger_ref,
                             frozen_roles=ledger['rules'], frozen_origin_ns=origin, frozen_sfm=sfm_files,
                             bundle=bundle_ref, admission=admission_ref, image_admission=admission_images,
                             teacher=teacher, historical_normalization=checked(baseline['historical_normalization']),
                             candidates=candidates_by_region, development_ids=list(DEVELOPMENT), quarantined_count=len(isolated),
                             candidate_csv=identity(report / 'candidate_frames.csv'),
                             candidate_tracks=identity(run / 'candidate_tracks.json'),
                             experiment_design=identity(HERE / 'experiment_design.md'))
    write_json(run / 'input_receipt.json', admission_receipt)
    depth_counts = {view['id'] for view in added_train if view['depth']}
    if depth_counts != set(old_train) or not all(view['depth'] is None for view in winners.values()):
        raise ValueError('A2 contains a changed or newly attached teacher prior')
    new_root = run / 'A2_s42'
    (new_root / 'input').mkdir(parents=True)
    write_json(new_root / 'input/views.json', added_train + old_test)
    winner_assets = {view['name']: dict(name=view['name'], rgb=identity(view['image']), mask=identity(view['mask']))
                     for view in winners.values()}
    merged_assets = predecessor | winner_assets
    write_json(new_root / 'input/selection.json', dict(selection, training_count=len(added_train),
               rgb_only_count=len(winners), frames=[merged_assets[view['name']] for view in added_train + old_test]))
    print('Frozen candidate regions:', candidates_by_region, flush=True)
    print('A2 training RGB / teacher depth / fixed development:', len(added_train), len(depth_counts), len(old_test), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=HERE)
    args = parser.parse_args()
    prepare(args.run.resolve(), args.report.resolve())
