"""Freeze the S20 coverage intervention and consume the historical CUDA renderer."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from s20_prepare import TEST_SEQUENCES, camera_to_view, checked, frame_name, identity, read_json, write_json


ADDED = (*range(934, 942), 1024, 1032, *range(1037, 1047), *range(1061, 1066))
CONTROL = 992


def identity_ref(path):
    ref = identity(path)
    return {key: ref[key] for key in ('path', 'sha256')}


def neighbors(train, target):
    poses = np.asarray([view['c2w'] for view in train])
    test_pose = np.asarray(target['c2w'])
    distances = np.linalg.norm(poses[:, :3, 3] - test_pose[:3, 3], axis=1)
    angles = np.degrees(np.arccos(np.clip(poses[:, :3, 2] @ test_pose[:3, 2], -1, 1)))
    closest = np.argsort(distances, kind='stable')[:5]
    return [{'id': train[i]['id'], 'distance_scene_unit': float(distances[i]),
             'optical_axis_angle_deg': float(angles[i])} for i in closest]


def freeze(baseline, root):
    out = root / 'input'
    out.mkdir(parents=True, exist_ok=True)
    runtime_dir = root / 'teacher'
    runtime_dir.mkdir(exist_ok=True)
    source_selection = identity(baseline / 'input/selection.json')
    source_views = identity(baseline / 'input/views.json')
    selection = read_json(source_selection['path'])
    old_views = read_json(source_views['path'])
    refs = selection['source_files']
    template = read_json(checked(refs['depth_render_config'])['path'])
    if template['gaussian_ply'] != refs['historical_gaussian_model_reference']:
        raise ValueError('Historical training model differs from the previous selection')
    if template['bundle'] != identity_ref(checked(refs['training_bundle'])['path']):
        raise ValueError('Historical teacher training bundle differs from the previous selection')
    bundle = read_json(template['bundle']['path'])
    ledger = read_json(checked(refs['split_ledger'])['path'])
    evaluation = read_json(checked(refs['evaluation_bundle'])['path'])
    if bundle['normalization'] != selection['normalization'] or evaluation['normalization'] != selection['normalization']:
        raise ValueError('Frozen coordinate normalizations differ')
    prior_protocol = read_json(checked(refs['local_surface_protocol'])['path'])
    rows = {row['frame_id']: row for row in bundle['cameras']}
    ledger = {row['frame_id']: row for row in ledger['rows']}
    eval_rows = {row['frame_id']: row for row in evaluation['cameras']}
    old_records = {row['name']: row for row in selection['frames']}
    initial_depth_views = [view for view in old_views if view['split'] == 'train' and view['depth']]
    retained = [view['id'] for view in initial_depth_views]
    train_ids = sorted(set(retained) | set(ADDED))
    if len(retained) != 55 or len(train_ids) != 80 or len(set(ADDED)) != 25:
        raise ValueError('Unexpected previous or expanded view count')

    eval_views = [view for view in old_views if view['split'] == 'test']
    if tuple(view['id'] for view in eval_views) != TEST_SEQUENCES:
        raise ValueError('Unexpected evaluation list, order, or split')
    planned_views, planned_records = [], []
    for sequences, role, table in ((train_ids, 'train', rows), (TEST_SEQUENCES, 'evaluation', eval_rows)):
        for sequence in sequences:
            name = frame_name(sequence)
            camera, split_row = table[name], ledger[name]
            if (camera['physical_camera'], camera['role'], split_row['camera'], split_row['original_role'],
                    split_row['assigned_role']) != ('left', role, 'left', role, role):
                raise ValueError(f'Frame lacks its frozen left-camera {role} admission: {name}')
            if split_row['record_ns'] != camera['record_ns']:
                raise ValueError(f'Frame timestamp differs from the frozen split: {name}')
            image_refs = {key: checked(camera[key]) for key in ('rgb', 'mask')}
            record = {'name': name, 'historical_role': role, 'historical_image_id': camera['image_id'], **image_refs}
            if sequence in retained:
                old_record = old_records[name]
                image_refs['depth'] = record['depth'] = checked(old_record['depth'])
                record['depth_counts'] = old_record['depth_counts']
                record['depth_source'] = 'same historical FINAL PGSR archive as round one'
            if role == 'evaluation':
                if name in rows:
                    raise ValueError(f'Evaluation view appears in frozen teacher training: {name}')
                record['pnp'] = old_records[name]['pnp']
            planned_views.append(camera_to_view(sequence, camera, 'train' if role == 'train' else 'test', image_refs))
            planned_records.append(record)
    planned_eval = [view for view in planned_views if view['split'] == 'test']
    if (planned_eval != eval_views
            or [view for view in planned_views if view['id'] in retained] != initial_depth_views):
        raise ValueError('Prior and new fixed camera/image contracts differ for common frames')

    snapshot_dir = Path(refs['depth_render_config']['path']).parent
    source_ref = identity(snapshot_dir / 'source_identity.json')
    sources = read_json(source_ref['path'])
    snapshot = Path(sources['snapshot'])
    for file in sources['files']:
        checked({'path': snapshot / file['relative_path'], 'sha256': file['sha256']})
    render_entrypoint = snapshot / 'tools/appearance/render_gs_result.py'
    render_names = [frame_name(i) for i in sorted((*ADDED, CONTROL))]
    protocol_path = runtime_dir / 'protocol.json'
    write_json(protocol_path, {
        'schema': prior_protocol['schema'], 'scope': 'local_surface_only', 'allowed_role': 'train',
        'status': 'FROZEN_BEFORE_LOCAL_DEPTH', 'model_stage': 'FINAL',
        'training_bundle': template['bundle'], 'gaussian_ply': template['gaussian_ply'],
        'training_completion': template['training_completion'], 'coordinate_unit': 'scene_unit',
        'normalization': selection['normalization'], 'max_training_views': 64,
        'frame_ids': render_names, 'cameras': [rows[name] for name in render_names],
        'spatial_bbox': prior_protocol['spatial_bbox'], 'rois': [],
        'selection': 'Frozen left-eye training frames around both held-out blocks plus one archive control. The renderer uses full image-domain support.',
    })
    config_path = runtime_dir / 'render_config.json'
    config = dict(template, local_surface_protocol=identity_ref(protocol_path), output_root=str(runtime_dir / 'render'),
                  progress_root=str(runtime_dir), resume_complete_frames=True)
    write_json(config_path, config)
    selection.update(
        schema='fly2twin-s20-coverage-input/v1',
        training_selection='55 retained depth-supported left views, plus 934–941, 1024, 1032, 1037–1046 and 1061–1065 from the frozen train pool.',
        evaluation_selection='Same eight fixed historical development PnP cameras, RGB identities and masks as the first round.',
        locked_split='Every selected row has identical original and assigned role in the frozen source ledger. Only admitted left training frames are sent to the depth renderer.',
        training_count=80, evaluation_count=8, depth_count=80, rgb_only_count=0,
        frames=planned_records,
        source_files={**refs, 'first_round_views': source_views, 'first_round_selection': source_selection,
                      'coverage_teacher_source_snapshot': source_ref, 'coverage_teacher_entrypoint': identity(render_entrypoint),
                      'coverage_teacher_protocol': identity(protocol_path), 'coverage_teacher_render_config': identity(config_path)},
    )
    old_train = [view for view in old_views if view['split'] == 'train']
    new_train = [view for view in planned_views if view['split'] == 'train']
    selection['coverage_intervention'] = {
        'selection_basis': 'Frozen train role, chronological adjacency, camera centers and optical directions. No appearance or test metrics entered selection.',
        'kept_historical_depth_train_ids': retained,
        'added_teacher_depth_ids': list(ADDED),
        'added_rgb_train_ids': sorted(set(train_ids) - {view['id'] for view in old_train}),
        'dropped_rgb_only_train_ids': sorted({view['id'] for view in old_train} - set(train_ids)),
        'rerendered_archive_control_id': CONTROL,
        'evaluation_camera_neighbors': [
            {'id': view['id'], 'prior_rgb_train': neighbors(old_train, view),
             'prior_depth_train': neighbors(initial_depth_views, view), 'coverage_rgb_and_depth_train': neighbors(new_train, view)}
            for view in planned_eval],
    }
    write_json(out / 'plan.json', {'selection': selection, 'views': planned_views})
    print(f'Frozen {len(train_ids)} left train, {len(eval_views)} fixed development evaluation and {len(render_names)} teacher submissions.', flush=True)


def render(root):
    plan = read_json(root / 'input/plan.json')['selection']['source_files']
    config = checked(plan['coverage_teacher_render_config'])
    source = checked(plan['coverage_teacher_entrypoint'])
    checked(plan['coverage_teacher_protocol'])
    env = dict(os.environ, PYTHONPATH=str(Path(source['path']).parents[2] / 'src'), PYTHONDONTWRITEBYTECODE='1',
               CUDA_VISIBLE_DEVICES='0')
    subprocess.run([sys.executable, '-u', source['path'], '--config', config['path'], '--config-sha256', config['sha256']],
                   env=env, check=True)


def compare_control(rendered, archived):
    result = {}
    with np.load(rendered, allow_pickle=False) as new, np.load(archived, allow_pickle=False) as old:
        for key in ('valid', 'image_domain_mask'):
            if not np.array_equal(new[key], old[key]):
                raise ValueError(f'Rerendered archive control has differing {key}')
        for key in ('depth_z', 'alpha'):
            keep = old['valid'] if key == 'depth_z' else old['image_domain_mask']
            diff = np.abs(new[key][keep] - old[key][keep])
            result[key] = {'compared_pixels': int(keep.sum()), 'max_absolute_difference': float(diff.max()),
                           'equal': bool(np.array_equal(new[key][keep], old[key][keep]))}
            if not np.allclose(new[key][keep], old[key][keep], rtol=1e-5, atol=1e-7):
                raise ValueError(f'Rerendered archive control differs for {key}')
    return result


def finalize(root):
    folder = root / 'input'
    plan = read_json(folder / 'plan.json')
    selection, views = plan['selection'], plan['views']
    refs = selection['source_files']
    protocol_ref = checked(refs['coverage_teacher_protocol'])
    protocol = read_json(protocol_ref['path'])
    config = read_json(checked(refs['coverage_teacher_render_config'])['path'])
    result_ref = identity(Path(config['output_root']) / 'result.json')
    result = read_json(result_ref['path'])
    if (result['status'], result['model_stage'], result['method'], result['mode'], result['training_changed']) != (
            'COMPLETED', 'FINAL', 'pgsr', 'local_surface_depth', False):
        raise ValueError('Coverage requires a completed export from the fixed PGSR teacher')
    if (result['gaussian_ply'] != protocol['gaussian_ply'] or result['source_bundle'] != protocol['training_bundle']
            or result['local_surface_protocol'] != identity_ref(protocol_ref['path'])):
        raise ValueError('Coverage render output used another model, bundle, or view protocol')
    records = result['records']
    if ([record['frame_id'] for record in records] != protocol['frame_ids']
            or [record['camera'] for record in records] != protocol['cameras']):
        raise ValueError('Rendered view order or original camera changed')
    by_frame = {record['frame_id']: record for record in records}
    for view, record in zip(views, selection['frames']):
        sequence = view['id']
        if sequence not in ADDED:
            continue
        rendered = by_frame[view['name']]
        depth = checked(rendered['depth'])
        view['depth'] = depth['path']
        record['depth'] = depth
        record['depth_counts'] = {key: rendered[key] for key in ('valid_pixels', 'image_domain_pixels', 'total_pixels')}
        record['depth_source'] = 'new render from the fixed historical FINAL PGSR model'
    control = next(view for view in views if view['id'] == CONTROL)
    rendered_control = checked(by_frame[control['name']]['depth'])
    selection['coverage_teacher_archive_control'] = {
        'id': CONTROL, 'archived': identity(control['depth']), 'rerendered': rendered_control,
        'same_validity_and_image_domain': True, 'arrays': compare_control(rendered_control['path'], control['depth']),
    }
    selection['depth'] = 'Historical FINAL PGSR plane_depth is optical camera-z in scene_unit. 55 original maps and 25 new renders share the original native alpha and valid image-domain predicate.'
    refs['coverage_plan'] = identity(folder / 'plan.json')
    refs['coverage_teacher_render_result'] = result_ref
    write_json(folder / 'selection.json', selection)
    write_json(folder / 'views.json', views)
    print(f'Published {selection["training_count"]} training views with depth plus {selection["evaluation_count"]} fixed evaluation views.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--stage', choices=('freeze', 'render', 'finalize'), required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == 'freeze':
        if args.baseline is None or args.baseline.resolve() == root:
            parser.error('freeze requires a distinct first-round --baseline run')
        freeze(args.baseline.resolve(), root)
    elif args.stage == 'render':
        render(root)
    else:
        finalize(root)
