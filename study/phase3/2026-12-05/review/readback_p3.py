"""Recalculate all short-cycle errors and read back Truck model/score evidence."""

import argparse
from collections import Counter, defaultdict, deque
from contextlib import closing
from itertools import combinations
import json
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
import pycolmap as pc
from scipy.spatial.transform import Rotation

from readback_p1 import digest, percentiles, read, rows

PAIR_FACTOR = 2_147_483_647


def pair_id(a, b):
    return min(a, b) * PAIR_FACTOR + max(a, b)


def canonical(loop):
    seed = min(loop)
    offset = loop.index(seed)
    loop = loop[offset:] + loop[:offset]
    return min(loop, (loop[0], *loop[:0:-1]))


def cycle_closure(vertices, rotations):
    product = np.eye(3)
    for a, b in zip(vertices, vertices[1:] + vertices[:1]):
        R = rotations[pair_id(a, b)]
        product = (R if a < b else R.T) @ product
    return np.degrees(Rotation.from_matrix(product).magnitude())


def connected_nodes(ids, neighbors):
    start = min(ids)
    reached, stack = {start}, deque([start])
    while stack:
        node = stack.popleft()
        stack.extend(neighbors[node] - reached)
        reached |= neighbors[node]
    return reached


def database_header_changes(copy, frozen):
    with copy.open('rb') as replica, frozen.open('rb') as source:
        before, after = source.read(100), replica.read(100)
        header_delta = [i + 1 for i, (x, y) in enumerate(zip(before, after, strict=True)) if x != y]
        assert set(header_delta) <= {28, 96}
        for src, dst in zip(iter(lambda: source.read(2**20), b''), iter(lambda: replica.read(2**20), b''), strict=True):
            assert src == dst
    return header_delta


def diagnose(run, frozen, frames, scratch):
    path = run / 'diagnosis'
    local = read(path / 'relative_poses.json')
    locks = read(path / 'interventions_locked.json')
    protocol = read(path / 'protocol.json')
    copy = path / 'copy.db'
    assert digest(frozen) == protocol['input_database_sha256']
    assert digest(copy) == locks['database_copy_sha256']
    header_delta = database_header_changes(copy, frozen)
    assert digest(path / 'protocol.json') == locks['diagnosis_policy_sha256']
    exact_rows = rows(path / 'all_short_cycles.csv')
    raw = {int(pair): data for pair, data in local.items()}
    rotations = {k: Rotation.from_quat(v['pair_cam2_from_cam1']['quat_xyzw']).as_matrix() for k, v in raw.items()}
    with closing(sqlite3.connect(frozen.as_uri() + '?immutable=1', uri=True)) as sql:
        native = dict(sql.execute('SELECT pair_id, rows FROM two_view_geometries WHERE rows >= ?',
                                  (protocol['min_native_inliers'],)))
        by_id = dict(sql.execute('SELECT image_id, name FROM images'))
        assert all(native[key] == v['cached_inliers'] for key, v in raw.items())
    frame_ids = {entry['name']: entry['frame_id'] for entry in frames}
    frames_by_image_id = {key: frame_ids[name] for key, name in by_id.items()}
    neighbors = {key: set() for key in by_id}
    diagonals = defaultdict(list)
    for key in raw:
        a, b = divmod(key, PAIR_FACTOR)
        neighbors[a].add(b)
        neighbors[b].add(a)
    for center, ends in neighbors.items():
        for diagonal in combinations(sorted(ends), 2):
            diagonals[diagonal].append(center)
    independent_inventory = set()
    for (a, b), choices in diagonals.items():
        if b in neighbors[a]:
            independent_inventory.update(canonical((a, b, center)) for center in choices)
        independent_inventory.update(canonical((a, one, b, two)) for one, two in combinations(choices, 2))
    expected = {canonical(tuple(int(i) for i in row['image_ids'].split())): row for row in exact_rows}
    assert len(exact_rows) == len(expected) and independent_inventory == set(expected)
    per_edge = defaultdict(list)
    cycles_by_number = {}
    max_delta = 0.
    for vertices, row in expected.items():
        closure = cycle_closure(vertices, rotations)
        delta = abs(closure - float(row['closure_deg']))
        assert delta < 1e-10
        max_delta = max(max_delta, delta)
        edges = {pair_id(a, b) for a, b in zip(vertices, vertices[1:] + vertices[:1])}
        assert edges == {int(x) for x in row['pair_ids'].split()}
        assert set(map(frames_by_image_id.get, vertices)) == set(map(int, row['frame_ids'].split()))
        for pair in edges:
            per_edge[pair].append((len(vertices), closure))
        cycles_by_number[int(row['cycle'])] = (edges, closure)
    paths = defaultdict(list)
    seen_independent_edges = defaultdict(set)
    for row in rows(path / 'independent_paths.csv'):
        pair = int(row['pair_id'])
        cycle_edges, closure = cycles_by_number[int(row['cycle_id'])]
        alternates = cycle_edges - {pair}
        assert pair in cycle_edges and not alternates & seen_independent_edges[pair]
        seen_independent_edges[pair].update(alternates)
        assert abs(closure - float(row['residual_deg'])) < 1e-10
        paths[pair].append(closure)
    spec = protocol['cycle_weight']
    focal = []
    focal_ids = []
    for row in rows(path / 'cycle_residuals.csv'):
        pair = int(row['pair_id'])
        counts = Counter(length for length, _ in per_edge[pair])
        assert (counts[3], counts[4]) == (int(row['triangles']), int(row['quadrangles']))
        vals = paths[pair]
        assert len(vals) == int(row['independent_paths'])
        weight = max(spec['floor'], 1 / np.sqrt(1 + (np.median(vals) / spec['scale_deg'])**2)) if len(vals) >= spec['min_independent_paths'] else 1.
        assert abs(weight - locks['weights'][str(pair)]) < 1e-12
        if row['role'] != 'background':
            focal_ids.append(pair)
            focal.append({k: row[k] for k in ('frame_a', 'frame_b', 'role', 'independent_paths', 'triangles', 'quadrangles',
                                               'independent_p50_deg', 'independent_p90_deg', 'cycle_weight')})
    focal_max_delta = 0.
    with TemporaryDirectory(dir=scratch) as name:
        db_path = Path(name) / 'decompose.db'
        shutil.copyfile(frozen, db_path)
        db = pc.Database.open(db_path)
        for pair in focal_ids:
            a, b = divmod(pair, PAIR_FACTOR)
            geometry = db.read_two_view_geometry(a, b)
            if geometry.cam2_from_cam1 is None:
                args = []
                for image in (a, b):
                    args += [db.read_camera(db.read_image(image).camera_id), np.asarray(db.read_keypoints(image)[:, :2], dtype='f8')]
                assert pc.estimate_two_view_geometry_pose(*args, geometry)
            reconstructed = geometry.cam2_from_cam1.rotation.matrix()
            delta = np.degrees(Rotation.from_matrix(reconstructed @ rotations[pair].T).magnitude())
            assert delta < 1e-8, (a, b, delta)
            focal_max_delta = max(delta, focal_max_delta)
        db.close()
    pruned = locks['pruned_pair_ids']
    summary = {'frame_split': dict(Counter(frame['split'] for frame in frames)), 'native_edges_in_sql_after_min_inliers': len(native),
               'diagnostic_copy_different_header_bytes_one_based': header_delta,
               'relative_R_edges_in_graph': len(rotations), 'cycles': dict(Counter(map(len, expected))),
               'focal_native_decomposition_checked': len(focal_ids), 'focal_max_rotation_delta_deg': focal_max_delta,
               'max_cycle_closure_recompute_delta_deg': max_delta, 'focal_edges': focal,
               'pruned_frames': [[frames_by_image_id[i] for i in divmod(pair, PAIR_FACTOR)] for pair in pruned]}
    assert len(connected_nodes(by_id, neighbors)) == 251
    for key in pruned:
        a, b = divmod(key, PAIR_FACTOR)
        neighbors[a].remove(b)
        neighbors[b].remove(a)
    summary['connected_after_pruning'] = len(connected_nodes(by_id, neighbors))
    assert summary['connected_after_pruning'] == locks['graph_connected_images'] == 251
    return summary


def fit_train_sim3(moving, reference):
    source_mean, reference_mean = moving.mean(axis=0), reference.mean(axis=0)
    src, dst = moving - source_mean, reference - reference_mean
    u, s, vh = np.linalg.svd(dst.T @ src)
    orientation = np.diag([1, 1, np.sign(np.linalg.det(u @ vh))])
    attitude = u @ orientation @ vh
    scale = (s * np.diag(orientation)).sum() / np.square(src).sum()
    assert scale > 0
    return scale, attitude, reference_mean - scale * attitude @ source_mean


def train_reprojection(model, actual, training_names):
    point_coordinates = {i: p.xyz for i, p in model.points3D.items()}
    score, unscored = [], 0
    for name in training_names:
        if name not in actual:
            continue
        image = actual[name]
        features = image.get_observation_points2D()
        if not len(features):
            continue
        xyz = np.stack([point_coordinates[pt.point3D_id] for pt in features])
        observed = np.stack([pt.xy for pt in features])
        camera_xyz = image.cam_from_world() * xyz
        mask = (camera_xyz[:, 2] > 0) & np.isfinite(camera_xyz).all(axis=1) & np.isfinite(observed).all(axis=1)
        unscored += int((~mask).sum())
        reprojected = image.camera.img_from_cam(camera_xyz[mask])
        score.extend(np.linalg.norm(reprojected - observed[mask], axis=1))
    return len(score), unscored, percentiles(score)


def pruned_db(run, frozen):
    copy = run / 'pruned/input.db'
    receipt = read(run / 'pruned/pruned_database_receipt.json')
    locks = read(run / 'diagnosis/interventions_locked.json')
    artifacts = {item.lstrip('./'): sha for sha, item in (line.split('  ', 1) for line in
                                                         (run / 'artifacts.sha256').read_text().splitlines())}
    after_sha = digest(copy)
    assert after_sha == artifacts['pruned/input.db']
    assert digest(run / 'diagnosis/interventions_locked.json') == receipt['fixed_choice_hash']
    result = {'pre_mapper_sha256': receipt['input']['pruned_sha256'], 'post_mapper_sha256': after_sha}
    uri = copy.as_uri() + '?immutable=1'
    with closing(sqlite3.connect(frozen.as_uri() + '?immutable=1', uri=True)) as db:
        db.execute('ATTACH DATABASE ? AS candidate', (uri,))
        tables = [row[0] for row in db.execute("SELECT name FROM main.sqlite_master WHERE type='table'")]
        for table in tables:
            assert table.isidentifier()
            assert next(db.execute(f'SELECT * FROM candidate.{table} EXCEPT SELECT * FROM main.{table}'), None) is None
            if table in ('matches', 'two_view_geometries'):
                lost = db.execute(f'SELECT pair_id, rows FROM main.{table} WHERE pair_id NOT IN '
                                  f'(SELECT pair_id FROM candidate.{table}) ORDER BY pair_id').fetchall()
                assert {key for key, _ in lost} == set(locks['pruned_pair_ids'])
                assert next(db.execute(f'SELECT * FROM main.{table} WHERE pair_id IN '
                                       f'(SELECT pair_id FROM candidate.{table}) EXCEPT SELECT * FROM candidate.{table}'), None) is None
                result[table] = {'pairs_removed': len(lost), 'correspondences_removed': sum(r[1] for r in lost)}
            else:
                assert next(db.execute(f'SELECT * FROM main.{table} EXCEPT SELECT * FROM candidate.{table}'), None) is None
    return result


def evaluate(run, frozen, frames, control=False):
    output = run if control else run / 'comparison'
    if control:
        report = {'UNIFORM_PUBLIC_REPLAY': read(output / 'metrics.json')['metrics']}
    else:
        report = read(output / 'mapper_metrics.json')
    D = pc.Reconstruction(frozen.parent / 'incremental/models/0')
    model_ids = [f['name'] for f in frames]
    train = np.array([f['split'] == 'train' for f in frames])
    reference = {im.name: im for im in D.images.values() if im.has_pose}
    d_centers = np.array([reference[key].projection_center() for key in model_ids])
    d_rot = np.asarray([reference[key].cam_from_world().rotation.matrix().T for key in model_ids])
    measurements, depth = defaultdict(list), defaultdict(list)
    for row in rows(output / 'adjacent_edges.csv'):
        measurements[row['route']].append(row)
    for row in rows(output / 'depth_frame_support.csv'):
        depth[row['route']].append(row)
    depths = read(output / 'depth_support.json')
    for path, checksum in depths['input_sha256'].items():
        assert digest(Path(path)) == checksum
    inputs = {Path(p).name: Path(p) for p in depths['input_sha256']}
    training_ids = [frames[i]['frame_id'] for i in read(inputs['selection.json'])['train_indices']]
    assert len(training_ids) == 220
    with np.load(inputs['frames.npz'], allow_pickle=False) as d:
        cache_row = {value: i for i, value in enumerate(d['frame_ids'])}
    plain = np.load(inputs['depth_m.npy'], mmap_mode='r')
    visibility = np.load(inputs['good.npy'], mmap_mode='r')
    near, far = depths['depth_window_D_units']
    stride = depths['grid_stride']
    fixed_ids = {int(row['frame']) for row in depth['historical_D_depth_camera']}
    assert len(fixed_ids) == 29 and fixed_ids <= set(training_ids) and (near, far, stride) == (.3, 4, 4)
    denominators = {}
    for frame in fixed_ids:
        index = cache_row[frame]
        candidates = plain[index, ::stride, ::stride]
        mask = visibility[index, ::stride, ::stride]
        denominators[frame] = int(np.count_nonzero(mask & (candidates > near) & (candidates < far)))
    depth_summary = {}
    for route, depth_rows in depth.items():
        assert {int(row['frame']): int(row['valid_depth_pixels']) for row in depth_rows} == denominators
        den = sum(int(row['valid_depth_pixels']) for row in depth_rows)
        num = sum(int(row['supported_pixels']) for row in depth_rows)
        assert len(depth_rows) == 29 and den == 132110
        assert num == depths['routes'][route]['supported_pixels']
        depth_summary[route] = (num, den)
    matrix = {}
    with closing(sqlite3.connect(frozen.as_uri() + '?immutable=1', uri=True)) as db:
        db_names = {name: i for (i, name) in db.execute('SELECT image_id, name FROM images')}
        for route, expected in report.items():
            model_path = Path(expected['model_path'])
            model = pc.Reconstruction(model_path)
            for filename, sha in expected['model_file_sha256'].items():
                assert digest(model_path / filename) == sha
            actual = {im.name: im for im in model.images.values() if im.has_pose}
            assert model.is_valid()
            assert expected['registered'] == len(actual)
            assert expected['points'] == len(model.points3D) and expected['observations'] == model.compute_num_observations()
            scored, missed, reproj = train_reprojection(model, actual, np.array(model_ids)[train])
            assert (scored, missed) == (expected['train_observations_scored'], expected['train_observations_unscored'])
            np.testing.assert_allclose(reproj, [expected['train_reprojection_px'][k] for k in ('p50', 'p90')], atol=1e-10, rtol=0)
            adjacent, so3, optical, steps = [], [], [], []
            sum_by_role = defaultdict(list)
            route_rows = measurements[route]
            for i, (n0, n1) in enumerate(zip(model_ids[:-1], model_ids[1:])):
                row = route_rows[i]
                assert (row['from_name'], row['to_name']) == (n0, n1)
                a, b = db_names[n0], db_names[n1]
                pair = pair_id(a, b)
                record = db.execute('SELECT rows, data FROM two_view_geometries WHERE pair_id=?', (pair,)).fetchone()
                count = 0
                if n0 in actual and n1 in actual:
                    im0, im1 = actual[n0], actual[n1]
                    r0, r1 = (im.cam_from_world().rotation.matrix() for im in (im0, im1))
                    so3.append(np.degrees(Rotation.from_matrix(r1 @ r0.T).magnitude()))
                    optical.append(np.degrees(np.arctan2(np.linalg.norm(np.cross(r0[2], r1[2])), r0[2] @ r1[2])))
                    steps.append(np.linalg.norm(im0.projection_center() - im1.projection_center()))
                    if record and record[0]:
                        matches = np.frombuffer(record[1], dtype='<u4').reshape(record[0], 2)
                        if a > b:
                            matches = matches[:, ::-1]
                        for l, r in matches:
                            p, q = im0.points2D[int(l)], im1.points2D[int(r)]
                            count += p.has_point3D() and p.point3D_id == q.point3D_id
                else:
                    so3.append(np.nan)
                    optical.append(np.nan)
                    steps.append(np.nan)
                assert count == int(row['same_3D_for_fixed_denominator'])
                adjacent.append(count)
                sum_by_role[row['role']].append(count)
            so3, optical, steps = map(np.asarray, (so3, optical, steps))
            flags = (so3 > 60) | (optical > 60) | (steps > 5 * np.nanmedian(steps))
            assert flags.tolist() == [row['flagged'] == 'True' for row in route_rows]
            quant = percentiles(adjacent, (10, 50))
            assert quant == [expected['verified_same_3D_per_adjacent'][k] for k in ('p10', 'p50')]
            dev = {}
            if len(actual) == 251:
                centers = np.asarray([actual[key].projection_center() for key in model_ids])
                matrices = np.asarray([actual[key].cam_from_world().rotation.matrix().T for key in model_ids])
                scale, R, shift = fit_train_sim3(centers[train], d_centers[train])
                errors = np.linalg.norm(scale * centers[~train] @ R.T + shift - d_centers[~train], axis=1)
                attitude = R @ matrices[~train]
                rotations = np.degrees(Rotation.from_matrix(attitude.transpose(0, 2, 1) @ d_rot[~train]).magnitude())
                dev = {'center': percentiles(errors), 'so3': percentiles(rotations)}
                for k, key in [('center', 'D_aligned_development_center_error'), ('so3', 'D_aligned_development_rotation_error_deg')]:
                    # Near zero the archived arccos angle loses a few microdegrees.
                    tolerance = 5e-6 if k == 'so3' else 1e-8
                    np.testing.assert_allclose(dev[k], [expected[key][p] for p in ('p50', 'p90')], atol=tolerance, rtol=0)
            matrix[route] = {'registered': len(actual), 'flagged_edges': int(flags.sum()),
                             'target_verified_same_points': sum_by_role['target'], 'verified_same_point_p10_p50': quant,
                             'points': len(model.points3D), 'obs': model.compute_num_observations(),
                             'train_reprojection_px_p50_p90': reproj, 'train_observations_scored': scored,
                             'dev_vs_D_p50_p90': dev, 'fixed_depth_support': depth_summary.get(route)}
    return matrix


def paired_control(primary, control, frozen, frames):
    weighted = primary / 'weighted'
    w_rotation = read(weighted / 'weighted_rotation.json')
    c_rotation = read(control / 'weighted_rotation.json')
    inputs = read(control / 'inputs.json')
    diag = read(primary / 'diagnosis/inputs.json')['input_sha256']
    lock_sha = digest(primary / 'diagnosis/interventions_locked.json')
    assert lock_sha == inputs['interventions_locked_sha256'] == (weighted / 'interventions_locked.sha256').read_text().strip()
    assert digest(frozen) == inputs['frozen_database_sha256']
    assert digest(control / 'input.db') == digest(weighted / 'input.db')
    copy = primary / 'diagnosis/copy.db'
    assert digest(copy) == inputs['diagnostic_database_copy_sha256']
    header_delta = database_header_changes(control / 'input.db', copy)
    assert digest(control / 'mapping_options.txt') == digest(weighted / 'mapping_options.txt')
    for file, sha in inputs['source_file_sha256'].items():
        if file.endswith(('/weighted.py', '/cycles.py', '/protocol.json', '.so')):
            assert sha == diag[file]
    assert w_rotation.keys() == c_rotation.keys()
    assert all(step['weights_nonunit'] == 0 and step['weights_min'] == step['weights_max'] == 1 for step in c_rotation.values())
    assert all(step['weights_nonunit'] > 0 and step['weights_min'] == .05 for step in w_rotation.values())
    return {'nonunit_weight_counts': {k: w_rotation[k]['weights_nonunit'] for k in w_rotation},
            'both_replay_copies_sqlite_header_changes_vs_diagnostic': header_delta,
            'control_nonunit_weight_counts': {k: c_rotation[k]['weights_nonunit'] for k in c_rotation},
            'weighted_valid_track_edges': read(weighted / 'weighted_tracks.json')['valid_edges_used'],
            'control_valid_track_edges': read(control / 'weighted_tracks.json')['valid_edges_used'],
            'exports': evaluate(control, frozen, frames, control=True)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--diagnosis-only', action='store_true')
    p.add_argument('--control', type=Path)
    p.add_argument('--scratch', type=Path, required=True)
    args = p.parse_args()
    run = args.run
    paths = read(run / 'diagnosis/inputs.json')['input_sha256']
    frozen = next(Path(p) for p in paths if p.endswith('/frozen.db'))
    frames = read(frozen.parent / 'frames.json')
    result = {'diagnosis': diagnose(run, frozen, frames, args.scratch)}
    if not args.diagnosis_only:
        if (run / 'pruned/pruned_database_receipt.json').is_file():
            result['pruned_database'] = pruned_db(run, frozen)
        result['exports'] = evaluate(run, frozen, frames)
        if args.control:
            result['paired_public_replay_control'] = paired_control(run, args.control, frozen, frames)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
