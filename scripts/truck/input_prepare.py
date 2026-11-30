#!/usr/bin/env python3
"""Adapt undistorted COLMAP models and RGB to Fly2Twin's Truck input contract."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import pycolmap


def save_json(path, payload):
    temporary = path.with_suffix(path.suffix + '.part')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def percentiles(values):
    return dict(zip(('min', 'p01', 'p10', 'p50', 'p90', 'p95', 'p99', 'max'),
                    np.percentile(values, [0, 1, 10, 50, 90, 95, 99, 100]).tolist()))


def rgb_files(image_directory):
    extensions = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}
    return {
        path.relative_to(image_directory).as_posix(): path
        for path in image_directory.rglob('*')
        if path.is_file() and path.suffix.lower() in extensions
    }


def construct_selection(frame_ids, supplied=None):
    if supplied is None:
        test = set(range(7, len(frame_ids), 8))
        test_ids = [frame_ids[index] for index in sorted(test)]
        train_ids = [frame_id for index, frame_id in enumerate(frame_ids) if index not in test]
    else:
        train_ids = supplied['train_frame_ids']
        test_ids = supplied['holdout_frame_ids'] + supplied.get('interpolation_frame_ids', [])
    train_set = set(train_ids)
    test_set = set(test_ids)
    if len(train_set) != len(train_ids) or len(test_set) != len(test_ids):
        raise ValueError('Repeated frame ID in frozen split')
    if train_set & test_set or train_set | test_set != set(frame_ids):
        raise ValueError('Frozen train and holdout IDs must be disjoint and cover the prepared images')
    train_indices = [index for index, frame_id in enumerate(frame_ids) if frame_id in train_set]
    test_indices = [index for index, frame_id in enumerate(frame_ids) if frame_id in test_set]
    if len(train_indices) < 2:
        raise ValueError('At least two training cameras are required')
    return {
        'train_indices': train_indices,
        'test_indices': test_indices,
        'train_frame_ids': [frame_ids[index] for index in train_indices],
        'holdout_frame_ids': supplied['holdout_frame_ids'] if supplied is not None else test_ids,
        'interpolation_frame_ids': supplied.get('interpolation_frame_ids', []) if supplied is not None else [],
        'purpose': 'fixed development RGB holdout; camera geometry may have used the full image set',
    }


def pinhole_intrinsics(camera, size, version):
    if camera.model_name not in ('PINHOLE', 'SIMPLE_PINHOLE'):
        raise ValueError(f'Camera {camera.camera_id} is {camera.model_name}; supply a COLMAP-undistorted model')
    width, height = size
    cal_w, cal_h = int(camera.width), int(camera.height)
    if version != 'A' and (cal_w, cal_h) != size:
        raise ValueError(f'Camera {camera.camera_id} is {cal_w}x{cal_h} but RGB is {width}x{height}')
    sx, sy = width / cal_w, height / cal_h
    # COLMAP centers are 0.5+index. Integer-centered JPEG coordinates are s*(COLMAP xy) - 0.5.
    grid = np.array([[sx, 0, -0.5], [0, sy, -0.5], [0, 0, 1]], dtype=np.float64)
    return grid @ camera.calibration_matrix(), grid


def collect_observations(rec, ordered, c2w, grid, K, train_indices, size, points, point_ids):
    all_depths, errors, rows = [], [], []
    numerical = 0.0
    overlays = {}
    worst_index, worst_p90, worst_overlay = None, -np.inf, None
    sample_indices = set(np.asarray(train_indices)[np.linspace(0, len(train_indices) - 1, min(4, len(train_indices))).astype(int)])
    for index in train_indices:
        image = ordered[index]
        observations = image.get_observation_points2D()
        if not len(observations):
            rows.append(dict(name=image.name, observations=0))
            continue
        ids = np.fromiter((point.point3D_id for point in observations), np.uint64, len(observations))
        indices = np.searchsorted(point_ids, ids)
        if np.any(indices >= len(points)) or not np.array_equal(point_ids[indices], ids):
            raise ValueError(f'COLMAP observation references missing sparse point in {image.name}')
        source_xyz = points[indices]
        original_xy = np.array([point.xy for point in observations], dtype=np.float64).reshape(-1, 2)
        xyz = (source_xyz - c2w[index, :3, 3]) @ c2w[index, :3, :3]
        valid = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0) & np.isfinite(original_xy).all(axis=1)
        xyz, original_xy = xyz[valid], original_xy[valid]
        if not len(xyz):
            rows.append(dict(name=image.name, observations=len(observations), valid_positive_depth=0))
            continue
        all_depths.append(xyz[:, 2])
        observed_xy = original_xy @ grid[index, :2, :2].T + grid[index, :2, 2]
        projected_h = xyz @ K[index].T
        projected_xy = projected_h[:, :2] / projected_h[:, 2:3]
        native = image.camera.img_from_cam(xyz)
        native_xy = native @ grid[index, :2, :2].T + grid[index, :2, 2]
        numerical = max(numerical, float(np.abs(native_xy - projected_xy).max()))
        errors_here = np.linalg.norm(projected_xy - observed_xy, axis=1)
        errors.append(errors_here)
        distribution = percentiles(errors_here)
        rows.append(dict(
            name=image.name, observations=len(observations), valid_positive_depth=len(xyz),
            work_image_reprojection_px=distribution,
            projections_in_image=int(np.sum(np.all((projected_xy >= -0.5) & (projected_xy < np.asarray(size) - 0.5), axis=1))),
        ))
        if index in sample_indices:
            overlays[index] = (observed_xy, projected_xy)
        if distribution['p90'] > worst_p90:
            worst_index, worst_p90, worst_overlay = index, distribution['p90'], (observed_xy, projected_xy)
    if not all_depths or numerical > 1e-8:
        raise ValueError(f'Invalid training observations or camera/intrinsics conversion error ({numerical:g}px)')
    overlays[worst_index] = worst_overlay
    return np.concatenate(all_depths), np.concatenate(errors), rows, numerical, overlays, worst_index


def save_contact_sheet(paths, labels, target, columns=6, count=18):
    indices = np.linspace(0, len(paths) - 1, min(count, len(paths))).astype(int)
    tile_w, tile_h, cap_h = 196, 112, 22
    rows = (len(indices) + columns - 1) // columns
    sheet = Image.new('RGB', (columns * tile_w, rows * (tile_h + cap_h)), '#141b23')
    draw = ImageDraw.Draw(sheet)
    for position, index in enumerate(indices):
        with Image.open(paths[index]) as source:
            tile = ImageOps.contain(source, (tile_w, tile_h))
        x, y = (position % columns) * tile_w, (position // columns) * (tile_h + cap_h)
        sheet.paste(tile, (x + (tile_w - tile.width) // 2, y + (tile_h - tile.height) // 2))
        draw.text((x + 6, y + tile_h + 3), labels[index], fill='white')
    sheet.save(target)


def save_overlays(paths, overlays, errors_folder):
    errors_folder.mkdir(exist_ok=True)
    for index, (obs, pred) in overlays.items():
        with Image.open(paths[index]) as source:
            canvas = source.copy()
        draw = ImageDraw.Draw(canvas)
        for selected in np.linspace(0, len(obs) - 1, min(180, len(obs))).astype(int):
            x, y = obs[selected]
            a, b = pred[selected]
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), outline='#ffd35c')
            draw.point((a, b), fill='#39e6ff')
        canvas.save(errors_folder / f'{paths[index].stem}.jpg', quality=94)


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=True)
    rec = pycolmap.Reconstruction(str(args.model))
    paths_by_name = rgb_files(args.images)
    registered = {rec.images[image_id].name: rec.images[image_id] for image_id in rec.reg_image_ids()}
    if set(paths_by_name) != set(registered):
        missing = sorted(set(registered) - set(paths_by_name))
        extra = sorted(set(paths_by_name) - set(registered))
        raise ValueError(f'RGB does not exactly match registered COLMAP names; missing={missing}, unregistered={extra}')
    names = sorted(registered, key=lambda name: int(Path(name).stem))
    frame_ids = [int(Path(name).stem) for name in names]
    if not frame_ids or len(set(frame_ids)) != len(frame_ids):
        raise ValueError('Need unique numeric COLMAP image stems')
    selection = construct_selection(frame_ids, json.loads(args.selection.read_text()) if args.selection else None)
    train_indices = selection['train_indices']
    train_set = set(train_indices)
    ordered = [registered[name] for name in names]
    paths = [paths_by_name[name].resolve() for name in names]

    timestamps = {}
    if args.timestamps:
        for row in json.loads(args.timestamps.read_text())['frames']:
            frame_id = int(row['frame_id'])
            if frame_id in timestamps:
                raise ValueError(f'Duplicate timestamp for frame {frame_id}')
            timestamps[frame_id] = row
        if set(frame_ids) - set(timestamps):
            raise ValueError('Missing source timestamps for requested frames')

    frames, frame_map, cameras = [], [], {}
    c2w = np.repeat(np.eye(4)[None], len(names), axis=0)
    K, grid = np.empty((len(names), 3, 3)), np.empty((len(names), 3, 3))
    size = None
    for index, (frame_id, path, image) in enumerate(zip(frame_ids, paths, ordered)):
        with Image.open(path) as rgb:
            rgb.load()
            if rgb.mode != 'RGB':
                raise ValueError(f'Expected RGB in {path}, got {rgb.mode}')
            if size is None:
                size = rgb.size
            elif rgb.size != size:
                raise ValueError(f'Mixed image resolutions; {path} has {rgb.size}, expected {size}')
        camera = rec.cameras[image.camera_id]
        K[index], grid[index] = pinhole_intrinsics(camera, size, args.version)
        if min(K[index, 0, 0], K[index, 1, 1]) <= 0:
            raise ValueError(f'Nonpositive focal length for {image.name}')
        cameras[str(image.camera_id)] = dict(
            model=camera.model_name, native_resolution=[int(camera.width), int(camera.height)],
            native_params=camera.params.tolist(), rgb_resolution=list(size),
            colmap_to_rgb_integer_center=grid[index].tolist(), rgb_K=K[index].tolist(),
        )
        c2w[index, :3] = image.cam_from_world().inverse().matrix()
        source_row = timestamps.get(frame_id, {})
        timestamp = int(source_row['timestamp_ns']) if args.timestamps else index * 1_000_000_000
        frames.append(dict(frame_id=frame_id, timestamp_ns=timestamp, path=str(path)))
        frame_map.append(dict(
            source_version=args.version, frame_id=frame_id, source_name=image.name, source_frame_index=source_row.get('source_frame_index'),
            source_pts=source_row.get('pts'), time_base=source_row.get('time_base'), timestamp_ns=timestamp,
            timestamp_kind='decoded_video_pts' if args.timestamps else 'ordering_placeholder',
            path=str(path), image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            preprocessing=(
                'official Inria JPEG; preserved byte-for-byte; calibrated pinhole resized to delivered grid'
                if args.version == 'A' else 'COLMAP pinhole grid; upstream RGB preparation retained'
            ),
            width=size[0], height=size[1], colmap_image_id=int(image.image_id),
            colmap_camera_id=int(image.camera_id), camera_index=index,
            split='train' if index in train_set else 'development_holdout',
        ))
    timestamps_ns = np.array([row['timestamp_ns'] for row in frames], np.int64)
    if np.any(np.diff(timestamps_ns) <= 0):
        raise ValueError('Timestamps must be strictly increasing in frame ID order')
    R = c2w[:, :3, :3]
    if not np.isfinite(c2w).all() or not np.isfinite(K).all() or not np.allclose(np.linalg.det(R), 1) or not np.allclose(R @ R.transpose(0, 2, 1), np.eye(3)):
        raise ValueError('Non-finite or invalid camera transform')

    model_points = rec.points3D
    point_ids = np.array(sorted(model_points), dtype=np.uint64)
    points = np.array([model_points[point_id].xyz for point_id in point_ids], dtype=np.float64)
    colors = np.array([model_points[point_id].color for point_id in point_ids], dtype=np.uint8)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError('COLMAP sparse points are empty or contain nonfinite positions')

    depths, errors, per_image, numerical_error, overlays, worst_index = collect_observations(
        rec, ordered, c2w, grid, K, train_indices, size, points, point_ids)
    center = np.median(c2w[train_indices, :3, 3], axis=0)
    factor = args.depth_target / np.median(depths)
    work_c2w = c2w.copy()
    work_c2w[:, :3, 3] = factor * (c2w[:, :3, 3] - center)
    work_points = factor * (points - center)
    world_to_work, work_to_world = np.eye(4), np.eye(4)
    world_to_work[:3, :3] *= factor
    world_to_work[:3, 3] = -factor * center
    work_to_world[:3, :3] /= factor
    work_to_world[:3, 3] = center
    work_z = factor * depths
    roundtrip = work_points / factor + center
    world_roundtrip_error = float(np.abs(roundtrip - points).max())
    shifts = np.linalg.norm(np.diff(work_c2w[:, :3, 3], axis=0), axis=1)
    forward = work_c2w[:, :3, 2]
    turns = np.degrees(np.arccos(np.clip(np.sum(forward[:-1] * forward[1:], axis=1), -1, 1)))
    train_centers = work_c2w[train_indices, :3, 3]
    camera_distances = np.linalg.norm(train_centers[:, None] - train_centers[None, :], axis=2)
    neighbors = (camera_distances < 1.5).sum(axis=1) - 1
    units = dict(
        source_model=str(args.model.resolve()), units='arbitrary', measured=False, physical_scale_known=False,
        definition='work=scale*(source-center); rotation unchanged; median positive training observation camera-z target',
        scale=float(factor), center=center.tolist(), source_to_work=world_to_work.tolist(),
        work_to_source=work_to_world.tolist(), camera_z_target_work=args.depth_target,
        positive_training_observations=len(depths), source_camera_z=percentiles(depths),
        work_camera_z=percentiles(work_z),
        max_point_roundtrip_absolute_error_source=world_roundtrip_error,
        fusion_distance_hold_fraction=float(np.mean((work_z > 0.3) & (work_z < 4.0))),
        training_centers_within_1p5_excluding_self=percentiles(neighbors),
    )
    observation_report = dict(
        version=args.version, colmap_model=str(args.model.resolve()), resolution=list(size),
        camera_coordinate_convention='c2w, optical right/down/forward, integer-center RGB K',
        cameras=cameras, source_colmap_cameras=rec.num_cameras(), registered_frames=len(names),
        image_validation=dict(all_decoded=True, mode='RGB', missing=[], extra=[]), train_frames=len(train_indices),
        development_frames=len(selection['test_indices']), sparse_points=len(points),
        all_colmap_point_track_length=percentiles([model_points[point_id].track.length() for point_id in point_ids]),
        train_reprojection_px=percentiles(errors), train_observations=len(errors),
        max_difference_from_scaled_pycolmap_projection_px=numerical_error,
        worst_training_reprojection_p90_frame_id=frame_ids[worst_index],
        step_distance_work=percentiles(shifts), adjacent_axis_angle_deg=percentiles(turns),
        work_camera_centers_min=work_c2w[:, :3, 3].min(axis=0).tolist(),
        work_camera_centers_max=work_c2w[:, :3, 3].max(axis=0).tolist(), per_image=per_image,
    )

    save_overlays(paths, overlays, args.output / 'reprojection')
    save_contact_sheet(paths, [f'{fid:04d}  ' + ('train' if i in train_set else 'dev') for i, fid in enumerate(frame_ids)],
                       args.output / 'contact_sheet.jpg')
    with (args.output / 'frame_map.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(frame_map[0]))
        writer.writeheader()
        writer.writerows(frame_map)
    camera_file = args.output / 'cameras.npz'
    with camera_file.with_suffix('.npz.part').open('wb') as stream:
        np.savez_compressed(stream, frame_ids=np.array(frame_ids), c2w=work_c2w, K=K,
                            points=work_points, colors=colors.astype(np.float32) / 255,
                            source_c2w=c2w, source_point_ids=point_ids, resolution=np.array(size),
                            timestamp_ns=timestamps_ns)
    camera_file.with_suffix('.npz.part').replace(camera_file)
    save_json(args.output / 'source_to_work.json', units)
    save_json(args.output / 'selection.json', selection)
    save_json(args.output / 'observation_reprojection.json', observation_report)
    save_json(args.output / 'manifest.json', {
        'resolution': list(size), 'frames': frames,
        'source_version': args.version,
        'timestamp_kind': 'decoded_video_pts' if args.timestamps else 'ordering_placeholder',
        'camera_units': 'arbitrary',
    })
    print(json.dumps({key: observation_report[key] for key in (
        'registered_frames', 'train_frames', 'development_frames', 'train_observations',
        'train_reprojection_px', 'sparse_points', 'max_difference_from_scaled_pycolmap_projection_px')}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--version', choices=('A', 'B', 'C', 'C-stills'), required=True)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--timestamps', type=Path)
    parser.add_argument('--depth-target', type=float, default=2.0)
    args = parser.parse_args()
    if not np.isfinite(args.depth_target) or args.depth_target <= 0:
        parser.error('--depth-target must be a finite positive value')
    prepare(args)


if __name__ == '__main__':
    main()
