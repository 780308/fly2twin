"""Recompute a deterministic subset of linear-SLERP S20 held-out projections."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import pycolmap as pc
from scipy.spatial.transform import Rotation, Slerp

from readback_p1 import digest, percentiles, read, rows

PHASE2 = Path(__file__).resolve().parents[3] / 'phase2/2026-12-01/M6_navigation'
sys.path.insert(0, str(PHASE2))
from score_visual_alignment import locate_heldout


def zbuffer(points, attitude, center, K, size):
    camera = (points - center) @ attitude
    camera = camera[np.isfinite(camera).all(axis=1) & (camera[:, 2] > .5)]
    scaled = camera @ K.T
    pixels = np.rint(scaled[:, :2] / scaled[:, 2, None]).astype(int)
    w, h = size
    good = (pixels[:, 0] >= 0) & (pixels[:, 0] < w) & (pixels[:, 1] >= 0) & (pixels[:, 1] < h)
    u, v = pixels[good].T
    image = np.full((h, w), np.inf)
    np.minimum.at(image, (v, u), camera[good, 2])
    return image


def calculate_depth(xy, xyz, points, attitude, center, K, size, with_shift):
    original = zbuffer(points, attitude, center, K, size)
    moved = zbuffer(points + [.30, -.25, .15], attitude, center, K, size) if with_shift else None
    width, height = size
    errors, shifted_errors = [], []
    for (u, v), z in zip(np.rint(xy).astype(int), (xyz - center) @ attitude[:, 2]):
        if not (0 <= u < width and 0 <= v < height and np.isfinite(z) and z > 0):
            continue
        yy, xx = slice(max(v - 3, 0), v + 4), slice(max(u - 3, 0), u + 4)
        patch = original[yy, xx]
        samples = patch[np.isfinite(patch)]
        if len(samples) and np.ptp(samples) < .25:
            errors.append(abs(z - min(samples)))
            if moved is not None:
                alternative = np.min(moved[yy, xx])
                if np.isfinite(alternative):
                    shifted_errors.append(abs(z - alternative))
    return len(errors), percentiles(errors), len(shifted_errors), percentiles(shifted_errors)


def run(root, scratch):
    for name in ('high', 'low'):
        window = root / name
        out = read(window / 'binding_summary.json')
        model_path = Path(out['frozen_phaseII_source_ba_model'])
        historical = model_path.parents[1]
        source_db = historical / 'visual_sfm/features.db'
        copy_path = scratch / f'sample_features_{name}.db'
        shutil.copyfile(source_db, copy_path)
        assert digest(copy_path) == digest(source_db)
        pc.set_random_seed(42)
        database = pc.Database.open(copy_path)
        model = pc.Reconstruction(model_path)
        camera = next(iter(model.cameras.values()))
        registered = [model.images[i] for i in model.reg_image_ids()]
        calibration = read(window / 'transforms.json')
        B = read(root / 'interpolation_train.json')[name]
        K, size = np.asarray(calibration['K_undistorted']), calibration['image_size']
        with np.load(window / 'measurements.npz') as raw:
            origin, pos = raw['pose_ns'][0], raw['pos']
            time = (raw['pose_ns'] - origin) / 1e9
            pose = Slerp(time, Rotation.from_quat(raw['quat']))
            cloud_packet = raw['lidar_packet']
            lidar_time, lidar_xyz = raw['lidar_ns'], raw['lidar_xyz']
        T_body_lidar = np.asarray(calibration['T_imu_from_lidar'])
        T_body_cam = np.asarray(B['fixed_T_imu_from_camera'])
        view_rows = [row for row in rows(window / 'heldout_binding.csv') if row['arm'] == 'linear_slerp']
        good_rows = [row for row in view_rows if row['status'] == 'ok' and int(row['pnp_depth_pairs']) >= 20]
        samples = {good_rows[idx]['image'] for idx in (0, len(good_rows) // 2, len(good_rows) - 1)}
        first, last = (select(int(img.name[:6]) for img in registered) for select in (min, max))
        for row in view_rows:
            image = row['image']
            index = int(image[:6])
            if not first <= index <= last:
                assert row['pnp_status_independent_of_offset'] == 'outside_registered_training_span'
                continue
            refs = [img for img in registered if abs(int(img.name[:6]) - index) <= 18]
            image_id = database.read_image_with_name(image).image_id
            recovered = locate_heldout(model, database, image, database.read_keypoints(image_id), camera, refs)
            assert (recovered is not None) == (row['pnp_status_independent_of_offset'] == 'ok'), (name, image)
            if image not in samples:
                continue
            assert recovered is not None
            camera_pose, xy, xyz = recovered
            assert len(xy) == int(row['pnp_inliers'])
            packet_index = int(round(index * 1.5))
            left, right = np.searchsorted(cloud_packet, [packet_index - 89, packet_index + 90])
            local = slice(left, right, 2)
            sample = (lidar_time[local] - origin) / 1e9
            translation = np.column_stack([np.interp(sample, time, component) for component in pos.T])
            body_points = lidar_xyz[local] @ T_body_lidar[:3, :3].T + T_body_lidar[:3, 3]
            world_points = (pose(sample).apply(body_points) + translation).astype('f4')
            R, center = camera_pose.rotation.matrix(), camera_pose.translation
            clock = (int(row['camera_query_ns']) - origin) / 1e9
            world_body = pose(clock).as_matrix()
            sensor_center = np.array([np.interp(clock, time, p) for p in pos.T]) + world_body @ T_body_cam[:3, 3]
            sensor_R = world_body @ T_body_cam[:3, :3]
            pos_err = np.linalg.norm(center - sensor_center)
            rot_err = np.degrees(Rotation.from_matrix(R.T @ sensor_R).magnitude())
            pos_delta = abs(pos_err - float(row['camera_position_error_m']))
            rot_delta = abs(rot_err - float(row['camera_rotation_error_deg']))
            assert pos_delta <= 1e-6 and rot_delta <= 1e-6, (name, image, pos_delta, rot_delta)
            for prefix, r, c, control in (('pnp_', R, center, True), ('sensor_pose_', sensor_R, sensor_center, False)):
                count, depth, shift, negative = calculate_depth(xy, xyz, world_points, r, c, K, size, control)
                pair_delta = count - int(row[prefix + 'depth_pairs'])
                assert pair_delta == 0, (name, image, prefix, pair_delta)
                measured = [float(row[prefix + k]) for k in ('depth_error_p50_m', 'depth_error_p90_m')]
                np.testing.assert_allclose(depth, measured, atol=1e-6, rtol=0, err_msg=f'{name} {image} {prefix}')
                if control:
                    assert shift == int(row['pnp_shifted_pairs'])
                    np.testing.assert_allclose(negative[0], float(row['pnp_shifted_error_p50_m']), atol=1e-6, rtol=0)
                print(f'{name},{image},{prefix},{len(xy)},{count},{depth[0]},{depth[1]},{shift},'
                      f'{pos_err},{rot_err},{pair_delta},{abs(depth[0]-measured[0])},{pos_delta},{rot_delta}')
        database.close()
        copy_path.unlink()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('scratch', type=Path)
    args = parser.parse_args()
    print('window,image,projection,pnp_inliers,depth_pairs,depth_p50_m,depth_p90_m,shifted_control_pairs,'
          'position_error_m,rotation_error_deg,pair_count_delta,depth_p50_delta_m,position_error_delta_m,rotation_error_delta_deg')
    run(args.root, args.scratch)
