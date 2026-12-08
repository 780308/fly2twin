"""Trace one real outdoor1 pixel to the exact sampled Gaussian seed and check voxel sensitivity."""
import argparse
from pathlib import Path

from prepare_ablation import diagnostics, geometry, write_rows
from s20_prepare import read_json, write_json
import numpy as np
from PIL import Image, ImageDraw


def voxel_keys(points, queries, voxel):
    origin = points.min(axis=0) - voxel * .5
    bounds = tuple((np.floor((points.max(axis=0) - origin) / voxel) + 1).astype(int))

    def keys(xyz):
        cells = np.floor((xyz - origin) / voxel).astype(np.int64)
        return np.ravel_multi_index(cells.T, bounds)

    return keys(points), keys(queries), origin


def annotate(picture, u, v):
    draw = ImageDraw.Draw(picture)
    draw.ellipse((u - 13, v - 13, u + 13, v + 13), outline='#ffe949', width=5)
    draw.line((u - 8, v, u + 8, v), fill='#ffe949', width=3)
    draw.line((u, v - 8, u, v + 8), fill='#ffe949', width=3)
    return picture


def trace(root, report, src):
    info, views, factor, center, ids, poses, K, depth, good, owners = src
    point_frames, color_frames, _ = geometry.fuse_frames(views, ids, poses, K, depth, good, owners, np.zeros(len(ids)))
    points, colors = np.concatenate(point_frames), np.concatenate(color_frames)
    core = geometry.fusion
    base_xyz, base_rgb = core.voxel_down_sample(points, colors, core.VOXEL_M)
    final_xyz, final_rgb, voxel = core.adaptive_cloud(base_xyz, base_rgb, geometry.MAX_POINTS)
    with np.load(root / 'geometry/off/initial.npz', allow_pickle=False) as archived:
        if not np.array_equal((final_xyz / factor + center).astype(np.float32), archived['points']):
            raise ValueError('Per-voxel teaching replay did not reconstruct the actual initializer')
        if not np.array_equal(final_rgb.astype(np.float32), archived['colors']):
            raise ValueError('Per-voxel teaching replay changed voxel colors')

    frame = 1046
    index = int(np.searchsorted(ids, frame))
    neighbors = core.partners(poses)
    _, keep = core.frame_points(index, poses, K, depth, good, neighbors)
    raw_keys, frame_keys, origin_base = voxel_keys(points, point_frames[index], core.VOXEL_M)
    unique_raw, raw_counts = np.unique(raw_keys, return_counts=True)
    base_index = np.searchsorted(unique_raw, frame_keys)
    base_keys, coarse_keys, origin_coarse = voxel_keys(base_xyz, base_xyz[base_index], voxel['voxel_m'])
    unique_base, base_counts = np.unique(base_keys, return_counts=True)
    final_index = np.searchsorted(unique_base, coarse_keys)
    picked = np.random.default_rng(42).choice(len(final_xyz), 40_000, replace=False)
    rows, cols = np.nonzero(keep)
    candidate = np.flatnonzero(np.isin(final_index, picked) & (raw_counts[base_index] >= 2) & (base_counts[final_index] >= 2))
    best = int(candidate[np.argmin(np.hypot(rows[candidate] * 4 - 695, cols[candidate] * 4 - 506))])
    x, y = int(cols[best] * 2), int(rows[best] * 2)
    point = point_frames[index][best]
    original_rgb = geometry.load_image(views[frame]['image'], 'RGB')
    with np.load(views[frame]['depth'], allow_pickle=False) as archive:
        original_z, alpha = float(archive['depth_z'][y * 2, x * 2]), float(archive['alpha'][y * 2, x * 2])
        valid = archive['valid']
        depth_image = diagnostics.color_depth(archive['depth_z'], valid)
    if not valid[y * 2, x * 2]:
        raise ValueError('Teaching pixel is outside the archived valid mask')

    observations, matches = [], []
    for j in neighbors[index]:
        z, u, v = [float(values[0]) for values in geometry.project(point[None], poses[j], K[j])]
        uu, vv = int(np.rint(u)), int(np.rint(v))
        inside = z > .1 and 0 <= uu < depth.shape[2] and 0 <= vv < depth.shape[1]
        observed = float(depth[j, vv, uu]) if inside else None
        error = float(abs(np.log(max(observed, 1e-6) / max(z, 1e-6)))) if inside else None
        agrees = inside and error < core.SUPPORT_LOG_RATIO
        row = dict(frame=int(ids[j]), inside=inside, u512=u, v512=v, sampled_u1024=uu * 2, sampled_v1024=vv * 2,
                   projected_camera_z_scene_unit=z / factor, observed_camera_z_scene_unit=observed / factor if inside else None,
                   abs_log_ratio=error, support=agrees)
        observations.append(row)
        if agrees:
            matches.append(row)
    required = min(2, max(sum(row['inside'] for row in observations), 1))
    if len(matches) < required:
        raise ValueError('Per-neighbor teaching calculations disagree with positive fusion decision')

    coarse_row = final_index[best]
    initial_row = int(np.flatnonzero(picked == coarse_row).item())
    norm = read_json(report / 'input_receipt.json')['historical_normalization']
    config = read_json(norm['path'])
    final_rounded = (final_xyz[coarse_row] / factor + center).astype(np.float32)
    XYZ = (final_rounded - np.asarray(config['normalization_center'])) / config['meters_per_unit']
    tiles = [(f'{frame} RGB ({x * 2},{y * 2})', annotate(Image.fromarray(original_rgb), x * 2, y * 2)),
             (f'{frame} PGSR optical z={original_z:.6f}', annotate(depth_image, x * 2, y * 2))]
    for observation in sorted(matches, key=lambda row: row['abs_log_ratio'])[:2]:
        neighbor = observation['frame']
        image = Image.fromarray(geometry.load_image(views[neighbor]['image'], 'RGB'))
        tiles.append((f'{neighbor} |log ratio|={observation["abs_log_ratio"]:.4f}',
                      annotate(image, observation['sampled_u1024'], observation['sampled_v1024'])))
    diagnostics.publish_sheet(report / 'figures/pixel_fusion_trace.jpg', [tiles])
    write_json(report / 'pixel_fusion_trace.json', dict(
        source_frame=frame, native_u=x * 2, native_v=y * 2, sampled_u512=x, sampled_v512=y,
        native_rgb=original_rgb[y * 2, x * 2].tolist(), native_camera_z_scene_unit=original_z, native_alpha=alpha,
        K_512=K[index].tolist(), c2w=views[frame]['c2w'],
        source_xyz_scene_unit=(point / factor + center).tolist(), working_origin_scene_unit=center.tolist(),
        working_units_per_scene_unit=factor, base_voxel_size_scene_unit=core.VOXEL_M / factor,
        base_voxel_index=int(base_index[best]), base_voxel_raw_points=int(raw_counts[base_index[best]]),
        base_voxel_origin_scene_unit=(origin_base / factor + center).tolist(),
        base_voxel_mean_scene_unit=(base_xyz[base_index[best]] / factor + center).tolist(),
        coarse_voxel_index=int(coarse_row), coarse_voxel_size_scene_unit=voxel['voxel_m'] / factor,
        coarse_voxel_base_points=int(base_counts[coarse_row]),
        coarse_voxel_origin_scene_unit=(origin_coarse / factor + center).tolist(),
        coarse_voxel_mean_scene_unit=final_rounded.tolist(), coarse_voxel_rgb=final_rgb[coarse_row].tolist(),
        random_seed=42, sampled_initial_gaussian_row=initial_row, initial_mean_normalized=XYZ.astype(np.float32).tolist(),
        geometric_in_image_neighbors=sum(row['inside'] for row in observations),
        required_neighbor_support=required, passing_neighbor_support=len(matches), neighbor_projections=observations))
    return base_xyz, base_rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    result = []
    for arm in ('S55', 'S80'):
        root = args.run / arm
        src = geometry.fusion_inputs(root)
        _, views, factor, center, ids, poses, K, depth, good, owners = src
        if arm == 'S80':
            xyz, rgb = trace(root, args.report, src)
        else:
            points, colors, _ = geometry.fuse_frames(views, ids, poses, K, depth, good, owners, np.zeros(len(ids)))
            xyz, rgb, _ = geometry.fusion.cloud_from_frames(points, colors, max_points=0)
        xyz = (xyz / factor + center).astype(np.float32)
        for row in views.values():
            if row['split'] != 'test':
                continue
            intrinsics = np.asarray(row['K'])
            intrinsics[:2] /= geometry.STRIDE
            domain = geometry.load_image(row['mask'], 'L')[::geometry.STRIDE, ::geometry.STRIDE] != 0
            projected, _ = diagnostics.render_points(xyz, rgb, np.asarray(row['c2w']), intrinsics, domain.shape)
            hits = int((np.isfinite(projected) & domain).sum())
            result.append(dict(arm=arm, frame=row['id'], fused_points_base_voxel=len(xyz), observed_pixels=int(domain.sum()),
                               hit_pixels=hits, hit_pct=100 * hits / domain.sum()))
    write_rows(args.report / 'fixed_voxel_projection.csv', result)


if __name__ == '__main__':
    main()
