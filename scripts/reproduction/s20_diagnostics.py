"""Produce fixed-camera and fixed-ROI diagnostics for both S20 geometry arms."""
import argparse
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from s20_geometry import STRIDE, backproject, load_image, project, quantiles
from s20_prepare import checked, identity, read_json, write_json

ANCHOR_IDS = (1000, 1010)
MODES = ('off', 'on')
DISPLAY_DEPTH = (.01875, .25)
COLORS = {'stone_building_00': '#00d9e2', 'stone_building_01': '#00d9e2', 'steps_02': '#f8a841', 'road_10': '#e86794'}


def color_depth(z, valid):
    near, far = DISPLAY_DEPTH
    values = np.full(z.shape, 0, np.uint8)
    log_scaled = np.log(np.maximum(z[valid], near) / near) / np.log(far / near)
    values[valid] = (255 * np.clip(log_scaled, 0, 1)).astype(np.uint8)
    rgb = cv2.applyColorMap(values, cv2.COLORMAP_TURBO)[..., ::-1].copy()
    rgb[~valid] = (20, 28, 36)
    return Image.fromarray(rgb)


def camera_depth(view):
    with np.load(view['depth'], allow_pickle=False) as item:
        return item['depth_z'], item['valid']


def export_depths(root, views):
    output = root / 'depth' / 'selected'
    output.mkdir(parents=True, exist_ok=True)
    produced = []
    for view in views:
        if not view['depth']:
            continue
        source = Path(view['depth']).resolve(strict=True)
        archive = output / f'{view["id"]}.npz'
        if not archive.exists():
            archive.symlink_to(source)
        if archive.resolve() != source:
            raise ValueError(f'Unexpected depth link: {archive}')
        z, valid = camera_depth(view)
        preview = output / f'{view["id"]}.png'
        color_depth(z[::STRIDE, ::STRIDE], valid[::STRIDE, ::STRIDE]).save(preview)
        produced.append({'id': view['id'], 'name': view['name'], 'source': identity(source), 'preview': identity(preview)})
    write_json(root / 'depth' / 'report.json', {
        'source': 'historical S20 outdoor1 FINAL PGSR camera-z. New images visualize the original immutable depth export.',
        'validity': 'Historical alpha > 0, camera-z > minimum and matching source image domain; invalid cells use a neutral color.',
        'depth_display_scene_unit': list(DISPLAY_DEPTH), 'coordinate_unit': 'scene_unit', 'frames': produced,
    })


def trajectory(views, path):
    coordinates = np.asarray([v['c2w'] for v in views])[:, :3, 3]
    split = np.asarray([view['split'] == 'train' for view in views])
    origin = coordinates[split].mean(axis=0)
    basis = np.linalg.svd(coordinates[split] - origin, full_matrices=False)[2][:2]
    xy = (coordinates - origin) @ basis.T
    canvas = Image.new('RGB', (900, 300), '#141b23')
    draw = ImageDraw.Draw(canvas)
    # Keep the two projected axes at a common scale.
    scale = min(770 / np.ptp(xy[:, 0]), 155 / max(np.ptp(xy[:, 1]), .0001))
    pixels = ((xy - (xy.min(axis=0) + xy.max(axis=0)) / 2) * scale * [1, -1] + [450, 150]).astype(int)
    draw.line([tuple(p) for p in pixels[split]], fill='#63717c', width=2)
    for (x, y), view in zip(pixels, views):
        color = '#45d6ca' if view['depth'] else '#8097ae' if view['split'] == 'train' else '#f6a54a'
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
        if view['id'] in (958, 962, 1000, 1010, 1017, 1032, 1049):
            draw.text((x + 5, y + (7 if view['id'] in (958, 1010, 1032) else -16)), str(view['id']), fill='#edf2f7')
    draw.text((25, 22), 'S20 outdoor1 | fixed historical camera centers in training-camera PCA coordinates', fill='#edf2f7')
    draw.text((25, 260), 'Train + depth', fill='#45d6ca')
    draw.text((210, 260), 'Train RGB only', fill='#8097ae')
    draw.text((405, 260), 'Conditional development PnP', fill='#f6a54a')
    canvas.save(path)


def render_points(points, colors, pose, K, shape):
    z, u, v = project(points, pose, K)
    height, width = shape
    front = np.flatnonzero((z > 0) & (u >= -.5) & (u < width - .5) & (v >= -.5) & (v < height - .5))
    rows, cols = np.rint(v[front]).astype(int), np.rint(u[front]).astype(int)
    depth = np.full(shape, np.inf, dtype=np.float64)
    rgb = np.full((*shape, 3), (20, 28, 36), dtype=np.uint8)
    # A fixed radius-1 cross splat makes the 512px diagnostic view easier to read.
    # Minimum camera-z wins, including over the center of any other projected point.
    offsets = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
    dr, dc = np.asarray(offsets).T
    yy, xx = rows[:, None] + dr, cols[:, None] + dc
    inside = (yy >= 0) & (yy < height) & (xx >= 0) & (xx < width)
    candidates = np.broadcast_to(front[:, None], yy.shape)[inside]
    key = (yy[inside] * width + xx[inside])
    order = np.lexsort((z[candidates], key))
    _, first = np.unique(key[order], return_index=True)
    selected = order[first]
    final_pixels, final_points = key[selected], candidates[selected]
    depth.reshape(-1)[final_pixels] = z[final_points]
    rgb.reshape(-1, 3)[final_pixels] = np.rint(255 * colors[final_points]).astype(np.uint8)
    return depth, Image.fromarray(rgb)


def publish_sheet(path, rows):
    cell_w, cell_h = rows[0][0][1].size
    columns = len(rows[0])
    sheet = Image.new('RGB', (cell_w * columns, (cell_h + 26) * len(rows)), '#18232d')
    draw = ImageDraw.Draw(sheet)
    for row, panels in enumerate(rows):
        for col, (title, panel) in enumerate(panels):
            x, y = col * cell_w, row * (cell_h + 26)
            sheet.paste(panel, (x, y + 26))
            draw.text((x + 7, y + 7), title, fill='#eff6ff')
    sheet.save(path, quality=93)


def diagnose(root, views):
    started = time.monotonic()
    old = read_json(root / 'input/selection.json')
    alignment = read_json(root / 'input/depth_alignment.json')
    output = root / 'geometry' / 'diagnostics'
    output.mkdir(parents=True, exist_ok=True)
    selected = {view['id']: view for view in views if view['id'] in ANCHOR_IDS}
    trees, clouds, arms = {}, {}, {}
    for mode in MODES:
        arms[mode] = arm = read_json(root / 'geometry' / mode / 'report.json')
        checked(arm['cloud'])
        with np.load(checked(arm['initial'])['path'], allow_pickle=False) as data:
            clouds[mode] = (data['points'], data['colors'])
        trees[mode] = cKDTree(clouds[mode][0])

    report, sheets = [], []
    tol = 2 * old['historical_surface_voxel_scene_unit']
    minbox, maxbox = np.asarray(old['historical_local_surface_bbox']['bounds'])
    source_control = checked(old['source_files']['historical_roi_sfm_support'])
    with np.load(source_control['path'], allow_pickle=False) as data:
        sfm_geometry = [data[f'roi_{index}_xyz'] for index in range(len(old['regions']))]
    for frame_id, view in selected.items():
        z_full, full_valid = camera_depth(view)
        z, valid = z_full[::STRIDE, ::STRIDE], full_valid[::STRIDE, ::STRIDE]
        pose, K_full = np.asarray(view['c2w']), np.asarray(view['K'])
        K = K_full.copy()
        K[:2] /= STRIDE
        picture = Image.fromarray(load_image(view['image'], 'RGB')[::STRIDE, ::STRIDE])
        source_depth_preview = color_depth(z, valid)
        mode_image, mode_z = {}, {}
        for mode in MODES:
            mode_z[mode], mode_image[mode] = render_points(*clouds[mode], pose, K, z.shape)
            mode_image[mode].save(output / f'{view["name"]}_{mode}.png')
        outlines = picture.copy()
        draw = ImageDraw.Draw(outlines)
        for i, region in enumerate(old['regions']):
            if region['frame_id'] != view['name']:
                continue
            rid = region['roi_id']
            polygon = [(x / STRIDE, y / STRIDE) for x, y in region['polygon_pixels']]
            draw.line([*polygon, polygon[0]], fill=COLORS[rid], width=2)
            roi_full = (load_image(checked(region['mask'])['path'], 'L') != 0)
            roi_full &= load_image(view['mask'], 'L') != 0
            if int(roi_full.sum()) != region['denominator_pixels']:
                raise ValueError(f'Frozen ROI/domain denominator mismatch: {rid}')
            roi = roi_full[::STRIDE, ::STRIDE]
            sample = roi & valid
            rows, cols = np.nonzero(sample)
            candidates = backproject(rows, cols, z[sample].astype(np.float64), pose, K)
            outside = ~np.all((candidates >= minbox) & (candidates <= maxbox), axis=1)
            comparison = {'region': rid, 'frame': view['name'],
                          'historical_full_resolution_denominator': int(roi_full.sum()),
                          'sampled_roi_pixels': int(roi.sum()), 'sampled_valid_prior_pixels': len(candidates),
                          'source_camera_z_scene_unit': quantiles(z[sample]),
                          'source_depth_samples_outside_historical_tsdf_bbox': int(outside.sum()), 'variants': {}}
            sfm_z, sfm_u, sfm_v = project(sfm_geometry[i], pose, K_full)
            sfm_cols, sfm_rows = np.rint(sfm_u).astype(int), np.rint(sfm_v).astype(int)
            if not (np.all(sfm_z > 0) and roi_full[sfm_rows, sfm_cols].all()):
                raise ValueError(f'Frozen SfM support does not reproject into source ROI: {rid}')
            good_sfm = full_valid[sfm_rows, sfm_cols]
            pred_z = z_full[sfm_rows[good_sfm], sfm_cols[good_sfm]]
            comparison['same_source_sfm_control'] = {
                'source_roi_sfm_points': len(sfm_z), 'with_valid_pgsr_depth': int(good_sfm.sum()),
                'predicted_minus_sfm_camera_z_scene_unit': quantiles(pred_z - sfm_z[good_sfm]),
                'absolute_camera_z_difference_scene_unit': quantiles(np.abs(pred_z - sfm_z[good_sfm])),
            }
            max_y, max_x = z.shape
            box = (max(0, cols.min() - 8), max(0, rows.min() - 8),
                   min(max_x, cols.max() + 9), min(max_y, rows.max() + 9))
            roi_panels = [('Source image', picture.crop(box)), ('PGSR source camera-z', source_depth_preview.crop(box))]
            for mode in MODES:
                hit = roi & np.isfinite(mode_z[mode])
                paired = sample & hit
                residual = mode_z[mode][paired] - z[paired]
                consistent = int((np.abs(residual) <= tol).sum())
                distances = trees[mode].query(candidates, workers=1)[0]
                comparison['variants'][mode] = {
                    'projection_hit_pixels': int(hit.sum()), 'no_projection_hit_pixels': int((roi & ~hit).sum()),
                    'paired_source_and_projection_pixels': int(paired.sum()),
                    'camera_z_residual_scene_unit': quantiles(residual),
                    'absolute_camera_z_residual_scene_unit': quantiles(np.abs(residual)),
                    'roi_pixels_with_projection_and_camera_z_agreement': consistent,
                    'projection_agreement_fraction_of_sampled_roi': consistent / int(roi.sum()),
                    'nearest_cloud_distance_to_source_prior_scene_unit': quantiles(distances),
                    'near_cloud_fraction_of_valid_prior': float(np.mean(distances <= tol)),
                }
                # Source RGB and the point projector share a pinhole and can be inspected side by side.
                roi_panels.append((f'Point projection: revisit {mode}', mode_image[mode].crop(box)))
            path = output / f'{rid}.jpg'
            publish_sheet(path, [roi_panels])
            comparison['figure'] = identity(path)
            report.append(comparison)
        sheets.append([(f'{view["name"]} source', outlines), ('PGSR source camera-z', source_depth_preview),
                       ('Point projection: revisit off', mode_image['off']), ('Point projection: revisit on', mode_image['on'])])
    comparison_path = output / 'fixed_geometry_comparison.jpg'
    publish_sheet(comparison_path, sheets)
    worst = {mode: min(report, key=lambda item: item['variants'][mode]['projection_agreement_fraction_of_sampled_roi'])['region']
             for mode in MODES}
    write_json(root / 'geometry' / 'report.json', {
        'schema': 'fly2twin-s20-geometry-ablation/v1', 'coordinate_unit': 'scene_unit',
        'scope': 'same-camera local PGSR-derived geometry; fixed existing plane depth and original SfM/PnP camera poses',
        'independent_3d_accuracy': 'UNKNOWN', 'metric_authority': 'UNKNOWN',
        'region_evaluation': 'Frozen historic regions with original denominators. At the fixed half-resolution grid, an unfilled point projector z-buffers a radius-1 cross. Agreement requires a projected hit and camera-z difference of at most the fixed tolerance. Nearest 3D point is reported separately.',
        'threshold_scene_unit': tol, 'threshold_authority': '2 × historical TSDF voxel, descriptive same-source tolerance',
        'prior_depth_display_scene_unit': list(DISPLAY_DEPTH),
        'geometry_bbox_policy': 'No spatial crop in either Fly2Twin arm. Historic bbox conflict is reported separately.',
        'same_source_sfm_control': 'Frozen camera/ROI sparse SfM support reprojected to source PNG. Model and SfM inherit the same training map and normalization, so discrepancies do not establish independent accuracy.',
        'windows': alignment['windows'], 'cumulative_growth': identity(root / 'geometry/windows.json'),
        'views': checked(alignment['input_identities']['views']), 'source_sfm_roi_points': source_control,
        'fixed_geometry_comparison': identity(comparison_path), 'worst_projection_agreement_roi': worst,
        'variants': {mode: {'report': identity(root / 'geometry' / mode / 'report.json'),
                            'point_count': arms[mode]['point_count'], 'initial': arms[mode]['initial'],
                            'cloud': arms[mode]['cloud'], 'revisit': arms[mode]['revisit']} for mode in MODES},
        'regions': report, 'wall_seconds': time.monotonic() - started,
    })
    print(f'Fixed anchor and ROI diagnostics saved, worst regions: {worst}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=('input', 'geometry'), required=True)
    args = parser.parse_args()
    views = read_json(args.root / 'input/views.json')
    if args.stage == 'input':
        export_depths(args.root, views)
        trajectory(views, args.root / 'input/trajectory.png')
    else:
        diagnose(args.root, views)
