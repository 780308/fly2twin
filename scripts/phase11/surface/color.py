"""Screen conservative per-source color gains on registered training overlap only."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import open3d as o3d
from scipy.optimize import lsq_linear

from scripts.phase9.visual.input_data import Survey
from scripts.phase10.delivery.seams import samples as seam_samples
from scripts.phase10.display.layout import project, tile
from scripts.phase10.display.package import build as build_usd
from scripts.phase11.surface.atlas import REPO, checked, identity, image, read, source_to_tile, write, xy_to_uv
from scripts.phase11.surface.diagnose import LINEAR, Surface, bilinear_srgb, encode


N_SAMPLES = 18000
MAX_LOG_GAIN = np.log(1.15)


def sample_positions(vertices, faces, layout):
    rng = np.random.default_rng(42)
    area = layout['area_m2'] * (layout['labels'] >= 0)
    ids = rng.choice(len(faces), N_SAMPLES, replace=False, p=area / area.sum())
    triangles = vertices[faces[ids]]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
    return triangles.mean(axis=1), normals


def observe(survey, surface, points, normals, selected, textures):
    views = len(selected)
    sampled = {arm: np.full((views, len(points), 3), np.nan, dtype='f4') for arm in textures}
    count = []
    K = survey.K.astype('f4')
    for slot, frame in enumerate(selected):
        if frame not in survey.train_set:
            raise ValueError(f'Color fit cannot use non-training frame {frame}')
        pose = survey.rgb_poses[frame].astype('f4')
        p, z = project(points, pose, K)
        angle = pose[:3, 3] - points
        cos = np.abs((normals * angle).sum(axis=-1)) / np.maximum(np.linalg.norm(angle, axis=-1), 1e-12)
        in_view = np.flatnonzero((p[:, 0] >= 4) & (p[:, 0] < 636) & (p[:, 1] >= 4) & (p[:, 1] < 476)
                                & (z >= .5) & (z <= 6.) & (cos >= .45))
        xy = np.rint(p[in_view]).astype(int)
        x, y = xy.T
        sensor, valid = survey.registered_depth(frame, 640, 480)
        room = surface.view(pose, K, 640, 480)['depth']
        measured = sensor[y, x]
        neighborhoods = np.stack([sensor[y, x-1], sensor[y, x+1], sensor[y-1, x], sensor[y+1, x]], axis=-1)
        stable = (np.abs(neighborhoods - measured[:, None]) <= .035).all(axis=-1)
        good = valid[y, x] & stable & (np.abs(measured - z[in_view]) <= .04) & (np.abs(room[y, x] - z[in_view]) <= .025)
        visible = in_view[good]
        old_xy = source_to_tile(p[visible], tile(slot))
        uv = xy_to_uv(old_xy, (4096, 4096))
        for name, texture in textures.items():
            pixels = bilinear_srgb(texture, uv)
            good_color = ((pixels >= 16) & (pixels <= 240)).all(axis=-1)
            sampled[name][slot, visible[good_color]] = np.log(LINEAR[pixels[good_color]])
        count.append(int(len(visible)))
    return sampled, count


def fit_gains(log_rgb):
    # Hold out mesh samples by fixed index. Both partitions contain only training cameras.
    fit = np.arange(log_rgb.shape[1]) % 5 != 0
    visible = np.isfinite(log_rgb[..., 0])
    cameras = log_rgb.shape[0]
    equations, observations, weights, pairs = [], [], [], []
    for left in range(cameras):
        for right in range(left + 1, cameras):
            shared = visible[left] & visible[right]
            training = shared & fit
            n = int(training.sum())
            if n < 75:
                continue
            delta = np.median(log_rgb[right, training] - log_rgb[left, training], axis=0)
            equation = np.zeros(cameras)
            equation[left], equation[right] = 1., -1.
            equations.append(equation)
            observations.append(delta)
            weights.append(np.sqrt(min(n, 800) / 200))
            pairs.append((left, right, shared & ~fit, n))
    if not equations:
        raise ValueError('No reliable training overlap remains after visibility filtering')
    matrix = np.asarray(equations) * np.asarray(weights)[:, None]
    target = np.asarray(observations) * np.asarray(weights)[:, None]
    # A weak identity prior fixes gauge and avoids changing sources with little support.
    matrix = np.vstack([matrix, np.eye(cameras)])
    target = np.vstack([target, np.zeros((cameras, 3))])
    log_gains = np.stack([lsq_linear(matrix, channel, bounds=(-MAX_LOG_GAIN, MAX_LOG_GAIN)).x for channel in target.T], axis=-1)
    before, after = [], []
    for left, right, validation, _ in pairs:
        if validation.sum() >= 15:
            delta = log_rgb[left, validation] - log_rgb[right, validation]
            before.append(np.abs(delta).mean())
            after.append(np.abs(delta + log_gains[left] - log_gains[right]).mean())
    return np.exp(log_gains), {'pair_count': len(pairs), 'validation_pair_count': len(after),
                              'fit_observations_pair_total': sum(x[3] for x in pairs),
                              'held_training_point_log_mae_before': float(np.mean(before)) if before else None,
                              'held_training_point_log_mae_after': float(np.mean(after)) if after else None}


def seam_metrics(mesh, layout, old, new):
    faces, labels, uv = (layout[name] for name in ('faces', 'labels', 'uv'))
    points = np.asarray(mesh.vertices)
    normals = np.asarray(mesh.compute_triangle_normals().triangle_normals)
    u0 = faces.reshape(-1).astype(np.int64)
    u1 = np.roll(faces, -1, axis=1).reshape(-1)
    keys = np.minimum(u0, u1) * len(points) + np.maximum(u0, u1)
    idx = np.argsort(keys)
    start = np.flatnonzero(np.r_[True, np.diff(keys[idx]) != 0])
    start = start[np.diff(np.r_[start, len(idx)]) == 2]
    side = np.column_stack([idx[start], idx[start+1]])
    tri = side // 3
    chosen = labels[tri]
    agreed_normal = np.sum(normals[tri[:, 0]] * normals[tri[:, 1]], axis=1) >= np.cos(np.deg2rad(20))
    side = side[agreed_normal & (chosen >= 0).all(axis=1) & (chosen[:, 0] != chosen[:, 1])]
    length = np.linalg.norm(points[u0[side[:, 0]]] - points[u1[side[:, 0]]], axis=1)
    mid = (uv + np.roll(uv, -1, axis=1)).reshape(-1, 2)[side] * .5
    result = {'edges': len(side), 'length_m': float(length.sum())}
    for name, colors in [('before', old), ('after', new)]:
        delta = np.abs(seam_samples(colors, mid[:, 0]) - seam_samples(colors, mid[:, 1])).mean(axis=1)
        result[name] = {'length_weighted_mae_u8': float(np.average(delta, weights=length)),
                        'median_u8': float(np.median(delta)), 'p90_u8': float(np.quantile(delta, .9))}
    return result


def run(work, root):
    clock = perf_counter()
    protocol = read(REPO / 'study/phase11/protocol.json')
    baseline = read(REPO / 'study/phase11/baseline.json')
    if not root.is_relative_to(work / protocol['run'] / 'surface'):
        raise ValueError('Candidate output must stay under the new run surface directory')
    layout_path = work / baseline['surface']['layout']['path']
    geometry = work / baseline['surface']['mesh']['path']
    frozen = layout_path.parent.parent
    stages = {'M-RGB': frozen / 'M-RGB', 'H2': frozen / 'M-GS-new'}
    print({'geometry': str(geometry), 'layout': str(layout_path), 'source': str(frozen), 'output': str(root)}, flush=True)
    shared = {'layout': checked(layout_path, baseline['surface']['layout']['sha256']),
              'geometry': checked(geometry, baseline['surface']['mesh']['sha256']),
              'survey': checked(geometry.parent / 'survey.npz', protocol['data']['survey_sha256']['survey.npz'])}
    texture_ids = {arm: checked(path / 'appearance.png', read(path / 'package_receipt.json')['sha256']['appearance.png'])
                   for arm, path in stages.items()}
    base = REPO / 'study/phase9/2026-12-11/P0_tum_3dgs/configs/protocol.json'
    survey = Survey(geometry.parent, read(base))
    surface = Surface(geometry, layout_path)
    mesh = o3d.io.read_triangle_mesh(str(geometry))
    vertices = np.asarray(mesh.vertices).astype('f4')
    selected = surface.layout['selected']
    points, normals = sample_positions(vertices, surface.layout['faces'], surface.layout)
    textures = {name: image(Path(info['path'])) for name, info in texture_ids.items()}
    sampled, counts = observe(survey, surface, points, normals, selected, textures)
    for arm, log_rgb in sampled.items():
        print(f'Observed {arm} overlap across {len(selected)} training cameras', flush=True)
        gain, fit = fit_gains(log_rgb)
        old_atlas = textures[arm]
        new_atlas = old_atlas.copy()
        clips = []
        for slot, multiplier in enumerate(gain):
            left, top, w, h = tile(slot)
            box = np.s_[top - 2:top + h + 2, left - 2:left + w + 2]
            linear = LINEAR[old_atlas[box]] * multiplier
            new_atlas[box] = encode(linear)
            clips.append(int((linear > 1.).any(axis=-1).sum()))
        seam = seam_metrics(mesh, surface.layout, old_atlas, new_atlas)
        out = root / arm / 'C-color'
        out.mkdir(parents=True)
        atlas_path = out / 'atlas.png'
        if not cv2.imwrite(str(atlas_path), cv2.cvtColor(new_atlas, cv2.COLOR_RGB2BGR)):
            raise IOError(atlas_path)
        scene = out / f'C-color-{arm}'
        build_usd(stages[arm], layout_path, atlas_path, scene)
        keys = dict(shared, texture=texture_ids[arm])
        record = {'operation': 'C-color', 'arm': arm, 'inputs': keys, 'texture': identity(atlas_path),
                  'layout': shared['layout'], 'scene': identity(scene / 'scene.usda'),
                  'package': identity(scene / 'package_receipt.json'), 'atlas_size': [4096, 4096],
                  'per_slot': [{'frame': int(frame), 'slot': slot, 'visible_samples': counts[slot],
                                'linear_RGB_gain': gain[slot].tolist(), 'gain_clipped_source_px': clips[slot]}
                               for slot, frame in enumerate(selected)],
                  'fit': fit, 'seam': seam, 'seconds_since_start': perf_counter()-clock,
                  'method': 'Fixed 18k assigned area-weighted TSDF face centers, visibility checked against registered '
                            'training depth and TSDF first hit. Pairwise median log RGB ratios, weighted bounded '
                            'least squares and identity prior; per-source linear gain in [1/1.15,1.15]. Held '
                            'point subsets stay within training cameras. Each appearance source uses the same '
                            'fit rule on its own stored 4096 level-0 source tiles.'}
        write(out / 'manifest.json', record)
        print({'arm': arm, 'fit': fit, 'seam': seam, 'scene': str(scene)}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    run(args.work.resolve(), args.output.resolve())
