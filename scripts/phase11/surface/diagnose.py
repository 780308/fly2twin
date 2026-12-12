"""Compare frozen TUM views across full SH3, a CPU reference surface and native Isaac."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont
import torch
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from scripts.phase9.visual.input_data import backproject
from scripts.phase9.t3.render_holdouts import ExtraHoldout
from scripts.phase10.film.geometry import camera_from_hydra
from scripts.phase10.film.score_dev import compare, mean, score
from scripts.phase10.training.inputs import PROTOCOL as EXTRA_PROTOCOL
from scripts.phase11.surface.atlas import REPO, checked, identity, image, read, uv_to_xy, write
from scripts.phase9.visual.input_data import Survey


REGIONS = {'ordinary': (79, 140, 111), 'source_switch': (255, 201, 45),
           'occlusion': (248, 95, 47), 'unassigned': (175, 111, 250), 'no_tsdf': (55, 169, 241)}
DISPLAY = {'photo': '原始照片', 'H2-direct': 'H2 完整高斯', 'R0-direct': 'R0 完整高斯',
           'H2-surface': 'H2 表面 C0', 'H2-native': 'H2 原生 C0',
           'M-RGB-surface': 'RGB 表面 C0', 'M-RGB-native': 'RGB 原生 C0',
           'H2-C-res': 'H2 表面 C-res', 'M-RGB-C-res': 'RGB 表面 C-res',
           'H2-C-color': 'H2 表面 C-color', 'M-RGB-C-color': 'RGB 表面 C-color',
           'H2-C-source': 'H2 表面 C-source', 'M-RGB-C-source': 'RGB 表面 C-source',
           'R0-C-res': 'R0 表面 C-res', 'R0-surface': 'R0 表面 C0', 'R0-native': 'R0 原生 C0',
           'regions': '固定表面区域', 'H2-error': 'H2 C0 表面 RGB 误差'}
SRGB = np.arange(256, dtype='f4') / 255
LINEAR = np.where(SRGB <= .04045, SRGB / 12.92, ((SRGB + .055) / 1.055) ** 2.4)
METHOD = ('Metric TSDF two-sided first ray hit in [0.015, 30] m optical z; integer camera pixel centres; '
          'hit barycentrics yield perspective-correct face-varying USD UV. Linear-light bilinear level-0 '
          'sRGB texture lookup returned as 8-bit sRGB; no mips, lighting, tone mapping or antialiasing. '
          'TSDF fallback retained; explicitly black background; all pixels counted for main RGB scores.')


def font(size):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', size)


def encode(linear):
    return np.rint(np.clip(np.where(linear <= .0031308, 12.92 * linear,
                                   1.055 * linear ** (1 / 2.4) - .055), 0, 1) * 255).astype('u1')


def bilinear_srgb(atlas, uv):
    h, w = atlas.shape[:2]
    pixels = uv_to_xy(uv, (w, h)) - .5
    pixels = np.clip(pixels, [0, 0], [w - 1, h - 1])
    integer = np.floor(pixels).astype(np.int32)
    x, y = integer.T
    xx = np.minimum(x + 1, w - 1)
    yy = np.minimum(y + 1, h - 1)
    u, v = (pixels - integer).astype(np.float32).T[:, :, None]
    result = ((1 - u) * (1 - v) * LINEAR[atlas[y, x]] + u * (1 - v) * LINEAR[atlas[y, xx]]
              + (1 - u) * v * LINEAR[atlas[yy, x]] + u * v * LINEAR[atlas[yy, xx]])
    return encode(result)


def fixed_regions(depth, hit, labels):
    shape = hit.shape
    occlusion = np.zeros(shape, dtype=bool)
    switch = np.zeros(shape, dtype=bool)
    for first, second in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        shared = hit[first] & hit[second]
        jump = np.zeros(shared.shape, dtype=bool)
        jump[shared] = np.abs(depth[first][shared] - depth[second][shared]) >= .05
        edge = (hit[first] != hit[second]) | jump
        seam = shared & ~jump & (labels[first] >= 0) & (labels[second] >= 0) & (labels[first] != labels[second])
        occlusion[first] |= edge
        occlusion[second] |= edge
        switch[first] |= seam
        switch[second] |= seam
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    value = np.zeros(shape, dtype='u1')
    value[cv2.dilate(switch.astype('u1'), kernel) > 0] = 1
    value[cv2.dilate(occlusion.astype('u1'), kernel) > 0] = 2
    value[hit & (labels < 0)] = 3
    value[~hit] = 4
    return value


class Surface:
    def __init__(self, mesh_path, layout_path):
        mesh = o3d.io.read_triangle_mesh(str(mesh_path))
        with np.load(layout_path, allow_pickle=False) as arrays:
            self.layout = dict(arrays)
        if not np.array_equal(np.asarray(mesh.triangles), self.layout['faces']):
            raise ValueError('Face order differs from frozen layout')
        self.scene = o3d.t.geometry.RaycastingScene(nthreads=2)
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    def view(self, pose, K, width, height):
        directions = backproject(width, height, K) @ pose[:3, :3].T
        rays = np.empty((height, width, 6), dtype='f4')
        rays[..., :3] = pose[:3, 3]
        rays[..., 3:] = directions
        solved = self.scene.cast_rays(o3d.core.Tensor(rays), nthreads=2)
        depth = solved['t_hit'].numpy()
        hit = (depth >= .015) & (depth <= 30.)
        faces = solved['primitive_ids'].numpy()[hit]
        weights = solved['primitive_uvs'].numpy()[hit]
        weights = np.column_stack([1 - weights.sum(axis=-1), weights]).astype(np.float32)
        labels = np.full(hit.shape, -2, dtype='i2')
        labels[hit] = self.layout['labels'][faces]
        return {'hit': hit, 'depth': depth, 'faces': faces, 'weights': weights, 'labels': labels,
                'regions': fixed_regions(depth, hit, labels)}

    @staticmethod
    def render(view, uv, texture):
        sampled_uv = np.einsum('ij,ijk->ik', view['weights'], uv[view['faces']])
        output = np.zeros((*view['hit'].shape, 3), dtype='u1')
        output[view['hit']] = bilinear_srgb(texture, sampled_uv)
        return output


def registered_surveys(primary_path, frozen):
    base = REPO / 'study/phase9/2026-12-11/P0_tum_3dgs/configs/protocol.json'
    primary = Survey(primary_path, read(base))
    extra = ExtraHoldout(primary, frozen, EXTRA_PROTOCOL)
    return {'legacy': primary, 'extra': extra}


def row_metrics(ref, pred, mask):
    a, b = ref[mask], pred[mask]
    n = int(len(a))
    if not n:
        return {'pixels': 0, 'rgb_mae_u8': None, 'rgb_rmse_u8': None}
    diff = a.astype(np.float32) - b.astype(np.float32)
    return {'pixels': n, 'rgb_mae_u8': float(np.abs(diff).mean(dtype=np.float64)),
            'rgb_rmse_u8': float(np.sqrt((diff ** 2).mean(dtype=np.float64)))}


def robust_detail(ref, pred, mask):
    # Apply a shared one-pixel detail operator to both image grids before masking.
    def filtered(im):
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return gray - cv2.GaussianBlur(gray, (0, 0), 1.0)
    return float(np.abs(filtered(ref) - filtered(pred))[mask].mean(dtype=np.float64)) if mask.any() else None


def quantiles(values):
    return [float(x) for x in np.quantile(values, [.5, .9])] if len(values) else None


def csv_write(path, rows):
    with path.open('w', newline='') as handle:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def paired_rows(rows, candidate_baselines):
    lookup = {(row['arm'], row['label'], row['region']): row for row in rows}
    controls = {f'H2-{tag}': f'R0-{tag}' for tag in ('direct', 'surface', 'native', 'C-res', 'C-source')}
    arms = {row['arm'] for row in rows}
    pairs = list(candidate_baselines.items()) + [(arm, base) for arm, base in controls.items() if {arm, base} <= arms]
    for name, base in pairs:
        for row in rows:
            if row['arm'] != name:
                continue
            original = lookup[(base, row['label'], row['region'])]
            yield {'candidate': name, 'baseline': base, 'label': row['label'], 'region': row['region'],
                   'pixels': row['pixels'], 'psnr_gain_db': float(row['psnr_db']) - float(original['psnr_db']),
                   'lpips_delta': float(row['lpips_alex']) - float(original['lpips_alex']),
                   'lpips_relative_improvement': 1 - float(row['lpips_alex']) / float(original['lpips_alex'])}


def board(path, images, names, bounds):
    width, height = 248, 186
    group = Image.new('RGB', (width * len(names), (height + 34) * len(bounds)), '#101820')
    draw = ImageDraw.Draw(group)
    for row, (desc, xyxy) in enumerate(bounds):
        y = (height + 34) * row
        for idx, name in enumerate(names):
            im = Image.fromarray(images[name]).crop(xyxy)
            scale = min(width / im.width, height / im.height)
            interpolation = Image.Resampling.NEAREST if name == 'regions' else Image.Resampling.LANCZOS
            im = im.resize((round(im.width * scale), round(im.height * scale)), interpolation)
            title = DISPLAY.get(name, name) if row == 0 else desc if idx == 0 else ''
            draw.text((idx * width + 9, y + 4), title, fill='#eef4f6', font=font(17))
            group.paste(im, (idx * width + (width - im.width) // 2, y + 30))
    group.save(path, quality=92, method=6)


def film_examples(formal, surface, rgb_uv, rgb_texture, protocol, out):
    ticks = protocol['diagnostic']['movie_ticks']
    takes = {name: formal / 'takes' / name for name in ('M-RGB', 'M-GS-new', 'M-GS-old')}
    ledger = {}
    for name, take in takes.items():
        with (take / 'native_frames.jsonl').open() as stream:
            rows = [json.loads(line) for line in stream]
        ledger[name] = {row['tick']: row['render'] for row in rows if row['tick'] in ticks}
    total, rows = {}, []
    for tick in ticks:
        main = ledger['M-RGB'][tick]
        pose, K = camera_from_hydra(main['hydra_view_matrix'], main['hydra_projection_matrix'], 1920, 1080)
        images = {}
        paths = {}
        for name, take in takes.items():
            rec = ledger[name][tick]
            if (rec['hydra_view_matrix'] != main['hydra_view_matrix']
                    or rec['hydra_projection_matrix'] != main['hydra_projection_matrix']):
                raise ValueError(f'Tick {tick} camera differs for {name}')
            path = take / rec['file']
            paths[name] = checked(path, rec['sha256'])
            images[name] = image(path)
            if images[name].shape != (1080, 1920, 3):
                raise ValueError(f'Tick image resolution differs: {path}')
        view = surface.view(pose, K, 1920, 1080)
        images['RGB 表面无机器人'] = surface.render(view, rgb_uv, rgb_texture)
        images['regions'] = np.array(list(REGIONS.values()), dtype='u1')[view['regions']]
        total[str(tick)] = {'inputs': paths, 'K': K.tolist(), 'c2w': pose.tolist(),
                            'native_robot': 'present', 'reference_robot': 'absent',
                            'surface_hit_fraction': float(view['hit'].mean()),
                            'unassigned_screen_fraction': float((view['regions'] == 3).mean())}
        rows.append((str(tick), images))
    order = ('M-RGB', 'M-GS-new', 'M-GS-old', 'RGB 表面无机器人', 'regions')
    for label, ims in rows:
        board(out / f'tick_{label}.webp', ims, order, [(label, [0, 0, 1920, 1080])])
    return total


def run(work, root, evidence, c_res, include_film=False):
    wall = perf_counter()
    protocol_path = REPO / 'study/phase11/protocol.json'
    protocol = read(protocol_path)
    baseline = read(REPO / 'study/phase11/baseline.json')
    if not root.is_relative_to(work / protocol['run'] / 'surface'):
        raise ValueError('Run output must stay under the Phase XI surface directory')
    if not evidence.is_relative_to(REPO / 'study/phase11/evidence/surface'):
        raise ValueError('Tracked evidence must stay under study/phase11/evidence/surface')
    plan_path = work / protocol['sources']['dev_cameras']['path']
    plan_id = checked(plan_path, protocol['sources']['dev_cameras']['sha256'])
    formal = plan_path.parent
    phase10 = formal.parents[1]
    plan = read(plan_path)
    labels = protocol['data']['native_dev_labels']
    views = {row['label']: row for row in plan['frames'] if row['label'] in labels}
    if list(views) != labels or plan['resolution'] != [640, 480]:
        raise ValueError('Development camera roster or resolution changed')
    mesh = work / baseline['surface']['mesh']['path']
    layout_path = work / baseline['surface']['layout']['path']
    geometry = checked(mesh, baseline['surface']['mesh']['sha256'])
    layout_id = checked(layout_path, baseline['surface']['layout']['sha256'])
    raw = mesh.parents[1] / 'input/rgbd_dataset_freiburg1_room'
    print(json.dumps({'protocol': str(protocol_path), 'plan': str(plan_path), 'mesh': str(mesh),
                      'layout': str(layout_path), 'raw': str(raw), 'output': str(root),
                      'evidence': str(evidence), 'c_res': [str(p) for p in c_res]}), flush=True)
    root.mkdir(parents=True)
    evidence.mkdir(parents=True, exist_ok=True)
    s = Surface(mesh, layout_path)
    textures, uvs, textures_ids, uvs_ids, scene_ids = {}, {}, {}, {}, {}
    direct, direct_receipts, native, native_receipts = {}, {}, {}, {}
    model_names = {'H2': 'H2-50k', 'R0': 'R0'}
    old_render_roots = {'H2': phase10 / 'training/verification/050000/ply_dev',
                        'R0': phase10 / 'training/references/R0'}
    for group, phase10_name in [('M-RGB', 'M-RGB'), ('H2', 'M-GS-new'), ('R0', 'M-GS-old')]:
        package = phase10 / 'display' / phase10_name
        arm = f'{group}-surface'
        textures[arm] = image(package / 'appearance.png')
        textures_ids[arm] = checked(package / 'appearance.png', baseline['native_arms'][phase10_name]['texture']['sha256'])
        uvs[arm] = s.layout['uv']
        uvs_ids[arm] = layout_id
        scene_ids[arm] = identity(package / 'survey_visual.usdc')
        take = formal / 'takes' / phase10_name
        native[f'{group}-native'] = take
        receipt = read(take / 'development_capture.json')
        if receipt['dev_plan_sha256'] != plan_id['sha256']:
            raise ValueError(f'Native dev plan differs: {take}')
        native_receipts[f'{group}-native'] = {item['label']: item for item in receipt['frames']}
        if group in old_render_roots:
            old_render = old_render_roots[group]
            receipt = read(old_render / 'render_receipt.json')
            model_sha = baseline['models'][model_names[group]]['full_gaussian']['SHA256']
            if receipt['reopened_sha256']['gaussians.ply'] != model_sha or receipt['resolution'] != [640, 480]:
                raise ValueError(f'Wrong direct Gaussian cache: {old_render}')
            direct[f'{group}-direct'] = old_render
            direct_receipts[f'{group}-direct'] = receipt

    candidate_baselines = {}
    new_labels = None
    witness_receipts = []
    for manifest in c_res:
        candidate = read(manifest)
        arm = f"{candidate['arm']}-{candidate['operation']}"
        candidate_baselines[arm] = f"{candidate['arm']}-surface"
        tex_file = Path(candidate['texture']['path'])
        textures_ids[arm] = checked(tex_file, candidate['texture']['sha256'])
        textures[arm] = image(tex_file)
        uv_file = Path(candidate['layout']['path'])
        uvs_ids[arm] = checked(uv_file, candidate['layout']['sha256'])
        with np.load(uv_file) as arrays:
            if any(not np.array_equal(arrays[key], s.layout[key]) for key in ('faces', 'selected', 'supported')):
                raise ValueError(f'Diagnostic geometry, source roster or support changed for {arm}')
            if candidate['operation'] == 'C-source':
                if not np.array_equal(arrays['labels'] >= 0, s.layout['labels'] >= 0):
                    raise ValueError(f'C-source changed coverage for {arm}')
                if new_labels is not None and not np.array_equal(arrays['labels'], new_labels):
                    raise ValueError(f'C-source did not share the selected mapping for {arm}')
                new_labels = arrays['labels']
            elif not np.array_equal(arrays['labels'], s.layout['labels']):
                raise ValueError(f'Diagnostic labels changed for {arm}')
            uvs[arm] = arrays['uv']
        scene_ids[arm] = identity(Path(candidate['scene']['path']).parent / 'survey_visual.usdc')
        slots = candidate.get('per_slot', [])
        census = {k: v for k, v in candidate.items() if k != 'per_slot'}
        if slots:
            census['representative_slots'] = [slots[index] for index in (0, 29, 30, 72, 101)]
        if candidate['operation'] == 'C-res':
            census['old_equivalent_exact_pixels_total'] = sum(row['old_equivalent_rgb_exact_px'] for row in slots)
            census['old_equivalent_max_channel_delta_u8'] = max(row['old_equivalent_rgb_max_channel_delta_u8'] for row in slots)
        witness_receipts.append({'manifest': identity(manifest), **census})

    first_extra = next(label for label in labels if label.startswith('extra'))
    surveys = registered_surveys(mesh.parent, (work / views[first_extra]['pose_file']).parent)
    torch.set_num_threads(2)
    metric = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).eval().cpu()
    coverage, regions, main, manifests = [], [], [], []
    for label, frame in views.items():
        pose, K = np.array(frame['pose_camera_to_world_optical']), np.array(frame['intrinsic'])
        pose_id = checked(Path(frame['pose_file']), frame['pose_file_sha256'])
        survey = surveys[frame['split']]
        if not np.array_equal(pose, survey.rgb_poses[frame['frame']]) or not np.array_equal(K, survey.K):
            raise ValueError(f'Fixed camera does not match survey for {label}')
        view = s.view(pose, K, 640, 480)
        photo = raw / frame['rgb']
        images = {'photo': image(photo)}
        if images['photo'].shape != (480, 640, 3):
            raise ValueError(f'Invalid input dimensions: {photo}')
        inputs = {'photo': identity(photo)}
        hit = view['hit']
        labels_img = view['labels']
        measured, measured_mask = survey.registered_depth(frame['frame'], 640, 480)
        surface_common = measured_mask & hit
        available = np.count_nonzero(measured_mask)
        support = np.zeros(hit.shape, dtype=bool)
        support[hit] = s.layout['supported'][view['faces']]
        base_cover = {'label': label, 'pixels': int(hit.size), 'tsdf_hit_px': int(hit.sum()),
                      'tsdf_no_hit_px': int((~hit).sum()), 'tsdf_supported_px': int(support.sum()),
                      'assigned_px': int((labels_img >= 0).sum()), 'old_half_res_px': int((labels_img >= 30).sum()),
                      'unassigned_px': int((view['regions'] == 3).sum()), 'registered_sensor_px': int(available),
                      'sensor_no_tsdf_px': int((measured_mask & ~hit).sum()),
                      'surface_depth_P50_P90_m': quantiles(np.abs(measured[surface_common] - view['depth'][surface_common]))}
        changed_source = None
        if new_labels is not None:
            candidate_label_img = np.full(labels_img.shape, -2, dtype=labels_img.dtype)
            candidate_label_img[hit] = new_labels[view['faces']]
            changed_source = (candidate_label_img != labels_img)
            base_cover['C-source_changed_source_px'] = int(changed_source.sum())
        for arm, texture in textures.items():
            pred = s.render(view, uvs[arm], texture)
            images[arm] = pred
            inputs[arm] = {'texture': textures_ids[arm], 'layout': uvs_ids[arm], 'mesh': geometry,
                           'surface_usd': scene_ids[arm]}
        for arm, base in direct.items():
            rec = direct_receipts[arm]
            if (rec['camera_sha256'][frame['split']] != pose_id['sha256'] or
                    np.max(np.abs(np.array(rec['K_opencv']) - K)) > 1e-8 or frame['frame'] not in rec['frames'][frame['split']]):
                raise ValueError(f'Gaussian cache camera mismatch for {arm} {label}')
            path = base / frame['split'] / f"{frame['frame']:03d}.npz"
            inputs[arm] = {'cache': identity(path), 'model_sha256': rec['reopened_sha256']['gaussians.ply'],
                           'cache_receipt': identity(base / 'render_receipt.json'), 'mode': 'classic SH3'}
            with np.load(path) as arrays:
                images[arm] = np.rint(np.clip(arrays['rgb'], 0, 1) * 255).astype('u1')
                valid = (arrays['depth'] > 0) & (arrays['alpha'] >= .6) & measured_mask
                common = valid & surface_common
                base_cover.update({f'{arm}_alpha_ge60_px': int((arrays['alpha'] >= .6).sum()),
                                   f'{arm}_valid_sensor_px': int(valid.sum()),
                                   f'{arm}_common_surface_sensor_px': int(common.sum()),
                                   f'{arm}_common_depth_P50_P90_m': quantiles(np.abs(arrays['depth'][common] - measured[common])),
                                   f'{arm}_surface_common_depth_P50_P90_m': quantiles(np.abs(view['depth'][common] - measured[common]))})
        for arm, take in native.items():
            rec = native_receipts[arm][label]
            pose_native, K_native = camera_from_hydra(rec['hydra_view_matrix'], rec['hydra_projection_matrix'], 640, 480)
            if not rec['robot_hidden'] or np.max(np.abs(pose_native - pose)) > 1e-5 or np.max(np.abs(K_native - K)) > 1e-3:
                raise ValueError(f'Native camera mismatch for {arm} {label}')
            image_path = take / rec['file']
            surface_arm = arm.replace('-native', '-surface')
            inputs[arm] = {'image': checked(image_path, rec['sha256']), 'K': K_native.tolist(),
                           'c2w': pose_native.tolist(), 'texture': textures_ids[surface_arm],
                           'layout': layout_id, 'mesh': geometry, 'surface_usd': scene_ids[surface_arm]}
            images[arm] = image(image_path)
        coverage.append(base_cover)
        rois = [(['full', [0, 0, 640, 480]]), (['center', plan['common_center_native_xyxy']])]
        rois.extend((item['label'], [v * plan['roi_scale'] for v in item['xyxy']]) for item in frame['diagnostic_roi'])
        ref = images['photo']
        for arm, pred in images.items():
            if arm == 'photo':
                continue
            if pred.shape != ref.shape:
                raise ValueError(f'Image dimensions mismatch for {arm} {label}')
            for region, (x0, y0, x1, y1) in rois:
                crop = np.s_[y0:y1, x0:x1]
                main.append({'arm': arm, 'label': label, 'region': region, 'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1,
                             **score(metric, ref[crop], pred[crop])})
            masks = {key: view['regions'] == i for i, key in enumerate(REGIONS)}
            masks.update({'old_half_resolution': labels_img >= 30,
                          'old_full_resolution': (labels_img >= 0) & (labels_img < 30),
                          'no_tsdf_with_measured_depth': ~hit & measured_mask})
            if changed_source is not None:
                masks['C-source_changed_source'] = changed_source
            for region, mask in masks.items():
                regions.append({'arm': arm, 'label': label, 'region': region,
                                **row_metrics(ref, pred, mask), 'detail_mae_u8': robust_detail(ref, pred, mask)})
            if arm in textures:
                path = root / label / f'{arm}.png'
                path.parent.mkdir(exist_ok=True)
                Image.fromarray(pred).save(path)
                inputs[arm]['render'] = identity(path)
        np.savez_compressed(root / label / 'regions.npz', labels=labels_img, regions=view['regions'],
                            tsdf_z_m=view['depth'], registered_z_m=measured, registered_valid=measured_mask,
                            tsdf_hit=hit, tsdf_supported=support)
        if label in protocol['diagnostic']['default_views']:
            full = rois[0]
            named = rois[2:]
            images['regions'] = np.array(list(REGIONS.values()), dtype='u1')[view['regions']]
            error = np.abs(ref.astype(np.int16) - images['H2-surface'].astype(np.int16)).mean(axis=-1)
            images['H2-error'] = cv2.applyColorMap(np.clip(error * 3, 0, 255).astype('u1'), cv2.COLORMAP_INFERNO)[..., ::-1]
            board(evidence / f'{label}_D1.webp', images,
                  ['photo', 'H2-direct', 'H2-surface', 'H2-native', 'M-RGB-surface', 'M-RGB-native', 'regions', 'H2-error'], [full, *named])
            if c_res:
                order = ['photo', 'H2-surface', 'H2-C-res', 'M-RGB-surface', 'M-RGB-C-res', 'regions']
                board(evidence / f'{label}_C-res.webp', images, [name for name in order if name in images], [full, *named])
            if 'H2-C-color' in images:
                order = ['photo', 'H2-surface', 'H2-C-color', 'M-RGB-surface', 'M-RGB-C-color', 'regions']
                board(evidence / f'{label}_C-color.webp', images, [name for name in order if name in images], [full, *named])
            if 'H2-C-source' in images:
                order = ['photo', 'H2-surface', 'H2-C-source', 'M-RGB-surface', 'M-RGB-C-source', 'regions']
                board(evidence / f'{label}_C-source.webp', images, [name for name in order if name in images], [full, *named])
        manifests.append({'label': label, 'split': frame['split'], 'width': 640, 'height': 480,
                          'pose': pose_id, 'K': K.tolist(), 'c2w': pose.tolist(),
                          'score_domain': 'unchanged RGB, entire 307200-pixel grid or exact historical ROI',
                          'arms': inputs, 'regions': identity(root / label / 'regions.npz')})
        print(f'Compared {label}', flush=True)
    csv_write(evidence / 'per_view.csv', main)
    csv_write(evidence / 'per_view_pairs.csv', list(paired_rows(main, candidate_baselines)))
    csv_write(evidence / 'per_view_region.csv', regions)
    csv_write(evidence / 'per_view_coverage.csv', coverage)
    averages = {}
    for arm in sorted({r['arm'] for r in main}):
        rows = [r for r in main if r['arm'] == arm]
        full = [r for r in rows if r['region'] == 'full']
        tail_key = 'M-GS-new' if arm.startswith('H2') else 'M-GS-old' if arm.startswith('R0') else 'M-RGB'
        tail = protocol['diagnostic']['native_worst4_by_baseline'][tail_key]
        averages[arm] = {'full': mean(full), 'center': mean([r for r in rows if r['region'] == 'center']),
                         'named_roi': mean([r for r in rows if r['region'] not in ('full', 'center')]),
                         'fixed_native_tail': mean([r for r in full if r['label'] in tail]), 'tail_labels': tail}
    pairs = {}
    for arm, baseline_name in candidate_baselines.items():
        pairs[arm] = {region: compare(averages[baseline_name][region], averages[arm][region])
                      for region in ('full', 'center', 'named_roi', 'fixed_native_tail')}
    regional = {}
    for arm in sorted({r['arm'] for r in regions}):
        regional[arm] = {}
        for name in dict.fromkeys(r['region'] for r in regions):
            usable = [r for r in regions if r['arm'] == arm and r['region'] == name and r['pixels']]
            if usable:
                regional[arm][name] = {'views': len(usable), 'pixels': sum(r['pixels'] for r in usable),
                                       **{key: float(np.mean([r[key] for r in usable]))
                                          for key in ('rgb_mae_u8', 'rgb_rmse_u8', 'detail_mae_u8')}}
    detail = 'Mean absolute one-pixel Gaussian high-pass residual to reference photo luma in encoded 8-bit levels.'
    mask_rule = ('Candidate-independent C0 region priority: no hit, unassigned hit, two-pixel dilation of a TSDF '
                 'silhouette or adjacent hit depth jump >=0.05 m, then two-pixel dilation of adjacent assigned '
                 'pixel source switch on continuous depth, then ordinary. Resolution groups overlap these regions.')
    film = film_examples(formal, s, uvs['M-RGB-surface'], textures['M-RGB-surface'], protocol, evidence) if include_film else {}
    write(evidence / 'summary.json', {'protocol': identity(protocol_path), 'plan': plan_id, 'geometry': geometry,
                                      'layout': layout_id, 'method': METHOD, 'mask_rule': mask_rule,
                                      'region_palette_rgb': REGIONS, 'detail': detail, 'means': averages, 'pairs': pairs,
                                      'regional_equal_view_means': regional, 'n_views': len(views),
                                      'native_historical_diagnostic_ticks': film, 'seconds': perf_counter() - wall})
    write(evidence / 'conversion_receipts.json', {'candidates': witness_receipts})
    write(root / 'images.json', {'plan': plan_id, 'geometry': geometry, 'method': METHOD,
                                  'candidates': [identity(p) for p in c_res], 'frames': manifests})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, action='append', default=[])
    parser.add_argument('--film', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    run(args.work.resolve(), args.output.resolve(), args.evidence.resolve(), args.candidate, args.film)
