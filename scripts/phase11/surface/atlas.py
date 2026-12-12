"""Repack the frozen Phase X atlas and upgrade exactly its 72 half-resolution plates."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from pxr import Usd, UsdGeom

from scripts.phase9.visual.input_data import digest
from scripts.phase10.display.layout import tile as old_tile
from scripts.phase10.display.layout import project
from scripts.phase10.display.package import build as build_usd


REPO = Path(__file__).resolve().parents[3]
SIZE = (8192, 4608)
WIDTH, HEIGHT = 640, 480


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def identity(path):
    return {"path": str(path.resolve()), "sha256": digest(path)}


def image(path):
    value = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if value is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(value, cv2.COLOR_BGR2RGB)


def checked(path, expected):
    record = identity(path)
    if record['sha256'] != expected:
        raise ValueError(f'Frozen asset hash mismatch: {path}')
    return record


def uv_to_xy(uv, size):
    return uv.astype(np.float64) * [size[0], -size[1]] + [0, size[1]]


def xy_to_uv(xy, size):
    return (xy / [size[0], -size[1]] + [0, 1]).astype(np.float32)


def new_tile(slot, width, height):
    return (slot % 12) * (WIDTH + 4) + 2, (slot // 12) * (HEIGHT + 4) + 2, width, height


def source_to_tile(source, tile):
    left, top, width, height = tile
    return (source + .5) * [width / WIDTH, height / HEIGHT] + [left, top]


def tile_to_source(xy, tile):
    left, top, width, height = tile
    return (xy - [left, top]) * [WIDTH / width, HEIGHT / height] - .5


def run(work, output, arm, operation, gs_root=None):
    protocol_path = REPO / 'study/phase11/protocol.json'
    protocol = read(protocol_path)
    baseline = read(REPO / 'study/phase11/baseline.json')
    out = output / arm / operation
    frozen = work / protocol['sources']['source_assignment']['path']
    layout_file = frozen.with_name('layout.npz')
    mesh_path = work / baseline['surface']['mesh']['path']
    survey = mesh_path.parent
    raw = survey.parent / 'input/rgbd_dataset_freiburg1_room'
    base = frozen.parent.parent / ('M-GS-new' if arm == 'H2' else arm)
    if arm == 'R0':
        base = frozen.parent.parent / 'M-GS-old'
    print(json.dumps({'operation': operation, 'arm': arm, 'layout': str(layout_file),
                      'base': str(base), 'raw': str(raw), 'gs_plates': str(gs_root),
                      'output': str(out)}), flush=True)
    if not out.is_relative_to(work / protocol['run'] / 'surface'):
        raise ValueError('Atlas output must be inside the current run surface directory')
    if operation == 'C-res' and not (output / arm / 'repack/manifest.json').is_file():
        raise ValueError('Run and verify the same-resolution repack before C-res')
    layout_meta = read(frozen)
    identities = {
        'protocol': identity(protocol_path),
        'layout_metadata': checked(frozen, protocol['sources']['source_assignment']['sha256']),
        'layout': checked(layout_file, baseline['surface']['layout']['sha256']),
        'geometry': checked(mesh_path, baseline['surface']['mesh']['sha256']),
        'survey': checked(survey / 'survey.npz', protocol['data']['survey_sha256']['survey.npz']),
        'texture': checked(base / 'appearance.png', read(base / 'package_receipt.json')['sha256']['appearance.png']),
    }
    with np.load(layout_file, allow_pickle=False) as record:
        layout = dict(record)
    with np.load(survey / 'survey.npz', allow_pickle=False) as record:
        poses, K, training = (record[key] for key in ('rgb_c2w', 'K', 'train'))
    with (survey / 'frames.csv').open(newline='') as stream:
        raw_rows = {int(r['frame_id']): r for r in csv.DictReader(stream)}
    selected = [r['frame'] for r in layout_meta['selected']]
    if not (len(selected) == len(set(selected)) == 102 and np.array_equal(selected, layout['selected'])
            and set(selected).issubset(set(training))):
        raise ValueError('Frozen source membership or ordering changed')
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if not np.array_equal(np.asarray(mesh.triangles), layout['faces']):
        raise ValueError('Frozen face order changed')
    points = np.asarray(mesh.vertices).astype('f4')
    old = image(base / 'appearance.png')
    old_size = tuple(old.shape[:2][::-1])
    if old_size != (4096, 4096):
        raise ValueError('Unexpected Phase X atlas dimensions')
    if arm in ('H2', 'R0') and operation == 'C-res':
        if gs_root is None:
            raise ValueError('Full resolution Gaussian source images are required')
        source_receipt = gs_root.parent / 'render_receipt.json'
        source_render = read(source_receipt)
        key = 'H2-50k' if arm == 'H2' else 'R0'
        if (source_render['asset_sha256'] != baseline['models'][key]['full_gaussian']['SHA256']
                or source_render['rasterize_mode'] != 'classic' or source_render['sh_degree'] != 3
                or source_render['layout_sha256'] != identities['layout_metadata']['sha256']
                or source_render['camera_sha256']['train'] != identities['survey']['sha256']
                or source_render['resolution'] != [WIDTH, HEIGHT] or not np.array_equal(source_render['K_opencv'], K)
                or source_render['frames']['train'] != selected):
            raise ValueError('Gaussian source render is from a different model, mode, layout or survey')
        identities['gs_source_render'] = identity(source_receipt)
        for frame in selected:
            item = source_render['outputs'][f'train_{frame:03d}']
            if (item['file'] != f'train/{frame:03d}_rgb.png'
                    or not np.array_equal(source_render['c2w']['train'][str(frame)], poses[frame])):
                raise ValueError(f'Gaussian source camera or file differs for training frame {frame}')

    atlas = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    old_xy = uv_to_xy(layout['uv'], old_size)
    expected_old = 0.
    max_roundtrip = 0.
    new_uv = np.zeros_like(layout['uv'])
    results = []
    for slot, frame in enumerate(selected):
        mask = layout['labels'] == slot
        prior_tile = old_tile(slot)
        old_l, old_t, old_w, old_h = prior_tile
        old_crop = old[old_t - 2:old_t + old_h + 2, old_l - 2:old_l + old_w + 2]
        src = tile_to_source(old_xy[mask], prior_tile)
        projected, z = project(points[layout['faces'][mask]], poses[frame].astype('f4'), K.astype('f4'))
        if len(src) == 0:
            raise ValueError(f'Frozen slot has no assigned faces: {slot}')
        checked_projection = float(np.max(np.abs(src - projected)))
        expected_old = max(expected_old, checked_projection)
        w, h = (WIDTH, HEIGHT) if operation == 'C-res' else (old_w, old_h)
        dst_tile = new_tile(slot, w, h)
        left, top, _, _ = dst_tile
        new_uv[mask] = xy_to_uv(source_to_tile(src, dst_tile), SIZE)
        roundtrip = float(np.max(np.abs(tile_to_source(uv_to_xy(new_uv[mask], SIZE), dst_tile) - src)))
        max_roundtrip = max(max_roundtrip, roundtrip)
        if np.any(z <= 0):
            raise ValueError(f'Behind-source vertices in slot {slot}')

        source = None
        box = np.s_[top - 2:top + h + 2, left - 2:left + w + 2]
        pixels = old_crop
        exact = None
        max_diff = None
        mean_diff = None
        if operation == 'C-res':
            path = raw / raw_rows[frame]['rgb'] if arm == 'M-RGB' else gs_root / f'{frame:03d}_rgb.png'
            source = (identity(path) if arm == 'M-RGB' else
                      checked(path, source_render['outputs'][f'train_{frame:03d}']['sha256']))
            full = image(path)
            if full.shape != (HEIGHT, WIDTH, 3):
                raise ValueError(f'Expected genuinely native 640x480 pixels: {path}')
            low = cv2.resize(full, (old_w, old_h), interpolation=cv2.INTER_AREA)
            old_core = old_crop[2:-2, 2:-2]
            delta = np.abs(low.astype(np.int16) - old_core)
            exact = int((delta == 0).all(axis=-1).sum())
            max_diff = int(delta.max())
            mean_diff = float(delta.mean())
            pixels = cv2.copyMakeBorder(full, 2, 2, 2, 2, cv2.BORDER_REPLICATE)
            if max_diff > (0 if arm == 'M-RGB' else 1):
                raise ValueError(f'Source readback mismatch for {arm} slot {slot}, maximum {max_diff} levels')
            if old_w == WIDTH:
                pixels = old_crop
        atlas[box] = pixels
        results.append({'slot': slot, 'frame': frame, 'faces': int(mask.sum()), 'old_rect': list(prior_tile),
                        'new_rect': list(dst_tile), 'source': source, 'triangles_source_max_error_px': roundtrip,
                        'old_to_camera_projection_max_error_px': checked_projection, 'old_equivalent_rgb_exact_px': exact,
                        'old_equivalent_rgb_max_channel_delta_u8': max_diff,
                        'old_equivalent_rgb_mean_channel_delta_u8': mean_diff})

    fallback = layout['labels'] < 0
    old_fallback = np.floor(old_xy[fallback, 0]).astype(int)
    start_y = 9 * (HEIGHT + 4) + 2
    idx = np.arange(fallback.sum())
    y, x = start_y + idx // SIZE[0], idx % SIZE[0]
    initial_colors = old[old_fallback[:, 1], old_fallback[:, 0]]
    atlas[y, x] = initial_colors
    new_uv[fallback] = xy_to_uv(np.column_stack([x + .5, y + .5]), SIZE)[:, None, :]
    fallback_xy = uv_to_xy(new_uv[fallback, 0], SIZE)
    new_fallback_pixels = np.floor(fallback_xy).astype(int)
    if not np.array_equal(atlas[new_fallback_pixels[:, 1], new_fallback_pixels[:, 0]], initial_colors):
        raise ValueError('Fallback colors changed on readback')
    tolerance = protocol['diagnostic']['repack_tolerance_source_px']
    if max_roundtrip > tolerance or expected_old > tolerance:
        raise ValueError(f'Source-coordinate check exceeded {tolerance}px: {max_roundtrip}, {expected_old}')

    out.mkdir(parents=True)
    layout['uv'] = new_uv
    layout_next = out / 'layout.npz'
    np.savez_compressed(layout_next, **layout)
    texture = out / 'atlas.png'
    if not cv2.imwrite(str(texture), cv2.cvtColor(atlas, cv2.COLOR_RGB2BGR)):
        raise IOError(texture)
    reloaded = image(texture)
    if not np.array_equal(atlas, reloaded):
        raise ValueError('Packed texture PNG did not round-trip losslessly')
    if operation == 'repack':
        for row in results:
            old_l, old_t, w, h = row['old_rect']
            left, top, _, _ = row['new_rect']
            if not np.array_equal(reloaded[top - 2:top + h + 2, left - 2:left + w + 2],
                                  old[old_t - 2:old_t + h + 2, old_l - 2:old_l + w + 2]):
                raise ValueError(f'Repack changed stored texels in slot {row["slot"]}')

    package = out / ('C-res-' + arm if operation == 'C-res' else 'repack-' + arm)
    build_usd(base, layout_next, texture, package)
    stage = Usd.Stage.Open(str(package / 'scene.usda'))
    surface = UsdGeom.Mesh.Get(stage, '/World/RealRoom/Surface')
    st = np.asarray(UsdGeom.PrimvarsAPI(surface).GetPrimvar('st').Get()).reshape(new_uv.shape)
    if not np.array_equal(st, new_uv) or not np.array_equal(np.asarray(surface.GetPointsAttr().Get()), points):
        raise ValueError('USD geometry/face-varying UV readback differs')
    old_hashes = read(base / 'package_receipt.json')['sha256']
    new_hashes = read(package / 'package_receipt.json')['sha256']
    for name, expected in old_hashes.items():
        if name not in ('survey_visual.usdc', 'appearance.png') and new_hashes[name] != expected:
            raise ValueError(f'Non-visual package asset changed: {name}')
    report = {'arm': arm, 'operation': operation, 'inputs': identities, 'texture': identity(texture),
              'layout': identity(layout_next), 'package': identity(package / 'package_receipt.json'),
              'scene': identity(package / 'scene.usda'), 'atlas_size': list(SIZE), 'fallback_faces': int(fallback.sum()),
              'max_camera_projection_error_px': expected_old, 'max_uv_source_roundtrip_error_px': max_roundtrip,
              'tolerance_px': tolerance, 'selected_unchanged': True, 'fallback_unchanged': True,
              'source_axes': 'camera integer pixel centers right/down, atlas Y down, USD V up; no warp or flips',
              'gutter_px': 2, 'gs_mode': 'classic' if arm != 'M-RGB' else None,
              'historical_full_slots_kept_byte_identical': operation == 'C-res',
              'per_slot': results}
    write(out / 'manifest.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'per_slot'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--arm', choices=['M-RGB', 'H2', 'R0'], required=True)
    parser.add_argument('--operation', choices=['repack', 'C-res'], required=True)
    parser.add_argument('--gs-root', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    run(args.work.resolve(), args.output.resolve(), args.arm, args.operation, args.gs_root)
