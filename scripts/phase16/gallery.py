"""Derive retrieval-only galleries from a reopened photo-textured scene and frozen A images."""

import argparse
from hashlib import sha256
from pathlib import Path
import re
import resource
import shutil
from time import perf_counter

from scripts.phase12.runtime import read, sha, write
from .gallery_sandbox import run_isolated


VARIANTS = ('V00', 'V10', 'V01', 'V11')
NEUTRAL_RGB8 = (124, 116, 104)
FRAME_NAME = re.compile(r'g\d{3}_h018')
K = [[420., 0., 319.5], [0., 420., 239.5], [0., 0., 1.]]
HEIGHT, WIDTH = 480, 640
NEAR_M, FAR_M = .05, 10.


def manifest_rows(manifest, expected_count):
    rows = manifest['frames']
    ids = [r['id'] for r in rows]
    if (manifest['total'] != expected_count or manifest['errors'] or len(ids) != expected_count
            or len(set(ids)) != len(ids) or not all(FRAME_NAME.fullmatch(key) for key in ids)
            or any(r['status'] not in ('PASS', 'EMPTY') for r in rows)
            or sum(r['status'] == 'EMPTY' for r in rows) != manifest['empty']):
        raise ValueError('Expected original A RGB/z manifest, with a complete set of gallery camera IDs')
    return {row['id']: row for row in rows}


def scene_names(manifest):
    names = set(manifest['model'])
    if (not {'scene.usda', 'survey_visual.usdc', 'appearance.png'} <= names
            or any(Path(name).name != name or Path(name).suffix not in {'.usda', '.usdc', '.png'} for name in names)):
        raise ValueError('Expected the composed metric USD package and its original texture')
    return names


def manifest_cameras(path, frozen, rows):
    import numpy as np

    plan = read(path)
    if (sha(path) != frozen['requests_sha256'] or plan['scene'] != frozen['scene']
            or plan['convention'] != 'opencv_c2w' or plan['pixel_centres'] != 'integer'
            or plan['K'] != K or plan['unit'] != 'metre' or plan['robot_visible']
            or (plan['width'], plan['height']) != (WIDTH, HEIGHT)
            or (plan['near_m'], plan['far_m']) != (NEAR_M, FAR_M)):
        raise ValueError('Gallery camera file does not match the original ordered reference requests')
    if [r['id'] for r in plan['frames']] != list(rows):
        raise ValueError('Gallery pose and observation IDs differ')
    for frame in plan['frames']:
        pose = np.asarray(frame['c2w'], dtype=float)
        if (frame['K'] != K or (frame['width'], frame['height']) != (WIDTH, HEIGHT)
                or frame['height_m'] != .18 or pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.array_equal(pose[3], [0., 0., 0., 1.]) or pose[2, 3] != .18
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-10)
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-10)):
            raise ValueError(f'Invalid original gallery camera {frame["id"]}')
    return plan['frames']


def read_rgb(path):
    import cv2
    import numpy as np

    pixels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.shape != (HEIGHT, WIDTH, 3) or pixels.dtype != np.uint8:
        raise ValueError(f'Expected RGB8 at {path}')
    return cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)


def reopened_hits(mesh, pinhole, pose):
    """Keep the Phase XIII near-plane cast and UV interpolation for all first hits."""
    import cv2
    import numpy as np
    import open3d as o3d

    direction = pinhole @ np.asarray(pose[:3, :3], np.float32).T
    start = np.asarray(pose[:3, 3], np.float32) + NEAR_M * direction
    rays = np.concatenate((start, direction), axis=-1)
    hits = mesh.scene.cast_rays(o3d.core.Tensor.from_numpy(rays), nthreads=4)
    t = hits['t_hit'].numpy()
    z = t + NEAR_M
    valid = np.isfinite(z) & (t >= 0)
    rgb = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    if valid.any():
        weights = hits['primitive_uvs'].numpy()[valid]
        corners = mesh.uv[hits['primitive_ids'].numpy()[valid]]
        uv = corners[:, 0] + ((corners[:, 1] - corners[:, 0]) * weights[:, :1]
                              + (corners[:, 2] - corners[:, 0]) * weights[:, 1:])
        uv[:, 1] = 1 - uv[:, 1]
        xy = np.zeros((HEIGHT, WIDTH, 2), dtype=np.float32)
        xy[valid] = uv * mesh.texture.shape[1::-1] - .5
        colors = cv2.remap(mesh.texture, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[valid]
        srgb = np.where(colors <= .0031308, 12.92 * colors, 1.055 * colors**(1/2.4) - .055)
        rgb[valid] = np.rint(np.clip(srgb, 0, 1) * 255).astype('u1')
    return rgb, np.where(valid, z, np.float32(0))


def validate_variants(images, baseline, shaded, original, far):
    """Fail closed on changes outside the masks and on missing or malformed variants."""
    import numpy as np

    if set(images) != set(VARIANTS) or np.any(original & far):
        raise ValueError('Missing variants or overlapping geometric masks')
    remaining = ~(original | far)
    for name, image in images.items():
        if image.shape != baseline.shape or image.dtype != baseline.dtype:
            raise ValueError(f'Image format changed for {name}')
        if not np.array_equal(image[original], baseline[original]):
            raise ValueError(f'Protected original pixels changed for {name}')
        has_far, has_fill = name[1] == '1', name[2] == '1'
        if has_far and not np.array_equal(image[far], shaded[far]):
            raise ValueError(f'Far pixels differ from the reopened asset for {name}')
        if has_fill:
            if not np.all(image[remaining if has_far else ~original] == NEUTRAL_RGB8):
                raise ValueError(f'Nonconstant missing-pixel fill for {name}')
        elif not np.array_equal(image[remaining if has_far else ~original], baseline[remaining if has_far else ~original]):
            raise ValueError(f'Missing pixels changed outside the intervention for {name}')
    return remaining


def render_point(frame, old, local, out, mesh, pinhole, independent_legacy_check):
    import cv2
    import numpy as np
    from scripts.phase12.appearance import write_rgb

    key = frame['id']
    t0 = perf_counter()
    png, depth = local / 'rgb' / f'{key}.png', local / 'z' / f'{key}.npy'
    if (sha(png), sha(depth)) != (old['rgb_sha256'], old['z_sha256']):
        raise ValueError(f'Original local observation digest changed: {key}')
    color = read_rgb(png)
    z = np.load(depth, allow_pickle=False)
    original = z > 0
    if (z.shape != (HEIGHT, WIDTH) or z.dtype != np.float32 or not np.isfinite(z).all()
            or np.any(z < 0) or (original.sum(), bool(original.any())) != (old['valid'], old['status'] == 'PASS')
            or np.any(original & ((z < NEAR_M) | (z > FAR_M)))):
        raise ValueError(f'Invalid frozen optical z or valid-candidate state: {key}')
    pose = np.asarray(frame['c2w'])
    shaded, uncapped = reopened_hits(mesh, pinhole, pose)
    clip_mask = (uncapped >= NEAR_M) & (uncapped <= FAR_M)
    clipped_z = np.where(clip_mask, uncapped, np.float32(0))
    clipped_rgb = np.where(clip_mask[..., None], shaded, np.uint8(0))
    if not np.array_equal(clipped_z, z) or not np.array_equal(clipped_rgb, color):
        raise ValueError(f'Reopened 10 m render differs from original A RGB/z: {key}')
    ok, encoded = cv2.imencode('.png', cv2.cvtColor(clipped_rgb, cv2.COLOR_RGB2BGR))
    if not ok or sha256(encoded).hexdigest() != old['rgb_sha256']:
        raise ValueError(f'Reopened V00 PNG encoding differs from the sealed bytes: {key}')
    if independent_legacy_check:
        old_rgb, old_z, old_valid = mesh(pose, np.asarray(K), WIDTH, HEIGHT)
        if (not np.array_equal(old_z, z) or not np.array_equal(old_rgb, color)
                or not np.array_equal(old_valid, clip_mask)):
            raise ValueError(f'Legacy renderer mismatch: {key}')
    far = ~original & np.isfinite(uncapped) & (uncapped > FAR_M)
    v10, v01, v11 = (color.copy() for _ in range(3))
    v10[far] = shaded[far]
    v01[~original] = NEUTRAL_RGB8
    v11[~original & ~far] = NEUTRAL_RGB8
    v11[far] = shaded[far]
    images = dict(zip(VARIANTS, (color, v10, v01, v11), strict=True))
    remaining = validate_variants(images, color, shaded, original, far)
    masks = {'original_valid': original, 'far_first_hit': far, 'remaining_invalid': remaining}
    output_hashes = {}
    for name, image in images.items():
        destination = out / name / 'rgb' / f'{key}.png'
        if name == 'V00':
            shutil.copyfile(png, destination)
        else:
            write_rgb(destination, image)
        output_hashes[name] = sha(destination)
        masks[f'changed_{name}'] = (image != color).any(axis=-1)
    masks_path = out / 'masks' / f'{key}.npz'
    np.savez_compressed(masks_path, **masks)
    return {
        'id': key, 'eligible': old['status'] == 'PASS', 'local_rgb_sha256': old['rgb_sha256'],
        'local_z_sha256': old['z_sha256'], 'retrieval_rgb_sha256': output_hashes,
        'mask_sha256': sha(masks_path), 'counts': {name: int(value.sum()) for name, value in masks.items()},
        'render_legacy_v00_check': independent_legacy_check, 'regenerated_v00_png_sha256': sha256(encoded).hexdigest(),
        'regenerated_v00_z_exact': True, 'seconds': perf_counter() - t0,
    }


def generate(scene, local, cameras, out, expected_count):
    import cv2
    import numpy as np
    import open3d as o3d
    from scripts.phase13.mesh import Mesh, rays

    cv2.setNumThreads(1)
    started = perf_counter()
    frozen = read(local / 'manifest.json')
    rows = manifest_rows(frozen, expected_count)
    frames = manifest_cameras(cameras, frozen, rows)
    scene_names(frozen)
    mesh = Mesh(scene / 'scene.usda')
    if mesh.deps != frozen['model']:
        raise ValueError('Reopened USD dependency hashes differ from the source observation manifest')
    loaded = perf_counter()
    pinhole = rays(WIDTH, HEIGHT, np.asarray(K))
    for name in VARIANTS:
        (out / name / 'rgb').mkdir(parents=True)
    (out / 'masks').mkdir()
    audits = {i*len(frames)//4 for i in range(4)}
    records = [render_point(frame, rows[frame['id']], local, out, mesh, pinhole, i in audits)
               for i, frame in enumerate(frames)]
    timings = np.asarray([r['seconds'] for r in records])
    totals = {k: sum(r['counts'][k] for r in records) for k in records[0]['counts']}
    sizes = {name: sum(p.stat().st_size for p in (out / name / 'rgb').glob('*.png')) for name in VARIANTS}
    report = {
        'status': 'PASS', 'scene': frozen['scene'], 'asset': frozen['asset'], 'total': len(records),
        'local_manifest_sha256': sha(local / 'manifest.json'), 'camera_requests_sha256': sha(cameras),
        'composed_model_sha256': mesh.deps, 'clip_m': [NEAR_M, FAR_M],
        'near_cast_first_hit_and_optical_z': True, 'neutral_fill_rgb8': NEUTRAL_RGB8,
        'candidate_gallery_ids': [r['id'] for r in records if r['eligible']],
        'excluded_empty_gallery_ids': [r['id'] for r in records if not r['eligible']],
        'variant_geometry_masks': dict(V00=['original_valid'], V01=['original_valid'],
                                       V10=['original_valid', 'far_first_hit'], V11=['original_valid', 'far_first_hit']),
        'pixels': totals, 'denominator_pixels': WIDTH * HEIGHT * len(records), 'frames': records,
        'rgb_bytes_by_variant': sizes, 'masks_bytes': sum(p.stat().st_size for p in (out / 'masks').glob('*.npz')),
        'wall_seconds': perf_counter() - started, 'load_seconds': loaded - started,
        'per_camera_seconds': {'mean': float(timings.mean()), 'p95': float(np.quantile(timings, .95))},
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'versions': dict(open3d=o3d.__version__, numpy=np.__version__, opencv=cv2.__version__),
    }
    write(out / 'receipt.json', report)
    print(report['status'], report['scene'], report['total'], totals, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'local', 'cameras', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--expected-count', type=int, default=96)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.expected_count <= 0:
        raise ValueError('Gallery count must be positive')
    internal = (Path('/input/scene'), Path('/input/local'), Path('/input/cameras.json'), Path('/output'))
    if args.worker:
        if (args.scene, args.local, args.cameras, args.out) != internal:
            raise ValueError('Internal gallery entry requires its designated read-only mounts')
        generate(*internal, args.expected_count)
    else:
        manifest = read(args.local / 'manifest.json')
        rows = manifest_rows(manifest, args.expected_count)
        mounts = {'/input/cameras.json': args.cameras, '/input/local/manifest.json': args.local / 'manifest.json'}
        mounts.update({f'/input/scene/{name}': args.scene / name for name in sorted(scene_names(manifest))})
        mounts.update({f'/input/local/{kind}/{key}.{ext}': args.local / kind / f'{key}.{ext}'
                       for key in rows for kind, ext in (('rgb', 'png'), ('z', 'npy'))})
        run_isolated(args.out, 'scripts.phase16.gallery', [
            '--scene', str(internal[0]), '--local', str(internal[1]), '--cameras', str(internal[2]),
            '--out', str(internal[3]), '--expected-count', str(args.expected_count), '--worker',
        ], mounts)
        receipt = read(args.out / 'receipt.json')
        print(receipt['status'], receipt['scene'], receipt['total'], receipt['pixels'])


if __name__ == '__main__':
    main()
