"""Check the saved variants and independently recast depth and atlas color in each route section."""

import argparse
from pathlib import Path
from time import perf_counter

from scripts.phase12.runtime import read, sha, write
from .gallery import K, NEAR_M, FAR_M, NEUTRAL_RGB8, VARIANTS, manifest_cameras, manifest_rows, scene_names
from .gallery_sandbox import run_isolated


def first_hit(origin, direction, p, edge1, edge2):
    import numpy as np

    cross = np.cross(direction, edge2)
    denominator = np.einsum('ij,ij->i', edge1, cross)
    distance = origin - p
    q = np.cross(distance, edge1)
    numerators = np.column_stack((np.einsum('ij,ij->i', distance, cross), q @ direction,
                                  np.einsum('ij,ij->i', edge2, q)))
    with np.errstate(divide='ignore', invalid='ignore'):
        u, v, t = (numerators / denominator[:, None]).T
        keep = (abs(denominator) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0)
    if not keep.any():
        return None
    triangle = np.argmin(np.where(keep, t, np.inf))
    return int(triangle), float(t[triangle] + NEAR_M), np.array([1 - u[triangle] - v[triangle], u[triangle], v[triangle]])


def atlas_sample(texture, uv):
    import numpy as np

    height, width = texture.shape[:2]
    # Legacy cv::remap uses a 5-bit interpolation table and a replicated edge.
    x, y = np.rint((uv * (width, -height) + (0, height) - .5) * 32) / 32
    i, j = int(np.floor(x)), int(np.floor(y))
    u, v = x - i, y - j
    srgb = texture[np.clip(np.array([j, j, j + 1, j + 1]), 0, height - 1),
                   np.clip(np.array([i, i + 1, i, i + 1]), 0, width - 1)] / 255.
    linear = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    sample = np.array([(1-u)*(1-v), u*(1-v), (1-u)*v, u*v]) @ linear
    rgb = np.where(sample <= .0031308, 12.92*sample, 1.055*sample**(1/2.4)-.055)
    return np.rint(np.clip(rgb, 0, 1)*255).astype(int)


def assert_images(images, original, restored, missing):
    import numpy as np

    observed = original | restored
    if not np.array_equal(observed, ~missing) or np.any(original & restored):
        raise ValueError('Saved geometric masks overlap or omit pixels')
    v00, v10, v01, v11 = (images[name] for name in VARIANTS)
    if any(np.any(pixels[original] != v00[original]) for pixels in (v10, v01, v11)):
        raise ValueError('Protected pixels changed')
    if (np.any(v10[~observed] != v00[~observed]) or np.any(v11[restored] != v10[restored])
            or np.any(v01[~original] != NEUTRAL_RGB8) or np.any(v11[missing] != NEUTRAL_RGB8)):
        raise ValueError('The interventions touched inconsistent regions')


def verify(root):
    import numpy as np
    from PIL import Image
    from scripts.phase10.audit.reopen_assets import usd_stage
    from .gallery import read_rgb

    t0 = perf_counter()
    local = read(root / 'local/manifest.json')
    records = manifest_rows(local, local['total'])
    cameras = manifest_cameras(root / 'cameras.json', local, records)
    generated = read(root / 'gallery/receipt.json')
    products = {r['id']: r for r in generated['frames']}
    if set(records) != products.keys() or generated['camera_requests_sha256'] != sha(root / 'cameras.json'):
        raise ValueError('Generated receipt uses a different original set')
    _, _, points, faces, uv, deps = usd_stage(root / 'scene/scene.usda')
    if deps != local['model'] or deps != generated['composed_model_sha256']:
        raise ValueError('Independent audit reopened a different gallery asset')
    uv_per_triangle = uv['uv'].reshape(-1, 3, 2)
    with Image.open(root / 'scene/appearance.png') as texture_image:
        texture = np.asarray(texture_image.convert('RGB'))
    triangles = np.asarray(points[faces], dtype=np.float64)
    p = np.array(triangles[:, 0])
    edge1, edge2 = triangles[:, 1] - p, triangles[:, 2] - p
    del triangles
    pinhole = np.linalg.inv(K)
    probes = []
    for i in range(4):
        frame = cameras[i*len(cameras)//4]
        key = frame['id']
        record, product = records[key], products[key]
        masks_path = root / 'gallery/masks' / f'{key}.npz'
        source_png, source_z = root / 'local/rgb' / f'{key}.png', root / 'local/z' / f'{key}.npy'
        if (sha(masks_path) != product['mask_sha256'] or sha(source_png) != record['rgb_sha256']
                or sha(source_z) != record['z_sha256']):
            raise ValueError(f'Original or mask hashes changed for {key}')
        z = np.load(source_z, allow_pickle=False)
        with np.load(masks_path, allow_pickle=False) as data:
            masks = {name: data[name] for name in data.files}
        original, restored, missing = (masks[name] for name in ('original_valid', 'far_first_hit', 'remaining_invalid'))
        if not np.array_equal(original, z > 0):
            raise ValueError(f'Independent original mask disagrees with positive optical z for {key}')
        images = {}
        for name in VARIANTS:
            path = root / f'gallery/{name}/rgb' / f'{key}.png'
            if sha(path) != product['retrieval_rgb_sha256'][name]:
                raise ValueError(f'Gallery bytes changed for {key} {name}')
            images[name] = read_rgb(path)
        if not np.array_equal(images['V00'], read_rgb(source_png)):
            raise ValueError(f'Original RGB differs from V00 for {key}')
        assert_images(images, original, restored, missing)
        for name in VARIANTS:
            if not np.array_equal((images[name] != images['V00']).any(axis=-1), masks[f'changed_{name}']):
                raise ValueError(f'Actual changes differ from masked changes for {key} {name}')
        altered = images | {'V11': images['V11'].copy()}
        y, x = np.argwhere(original)[0]
        altered['V11'][y, x, 0] ^= 1
        try:
            assert_images(altered, original, restored, missing)
        except ValueError as exc:
            if str(exc) != 'Protected pixels changed':
                raise
        else:
            raise RuntimeError('Independent verifier accepted a changed protected pixel')
        pose = np.asarray(frame['c2w'])
        for kind, mask, visible in (('original', original, 'V00'), ('first_hit_beyond_10m', restored, 'V10'),
                                    ('no_hit', missing, 'V10')):
            pixels = np.argwhere(mask)
            if not len(pixels):
                probes.append(dict(id=key, kind=kind, pixels_in_mask=0))
                continue
            y, x = pixels[len(pixels)//2]
            direction = pose[:3, :3] @ pinhole @ [x, y, 1.]
            origin = pose[:3, 3] + NEAR_M * direction
            hit = first_hit(origin, direction, p, edge1, edge2)
            probe = dict(id=key, kind=kind, xy=[int(x), int(y)], pixels_in_mask=len(pixels),
                         optical_z_m=float(z[y, x]))
            if hit is None:
                if kind != 'no_hit' or np.any(images[visible][y, x]):
                    raise ValueError(f'Independent ray missed an expected visible triangle: {probe}')
            else:
                triangle, z_hit, weights = hit
                if ((kind == 'original' and abs(z_hit - float(z[y, x])) > .001)
                        or (kind == 'first_hit_beyond_10m' and z_hit <= FAR_M) or kind == 'no_hit'):
                    raise ValueError(f'Independent first hit differs from saved z/masks: {probe}, z={z_hit}')
                expected = atlas_sample(texture, weights @ uv_per_triangle[triangle])
                measured = images[visible][y, x].astype(int)
                if np.any(abs(expected - measured) > 1):
                    raise ValueError(f'Independent atlas sample differs at {probe}: {expected} vs {measured}')
                probe.update(brute_z_m=z_hit, face=triangle, scalar_atlas_rgb8=expected.tolist(),
                             saved_rgb8=measured.tolist())
            probes.append(probe)
    write(Path('/output') / 'audit.json', {
        'status': 'PASS', 'sections': 4, 'protected_pixel_negative_controls_rejected': 4,
        'method': 'float64 Möller–Trumbore against composed triangles and scalar atlas interpolation',
        'probes': probes, 'gallery_receipt_sha256': sha(root / 'gallery/receipt.json'),
        'elapsed_seconds': perf_counter() - t0,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'local', 'cameras', 'gallery', 'out'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if any(getattr(args, name) is not None for name in ('scene', 'local', 'cameras', 'gallery', 'out')):
            raise ValueError('Internal audit entry takes only its designated read-only mounts')
        verify(Path('/input'))
        return
    if any(getattr(args, name) is None for name in ('scene', 'local', 'cameras', 'gallery', 'out')):
        parser.error('all scene, local, cameras, gallery and out paths are required')
    local = read(args.local / 'manifest.json')
    ordered = list(manifest_rows(local, local['total']))
    if len(ordered) < 4:
        raise ValueError('The independent check requires four route sections')
    mounts = {'/input/cameras.json': args.cameras, '/input/local/manifest.json': args.local / 'manifest.json',
              '/input/gallery/receipt.json': args.gallery / 'receipt.json'}
    mounts.update({f'/input/scene/{name}': args.scene / name for name in sorted(scene_names(local))})
    for key in (ordered[i*len(ordered)//4] for i in range(4)):
        for path in [f'masks/{key}.npz', *(f'{name}/rgb/{key}.png' for name in VARIANTS)]:
            mounts['/input/gallery/' + path] = args.gallery / path
        for path in (f'rgb/{key}.png', f'z/{key}.npy'):
            mounts['/input/local/' + path] = args.local / path
    run_isolated(args.out, 'scripts.phase16.gallery_verify', ['--worker'], mounts)
    print('PASS', args.out / 'audit.json')


if __name__ == '__main__':
    main()
