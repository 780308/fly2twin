"""Post-hoc W depth comparison after the A-derived retrieval masks have been sealed."""

import argparse
from pathlib import Path
from time import perf_counter

from scripts.phase12.runtime import read, sha, write
from .gallery import FAR_M, HEIGHT, K, WIDTH, manifest_cameras, manifest_rows, reopened_hits, scene_names
from .gallery_sandbox import run_isolated


def measure(root, out):
    import cv2
    import numpy as np
    from scripts.phase13.mesh import Mesh, rays

    cv2.setNumThreads(1)
    started = perf_counter()
    local = read(root / 'local.json')
    world = read(root / 'world/manifest.json')
    products = read(root / 'gallery/receipt.json')
    n = local['total']
    archive = manifest_rows(local, n)
    cameras = manifest_cameras(root / 'cameras.json', local, archive)
    if (world['status'] != 'PASS' or world['asset'] != 'W' or world['scene'] != local['scene']
            or world['requests_sha256'] != local['requests_sha256'] or world['total'] != n
            or len(world['frames']) != n or len(products['frames']) != n
            or products['local_manifest_sha256'] != sha(root / 'local.json')):
        raise ValueError('Post-hoc W source uses a different scene or gallery set')
    asset = Mesh(root / 'scene/scene.usda')
    if asset.deps != local['model'] or asset.deps != products['composed_model_sha256']:
        raise ValueError('The reopened asset differs from the sealed gallery asset')
    pinhole = rays(WIDTH, HEIGHT, np.asarray(K))
    results = []
    for camera, reference, derived in zip(cameras, world['frames'], products['frames'], strict=True):
        key = camera['id']
        if derived['id'] != key or any(reference[k] != value for k, value in camera.items()):
            raise ValueError(f'Independent W camera differs: {key}')
        depth = root / 'world/z' / f'{key}.npy'
        mask = root / 'gallery/masks' / f'{key}.npz'
        if (reference['z'] != f'z/{key}.npy' or sha(depth) != reference['sha256']['z']
                or sha(mask) != derived['mask_sha256']):
            raise ValueError(f'W z and A geometry-mask identity failed: {key}')
        w = np.load(depth, allow_pickle=False)
        if (w.shape != (HEIGHT, WIDTH) or w.dtype != np.float32 or not np.isfinite(w).all()
                or np.any(w < 0) or int((w > 0).sum()) != reference['valid']):
            raise ValueError(f'W optical z differs from its sealed validity manifest: {key}')
        with np.load(mask, allow_pickle=False) as arrays:
            old_valid, restored = arrays['original_valid'], arrays['far_first_hit']
        _, a = reopened_hits(asset, pinhole, np.asarray(camera['c2w']))
        if not np.array_equal(restored, ~old_valid & (a > FAR_M)):
            raise ValueError(f'Reopened far geometry differs from the sealed intervention: {key}')
        w_valid = w > 0
        w_far = w > FAR_M
        paired = restored & w_valid
        error = abs(w - a)
        regions = {
            'w_visible': w_valid,
            'w_far_where_a_orig_missing': w_far & ~old_valid,
            'a_far_restored': restored,
            'a_far_restored_w_visible': paired,
            'a_far_restored_w_nearer_or_equal_10m': paired & ~w_far,
            'a_far_restored_w_beyond_10m': paired & w_far,
            'a_far_restored_w_missing': restored & ~w_valid,
            'a_far_q05_among_w_visible': paired & (error <= .05),
            'a_far_q20_among_w_visible': paired & (error <= .20),
            'a_far_q20_among_w_beyond_10m': paired & w_far & (error <= .20),
        }
        results.append(dict(id=key, segment=camera['segment'], **{k: int(value.sum()) for k, value in regions.items()}))
    write(out / 'diagnostic.json', {
        'status': 'PASS', 'only_post_hoc': True, 'no_ranking_inference': True, 'n': n,
        'scope': 'Existing W reference geometry at A gallery cameras, evaluated only after A intervention sealed',
        'gallery_receipt_sha256': sha(root / 'gallery/receipt.json'), 'w_manifest_sha256': sha(root / 'world/manifest.json'),
        'pooled_pixel_counts': {name: sum(row[name] for row in results) for name in regions},
        'frames': results, 'seconds': perf_counter() - started,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'local', 'cameras', 'gallery', 'world', 'out'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    paths = ('scene', 'local', 'cameras', 'gallery', 'world', 'out')
    if args.worker:
        if any(getattr(args, name) is not None for name in paths):
            raise ValueError('Internal W audit entry needs only its designated read-only mounts')
        measure(Path('/input'), Path('/output'))
        return
    if any(getattr(args, name) is None for name in paths):
        parser.error('all scene, local, cameras, gallery, world and out paths are required')
    local = read(args.local / 'manifest.json')
    rows = manifest_rows(local, local['total'])
    mounts = {'/input/cameras.json': args.cameras, '/input/local.json': args.local / 'manifest.json',
              '/input/gallery/receipt.json': args.gallery / 'receipt.json', '/input/world/manifest.json': args.world / 'manifest.json'}
    mounts.update({f'/input/scene/{name}': args.scene / name for name in sorted(scene_names(local))})
    for key in rows:
        mounts[f'/input/gallery/masks/{key}.npz'] = args.gallery / 'masks' / f'{key}.npz'
        mounts[f'/input/world/z/{key}.npy'] = args.world / 'z' / f'{key}.npy'
    run_isolated(args.out, 'scripts.phase16.gallery_world_audit', ['--worker'], mounts)
    print('PASS', args.out / 'diagnostic.json')


if __name__ == '__main__':
    main()
