"""Independent RGB and first-hit check, including valid black and far-hit pixels."""
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from PIL import Image

from scripts.phase13.mesh import Mesh
from .common import A, LIST, R, SCENE, publish, read, rgb, rows, sha, z

VARIANTS = ('V00', 'V01', 'V10', 'V11')
FILL = [124, 116, 104]


def check(image, expected, variant, name):
    if not np.array_equal(image, expected):
        raise ValueError(f'RGB differs from independent first hit {name} {variant}')


def independent_render(asset, origin, rotation, camera_rays):
    direction = camera_rays @ rotation.astype('f4').T
    start = origin.astype('f4') + direction * np.float32(.05)
    hits = asset.scene.cast_rays(o3d.core.Tensor(np.concatenate([start, direction], axis=-1)), nthreads=4)
    depth = hits['t_hit'].numpy() + np.float32(.05)
    valid = np.isfinite(depth)
    tri = hits['primitive_ids'].numpy()[valid]
    weights = hits['primitive_uvs'].numpy()[valid]
    corners = asset.uv[tri]
    uv = corners[:, 0] + ((corners[:, 1]-corners[:, 0])*weights[:, :1] +
                           (corners[:, 2]-corners[:, 0])*weights[:, 1:])
    uv[:, 1] = 1 - uv[:, 1]
    pixels = np.zeros((480, 640, 2), dtype='f4')
    pixels[valid] = uv * asset.texture.shape[1::-1] - .5
    linear = cv2.remap(asset.texture, pixels, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    color = np.where(linear <= .0031308, linear * 12.92, 1.055 * linear**(1/2.4) - .055)
    return depth, np.rint(np.clip(color, 0, 1)*255).astype('u1')


def main():
    g = R/'room/gallery_001'
    cams = rows(LIST/'gallery_low.json')
    asset = Mesh(SCENE/'scene.usda')
    metadata = read(g/'receipt.json')
    assert asset.deps == read(A/'manifest.json')['model'] == metadata['composed_model_sha256']
    reads = read(g/'reads.json')
    assert sha(g/'open.trace') == reads['trace_sha256']
    allowed = {A/'manifest.json', LIST/'gallery_low.json'} | {SCENE/k for k in asset.deps}
    for name in cams:
        allowed.update([A/'rgb'/(name+'.png'), A/'z'/(name+'.npy')])
    assert {Path(v['source']) for v in reads['data_read_only'].values()} == allowed
    # Camera rays have z=1. t therefore reports metres along the optical axis.
    v, u = np.indices((480, 640), dtype=np.float32)
    directions = np.stack(((u-319.5)/420, (v-239.5)/420, np.ones_like(v)), axis=-1)
    totals = Counter()
    fault_dir = R/'review/gallery_fault'
    fault_dir.mkdir(parents=True, exist_ok=True)
    for name, cam in sorted(cams.items()):
        base = rgb(A, name)
        pose = np.array(cam['c2w'])
        depth, color = independent_render(asset, pose[:3, 3], pose[:3, :3], directions)
        orig, far = (depth >= .05) & (depth <= 10), np.isfinite(depth) & (depth > 10)
        residual = ~(orig|far)
        assert np.array_equal(np.where(orig, depth, 0), z(A, name))
        assert np.array_equal(base, np.where(orig[..., None], color, 0))
        assert sha(A/'rgb'/(name+'.png')) == sha(g/'V00/rgb'/(name+'.png'))
        totals['valid_black'] += int((orig & ~(base.any(axis=-1))).sum())
        with np.load(g/'masks'/(name+'.npz'), allow_pickle=False) as masks:
            assert np.array_equal(masks['original_valid'], orig)
            assert np.array_equal(masks['far_first_hit'], far)
            assert np.array_equal(masks['remaining_invalid'], residual)
            totals.update(original=int(orig.sum()), far=int(far.sum()), remaining=int(residual.sum()))
            for variant in VARIANTS:
                target = base.copy()
                if variant[1] == '1':
                    target[far] = color[far]
                if variant[2] == '1':
                    target[residual if variant[1] == '1' else ~orig] = FILL
                check(rgb(g/variant, name), target, variant, name)
                changed = (base != target).any(axis=-1)
                assert np.array_equal(changed, masks['changed_'+variant])
                totals['changed_'+variant] += int(changed.sum())
                if name == sorted(cams)[0] and variant == 'V11':
                    y, x = np.argwhere(orig)[0]
                    corrupt = target.copy()
                    corrupt[y, x, 0] ^= 1
                    sample = fault_dir/'changed.png'
                    Image.fromarray(corrupt).save(sample)
                    with Image.open(sample) as image:
                        try:
                            check(np.asarray(image), target, variant, name)
                        except ValueError:
                            fault = dict(id=name, x=int(x), y=int(y), rejected=True)
                        else:
                            raise AssertionError('Accepted changed protected pixel')
    assert sum(totals[k] for k in ('original','far','remaining')) == len(cams)*480*640
    publish('gallery', dict(cameras=len(cams),pixel_denominator=len(cams)*480*640,
            verification='uncapped optical z and shading recast from exported USD, all four RGB arrays and seven masks',
            totals=totals,protected_pixel_fault=fault,worker_inputs=len(allowed),opens_sha256=sha(g/'open.trace')))


if __name__ == '__main__':
    cv2.setNumThreads(1)
    main()
