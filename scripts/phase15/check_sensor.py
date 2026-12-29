"""Read-only sensor audit. Output contains numbers only and no localization scores."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import monotonic
import json

import cv2
import numpy as np
import open3d as o3d
from PIL import Image

from scripts.phase8.scene.build_room import open_tsdf
from scripts.phase12.runtime import sha, read
from scripts.phase13.mesh import triangles
from scripts.phase15.room_sensor import Room, ASSET


from scripts.phase15.bench import ROOT as LAB
ROOT = LAB / 'room'
PREP = ROOT / 'prep_001'
CAPTURE = PREP / 'capture_001'
RULES = PREP / 'lists'
MODEL = ROOT / 'build_001/build/M90'
OBS = ROOT / 'build_001/observe/M90'
RECON = ROOT / 'build_001/package/M90/scene'
FORMAL = ROOT / 'formal_001/confirm'
K = np.array([[420., 0., 319.5], [0., 420., 239.5], [0., 0., 1.]])
AXIS = np.stack(np.meshgrid(np.arange(640), np.arange(480)), axis=-1)
RAYS = np.dstack(((AXIS - K[:2, 2]) / 420., np.ones((480, 640)))).astype('f4')
SPARSE = np.s_[5:480:11, 6:640:13]
BANDS = ('lt05', '05to6', '6to10', 'gt10')
SRGB = np.arange(256, dtype=np.float32) / 255
LINEAR = np.where(SRGB <= .04045, SRGB / 12.92, ((SRGB + .055) / 1.055) ** 2.4)


def ints(mask):
    return int(np.count_nonzero(mask))


def numbers(value):
    return dict(n=int(value.size), p50=float(np.median(value)), p95=float(np.quantile(value, .95)),
                maximum=float(value.max()), mean=float(np.mean(value))) if value.size else dict(n=0)


def rgb(path):
    with Image.open(path) as im:
        a = np.array(im)
    assert a.shape == (480, 640, 3) and a.dtype == np.uint8
    return a


def role(label, w_root, a_root):
    request = RULES / (label + '.json')
    plan = read(request)
    wm, am = [read(p / 'manifest.json') for p in (w_root, a_root)]
    assert wm['requests_sha256'] == am['requests_sha256'] == sha(request)
    assert wm['K'] == K.tolist() and wm['convention'] == 'opencv_c2w'
    gold = {}
    for row, w, a in zip(plan['frames'], wm['frames'], am['frames'], strict=True):
        assert row['id'] == w['id'] == a['id']
        assert all(row[k] == w[k] for k in row)
        if row['height_m'] == .18:
            gold[row['id']] = (row, w, a)
    return gold


def measurements(w, a):
    reference = np.isfinite(w) & (w > 0)
    predicted = np.isfinite(a) & (a > 0)
    error = abs(w - a)
    strata = (reference & (w < .5), reference & (w >= .5) & (w <= 6),
              reference & (w > 6) & (w <= 10), reference & (w > 10))
    return {b: Counter(reference=ints(m), missing=ints(m & ~predicted), paired=ints(m & predicted),
                       q05=ints(m & predicted & (error <= .05)), q20=ints(m & predicted & (error <= .20)))
            for b, m in zip(BANDS, strata, strict=True)}


def archive(w_root, a_root, declared, key, texture=False):
    request, ww, aa = declared[key]
    z = []
    for p, expected in ((w_root / ww['z'], ww['sha256']['z']),
                        (a_root / 'z' / (key + '.npy'), aa['z_sha256'])):
        assert sha(p) == expected
        arr = np.load(p, allow_pickle=False)
        assert arr.dtype == np.float32 and arr.shape == (480, 640) and np.isfinite(arr).all()
        z.append(arr)
    assert ints(z[0] > 0) == ww['reference_valid'] and ints(z[1] > 0) == aa['valid']
    colors = []
    if texture:
        for p, expected in ((w_root / ww['rgb'], ww['sha256']['rgb']),
                            (a_root / 'rgb' / (key + '.png'), aa['rgb_sha256'])):
            assert sha(p) == expected
            colors.append(rgb(p))
    return request, z, colors


def cast(scene, pose, near, grid):
    # Float64 basis and independent vector indexing. The optical-axis component is one.
    world = grid.astype(np.float64) @ pose[:3, :3].T
    origins = pose[:3, 3] + world * near
    rays = o3d.core.Tensor(np.concatenate((origins, world), axis=-1).astype('f4'))
    result = scene.cast_rays(rays, nthreads=4)
    t = result['t_hit'].numpy()
    z = np.where(np.isfinite(t) & (t >= 0), t + near, 0.)
    return z, result['primitive_ids'].numpy(), result['primitive_uvs'].numpy()


def compare_z(z, other):
    v, w = z > 0, other > 0
    return dict(mask_difference=ints(v ^ w), absolute_m=numbers(abs(z[v & w] - other[v & w])))


def bilinear(im, points):
    x, y = points.T
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    u, v = (x - x0)[:, None], (y - y0)[:, None]
    x1, y1 = x0 + 1, y0 + 1
    x0, x1 = np.clip(x0, 0, im.shape[1] - 1), np.clip(x1, 0, im.shape[1] - 1)
    y0, y1 = np.clip(y0, 0, im.shape[0] - 1), np.clip(y1, 0, im.shape[0] - 1)
    val = ((1 - u) * LINEAR[im[y0, x0]] + u * LINEAR[im[y0, x1]]) * (1 - v)
    val += ((1 - u) * LINEAR[im[y1, x0]] + u * LINEAR[im[y1, x1]]) * v
    out = np.where(val <= .0031308, 12.92 * val, 1.055 * val ** (1 / 2.4) - .055)
    return np.rint(np.clip(out * 255, 0, 255)).astype('u1')


def bands_aggregate(target, source):
    for b in BANDS:
        target.setdefault(b, Counter()).update(source[b])


def main(target):
    t = monotonic()
    wroots = {'query': CAPTURE / 'confirm', 'gallery': CAPTURE / 'gallery_low'}
    aro = {'query': OBS / 'confirm', 'gallery': OBS / 'gallery'}
    tables = {k: role(('confirm' if k == 'query' else 'gallery_low'), wroots[k], aro[k]) for k in wroots}
    sealed = read(FORMAL / 'fixed.json')
    samples = {'query': {f'confirm{s}_{i:02d}_h018' for s in range(4) for i in (4, 9)}, 'gallery': set()}
    sample_origins = {}
    for i in range(4):
        key = f'confirm{i}_04_h018'
        pose = np.array(tables['query'][key][0]['c2w'])
        yaw = tables['query'][key][0]['yaw_deg']
        def geometry_order(g):
            row = tables['gallery'][g][0]
            d = np.linalg.norm(np.array(row['c2w'])[:3, 3] - pose[:3, 3])
            yaw_gap = abs((row['yaw_deg'] - yaw + 180) % 360 - 180)
            return ((d > .50 or yaw_gap > 30), d, yaw_gap, g)
        nearest = min(tables['gallery'], key=geometry_order)
        assert not geometry_order(nearest)[0]
        original = sealed[key][0]
        samples['gallery'].update((nearest, original))
        sample_origins[key] = dict(nearest_geometrically_admissible=nearest, sealed_M90_rank_one=original,
                                    ray_probe_only=True)
    aggregate, per, saved = {}, {}, {}
    for name, table in tables.items():
        aggregate[name], per[name] = {}, {}
        for key in table:
            req, zs, colors = archive(wroots[name], aro[name], table, key, key in samples[name])
            values = measurements(*zs)
            bands_aggregate(aggregate[name], values)
            per[name][key] = values
            if key in samples[name]:
                saved[key] = (req, zs, colors)
    print('direct sealed depth partition complete', round(monotonic() - t, 2), flush=True)

    points, _, vertex_rgb, faces = open_tsdf(MODEL / 'survey/registered_rgbd_tsdf.ply')
    stage = triangles(points, faces)
    source = Room(PREP / 'source' / ASSET, color=False)
    pkg = read(RECON / 'package_receipt.json')
    assert pkg['survey_surface_sha256'] == sha(MODEL / 'survey/registered_rgbd_tsdf.ply')
    with np.load(MODEL / 'layout/layout.npz', allow_pickle=False) as inp:
        labels, chosen = inp['labels'], inp['selected']
        np.testing.assert_array_equal(faces, inp['faces'])
    raw = CAPTURE / 'M90'
    raw_rows = read(raw / 'manifest.json')['frames']

    @lru_cache(maxsize=64)
    def station(index, half):
        info = raw_rows[index]
        path = raw / info['rgb']
        assert sha(path) == info['sha256']['rgb']
        image = rgb(path)
        return (cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA) if half else image)

    checks = {}
    color_deltas = []
    fallback_counts = Counter()
    sampled_far = Counter()
    for key, (req, (wz, az), (wrgb, argb)) in sorted(saved.items()):
        pose = np.array(req['c2w'])
        z, primitive, bary = cast(stage, pose, .05, RAYS)
        clipped = np.where((z >= .05) & (z <= 10), z, 0.)
        wt, _, _ = cast(source.scene, pose, 0., RAYS[SPARSE])
        camera_checks = dict(W_sparse_m=compare_z(wz[SPARSE], wt), A_full_m=compare_z(az, clipped))
        absolute = abs(wz - az)
        agree = (wz > 0) & (az > 0) & (absolute <= .05)
        color = {k: numbers(abs(wrgb[agree].astype('i2') - transformed[agree].astype('i2')))
                 for k, transformed in [('identity', argb), ('row_flip', argb[::-1]),
                                        ('column_flip', argb[:, ::-1]), ('RB_swap', argb[:, :, ::-1])]}
        near_miss = (wz > 0) & (az <= 0)
        far_miss = near_miss & (wz > 10)
        recovered = far_miss & (z > 10) & (abs(z - wz) <= .20)
        c = Counter(all_missing=ints(near_miss), beyond10_missing=ints(far_miss),
                    beyond10_correct_uncapped=ints(recovered), beyond10_any_uncapped=ints(far_miss & (z > 10)))
        if key.startswith('confirm'):
            sampled_far.update(c)
        fp_hit = (az > 0) & (clipped > 0)
        pix = fp_hit[SPARSE]
        fus_ids = primitive[SPARSE][pix]
        weights2 = bary[SPARSE][pix]
        weights = np.column_stack((1. - weights2.sum(axis=1), weights2))
        slots = labels[fus_ids]
        actual = argb[SPARSE][pix]
        texture = np.empty_like(actual)
        fallback = slots < 0
        texture[fallback] = np.rint(vertex_rgb[faces[fus_ids[fallback]]].mean(axis=1)).astype('u1')
        for slot in np.unique(slots[~fallback]):
            match = slots == slot
            index = int(chosen[slot])
            vertex = points[faces[fus_ids[match]]]
            from_pose = np.asarray(raw_rows[index]['c2w'])
            p = (vertex - from_pose[:3, 3]) @ from_pose[:3, :3]
            uv = (p[..., :2] / p[..., 2, None]) * 420. + K[:2, 2]
            xy = np.einsum('pki,pk->pi', uv, weights[match])
            half = bool(slot >= 30)
            if half:
                xy = (xy + .5) / 2. - .5
            texture[match] = bilinear(station(index, half), xy)
        from_station = abs(actual.astype('i2') - texture.astype('i2'))
        supported = agree[SPARSE][pix]
        fallback_counts.update(samples=int(pix.sum()), fallback=ints(fallback),
                               agree=ints(supported), agree_fallback=ints(supported & fallback))
        color_deltas.append(from_station.ravel())
        checks[key] = dict(camera=camera_checks, depth_agree05=ints(agree), color_negative_controls=color,
                           predicted_from_source_photo=numbers(from_station),
                           atlas_fallback_pixels_sparse=ints(fallback), tex_pixels_sparse=ints(pix),
                           far_clip=c, pose_yaw_deg=req['yaw_deg'], c2w=req['c2w'])
    result = dict(scope='sensor audit only; no ranking, matching, candidate substitution or localization score',
                  raw_depth_clip_m=.05, renderer_far_m=10, training_range_m=[.5, 6],
                  gallery_W_and_A_request_sha256=sha(RULES / 'gallery_low.json'),
                  query_W_and_A_request_sha256=sha(RULES / 'confirm.json'),
                  matched_low_roster={name: len(t) for name, t in tables.items()}, aggregate_depth=aggregate,
                  per_frame_depth=per, sample_origins=sample_origins, sample_rows=checks,
                  uncapped_query_probe=sampled_far, source_photo_color_error=numbers(np.concatenate(color_deltas)),
                  sparse_atlas_labels=fallback_counts, seconds=monotonic() - t)
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k in ('aggregate_depth','uncapped_query_probe',
          'source_photo_color_error','sparse_atlas_labels','seconds')}), flush=True)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path)
    args = parser.parse_args()
    args.target.parent.mkdir(parents=True, exist_ok=True)
    if args.target.exists():
        raise FileExistsError(args.target)
    main(args.target)
