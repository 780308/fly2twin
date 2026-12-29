"""Window and score reference implementation. All decisions depend on arrays and original rank."""
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from .commons import array_sha

Y = np.arange(16, 465, 8)
X = np.arange(16, 625, 8)
BLOCKS = ((Y//120)[:, None]*4+(X//160)[None, :])
VERSIONS = ('V-base', 'V-common', 'V-held', 'V-random', 'V-all')


def windows(array, width):
    return sliding_window_view(array, (width, width))[Y[:, None]-width//2, X[None, :]-width//2]


def describe(rgb):
    r, g, b = rgb.transpose(2, 0, 1).astype('f8')
    gray = .299*r + .587*g + .114*b
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    angle = np.mod(np.arctan2(gy, gx), 2*np.pi)
    bins = np.floor(angle*(8/(2*np.pi))).astype(np.int8) % 8
    mag = np.hypot(gx, gy)
    hist = []
    for k in range(8):
        # Independent non-overlapping 4px-cell histogram. Stack by (cell_y,cell_x,orientation).
        cells = np.where(bins == k, mag, 0.).reshape(120, 4, 160, 4).sum(axis=(1, 3))
        desc = sliding_window_view(cells, (4, 4))[(Y[:, None]-8)//4, (X[None, :]-8)//4]
        hist.append(desc)
    hist = np.stack(hist, axis=-1).reshape(len(Y), len(X), 128)
    norm = hist.sum(axis=-1, keepdims=True)
    desc = np.sqrt(hist / np.where(norm > 0, norm, 1))
    texture = windows(gray, 16).std(axis=(2, 3)) >= 5.
    return desc, texture


def geometric(z):
    valid = np.isfinite(z) & (z >= .05)
    # Beyond the image a 3x3 neighbourhood has missing geometry.
    neighbours = sliding_window_view(np.pad(np.where(valid, z, -np.inf), 1,
                                             constant_values=-np.inf), (3, 3))
    low = neighbours.min(axis=(2, 3))
    high = neighbours.max(axis=(2, 3))
    safe = (low > 0) & (high <= low.astype('f8') + .02 + .01*z)
    return windows(valid, 18).all(axis=(2, 3)), windows(safe, 18).all(axis=(2, 3))


def exclusion(points):
    mask = np.zeros((480, 640), dtype=bool)
    xy = np.floor(points + .5).astype(int)
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            if dx*dx+dy*dy > 9:
                continue
            xs, ys = (xy + [dx, dy]).T
            ok = (xs >= 0) & (ys >= 0) & (xs < 640) & (ys < 480)
            mask[ys[ok], xs[ok]] = True
    return windows(mask, 18).any(axis=(2, 3))


def field(query_desc, texture, rgb, depth, uv):
    desc, _ = describe(rgb)
    geom, safe = geometric(depth)
    fitted = np.concatenate([uv['initial'], uv['final']])
    return dict(errors=np.linalg.norm(query_desc - desc, axis=2), base=geom & texture,
                safe=safe & texture, fit=exclusion(fitted), all=exclusion(uv['valid']))


def random_support(common, held):
    rng = np.random.default_rng(17051)
    result = np.zeros_like(common)
    for b in range(16):
        pool = np.flatnonzero(common & (BLOCKS == b))
        n = int(np.sum(held & (BLOCKS == b)))
        result.flat[rng.choice(pool, size=n, replace=False)] = True
    return result


def b0(row):
    return -row['inliers'], row['median_px'], row['rank']


def decide(rows, fields):
    if not rows:
        return dict(B0=0, scores={}, status='NO_SOLUTION')
    baseline = min(rows, key=b0)['rank']
    common = np.logical_and.reduce([f['safe'] for f in fields])
    held = common & ~np.logical_or.reduce([f['fit'] for f in fields])
    all_points = common & ~np.logical_or.reduce([f['all'] for f in fields])
    support = {'V-base': [f['base'] for f in fields],
               'V-common': [common]*len(rows), 'V-held': [held]*len(rows),
               'V-all': [all_points]*len(rows), 'V-random': [random_support(common, held)]*len(rows)}
    report = {}
    for version, masks in support.items():
        values = []
        for f, mask, row in zip(fields, masks, rows, strict=True):
            n = int(mask.sum())
            blocks = len(np.unique(BLOCKS[mask]))
            d = float(np.median(f['errors'][mask])) if n >= 32 and blocks >= 4 else None
            values.append(dict(rank=row['rank'], windows=n, blocks=blocks, mask=array_sha(mask),
                               block_counts=np.bincount(BLOCKS[mask], minlength=16).tolist(), d=d))
        enough = all(v['d'] is not None for v in values)
        winner = min(zip(values, rows), key=lambda vr: (vr[0]['d'], b0(vr[1])))[0]['rank'] if enough else baseline
        report[version] = dict(evidence=enough, rank=winner, candidates=values)
    return dict(B0=baseline, scores=report, status='SOLVED')


def reject(result, threshold, singleton=True):
    if not result['B0']:
        return 'NO_SOLUTION', None
    score = result['scores']['V-held']
    if singleton and len(score['candidates']) != 1:
        return 'NOT_TRIGGERED', result['B0']
    if not score['evidence']:
        return 'INSUFFICIENT_EVIDENCE', result['B0']
    selected, = (s for s in score['candidates'] if s['rank'] == result['B0'])
    return ('REJECTED', None) if threshold is not None and selected['d'] > threshold else ('RETURNED', result['B0'])
