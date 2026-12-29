"""Dense geometry-aware comparison. Coordinates and all pixel support are explicit."""

from hashlib import sha256
from time import perf_counter
import cv2
import numpy as np

Y, X = np.mgrid[16:465:8, 16:625:8].reshape(2, -1)
TILE = X // 160 + 4 * (Y // 120)
YY, XX = np.mgrid[:480, :640]
CELL = (YY // 4 * 160 + XX // 4) * 8
DISK = (np.arange(-3, 4)[:, None] ** 2 + np.arange(-3, 4) ** 2 <= 9).astype("u1")
METHODS = ("V-base", "V-common", "V-held", "V-all", "V-random")


def digest(a):
    return sha256(a.tobytes()).hexdigest()


def window_sum(a, r=9):
    s = cv2.integral(a.astype(np.float64, copy=False))
    return s[Y + r, X + r] + s[Y - r, X - r] - s[Y - r, X + r] - s[Y + r, X - r]


def describe(rgb, query=False):
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 640x480 RGB8")
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    dx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    dy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    bins = np.floor((np.arctan2(dy, dx) % (2 * np.pi)) * (4 / np.pi)).astype(int) % 8
    hist = np.bincount(
        (CELL + bins).ravel(), weights=np.hypot(dx, dy).ravel(), minlength=120 * 160 * 8
    ).reshape(120, 160, 8)
    block = np.lib.stride_tricks.sliding_window_view(hist, (4, 4), axis=(0, 1))
    h = block[Y // 4 - 2, X // 4 - 2].transpose(0, 2, 3, 1).reshape(len(X), 128)
    norm = h.sum(axis=1, keepdims=True)
    desc = np.sqrt(h / np.where(norm > 0, norm, 1.0))
    if not query:
        return desc
    var = window_sum(gray**2, 8) / 256 - (window_sum(gray, 8) / 256) ** 2
    return desc, var >= 25


def risk(z):
    valid = np.isfinite(z) & (z >= 0.05)
    depth = np.where(valid, z, 0.0).astype(np.float64)
    lo = cv2.erode(depth, None, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    hi = cv2.dilate(depth, None, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return valid, (lo == 0) | ((hi - lo) > 0.02 + 0.01 * depth)


def clear(uv):
    xy = np.floor(np.asarray(uv).reshape(-1, 2) + 0.5).astype(int)
    x, y = xy.T
    inside = (x >= 0) & (x < 640) & (y >= 0) & (y < 480)
    mask = np.zeros((480, 640), np.uint8)
    mask[y[inside], x[inside]] = 1
    return window_sum(cv2.dilate(mask, DISK)) == 0


def random_equal(common, held):
    rng = np.random.default_rng(17051)
    keep = np.zeros_like(common)
    for i in range(16):
        group = TILE == i
        ids = np.flatnonzero(common & group)
        keep[rng.choice(ids, size=int((held & group).sum()), replace=False)] = True
    return keep


def masks(candidates, half=-1):
    common = np.logical_and.reduce([a["safe"] for a in candidates])
    if half >= 0:
        inside = ((X - 9) // 160 == (X + 8) // 160) & ((Y - 9) // 120 == (Y + 8) // 120)
        common = common & inside & (((X // 160 + Y // 120) % 2) != half)
    held = common & np.logical_and.reduce([a["clear"] for a in candidates])
    all_out = common & np.logical_and.reduce([a["unused"] for a in candidates])
    return {
        "V-common": common,
        "V-held": held,
        "V-all": all_out,
        "V-random": random_equal(common, held),
    }


def summarize(dist, mask):
    n = int(mask.sum())
    cells = int(np.count_nonzero(np.bincount(TILE[mask], minlength=16)))
    return dict(
        n=n,
        cells=cells,
        d=float(np.median(dist[mask])) if n >= 32 and cells >= 4 else None,
        mask=digest(mask),
    )


def compare(candidates, half=-1):
    if not candidates:
        return {}
    start = perf_counter()
    scope = masks(candidates, half)
    result = {}
    for method in ("V-common",) if half >= 0 else METHODS:
        entries = [
            summarize(a["distance"], a["base"] if method == "V-base" else scope[method])
            for a in candidates
        ]
        result[method] = entries
    if half < 0 and "InLoc" in candidates[0]:
        result["InLoc"] = [a["InLoc"] for a in candidates]
    return dict(scores=result, seconds=perf_counter() - start)


def measure(query, rgb, z, fit, all_uv, external=None):
    start = perf_counter()
    desc, texture = query
    valid, edge = risk(z)
    geometry = window_sum(~valid) == 0
    safe = window_sum(edge) == 0
    distance = np.linalg.norm(desc - describe(rgb), axis=1)
    base = geometry & texture
    clear_fit = clear(fit)
    unused = clear(all_uv)
    record = dict(
        rgb=digest(rgb),
        z=digest(z),
        hit=digest(valid),
        edge=digest(edge),
        fit=digest(clear_fit),
        unused=digest(unused),
        dist=digest(distance),
        pixels=int(valid.sum()),
        far=int((valid & (z > 10)).sum()),
        boundary=int(edge.sum()),
        texture=int(texture.sum()),
        geometric=int(geometry.sum()),
        base=int(base.sum()),
        safe=int((texture & safe).sum()),
        held=int((texture & safe & clear_fit).sum()),
        all_out=int((texture & safe & unused).sum()),
        score_s=perf_counter() - start,
    )
    obj = dict(
        distance=distance,
        base=base,
        safe=texture & safe,
        clear=clear_fit,
        unused=unused,
        record=record,
    )
    if external:
        scorer, prepared = external
        tick = perf_counter()
        ref = scorer.score(prepared, rgb, valid)
        record.update(
            inloc_s=perf_counter() - tick,
            inloc_reason=ref.reason,
            inloc_dist=digest(ref.distances),
            inloc_centers=digest(ref.centers_xy),
        )
        obj["InLoc"] = dict(
            n=int(ref.valid_centers),
            cells=int(ref.occupied_tiles),
            d=ref.median_distance
            if ref.valid_centers >= 32 and ref.occupied_tiles >= 4
            else None,
        )
        obj["phow"] = ref.distances
        obj["centers"] = ref.centers_xy
    return obj
