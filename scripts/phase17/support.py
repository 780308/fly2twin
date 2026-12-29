"""Re-estimate on anonymous correspondences. Indices always point into filtered matches."""

from hashlib import sha256
from time import perf_counter
import gzip
import json
import cv2
import numpy as np

from scripts.phase14.localize.pnp import lift, enough
from .components.geometry import meshloc_score

K = np.array([[420.0, 0, 319.5], [0, 420.0, 239.5], [0, 0, 1.0]])


def digest(array):
    return sha256(array.tobytes()).hexdigest()


def parity(uv):
    return ((uv[:, 0] // 160 + uv[:, 1] // 120) % 2).astype(int)


def fit(points, depth, camera, half=-1):
    start = perf_counter()
    keep = np.ones(len(points), bool) if half < 0 else parity(points[:, :2]) == half
    ids, world = lift(points[:, 2:4], depth, K, camera)
    valid = keep[ids]
    ids, world = ids[valid], world[valid]
    uv = points[ids, :2]
    image = (uv - K[:2, 2]) + K[:2, 2]
    row = dict(
        matches=int(keep.sum()),
        depth=len(ids),
        index_sha=digest(ids.astype("<i4")),
        valid=ids.tolist(),
        initial=[],
        final=[],
        xy=uv.tolist(),
    )

    def done(status):
        row.update(status=status, replay_s=perf_counter() - start)
        return row

    if row["matches"] < 12:
        return done("INSUFFICIENT_MATCHES")
    if len(ids) < 12:
        return done("INSUFFICIENT_DEPTH_MATCHES")
    cv2.setRNGSeed(13)
    try:
        ok, r, t, consensus = cv2.solvePnPRansac(
            world,
            image,
            K,
            None,
            flags=cv2.SOLVEPNP_EPNP,
            iterationsCount=1000,
            reprojectionError=3.0,
            confidence=0.999,
        )
        if not ok or consensus is None:
            return done("RANSAC_FAILED")
        first = consensus.ravel()
        row.update(initial=ids[first].tolist(), ransac_inliers=len(first))
        if not enough(len(first), len(ids)):
            return done("INSUFFICIENT_RANSAC_INLIERS")
        r, t = cv2.solvePnPRefineLM(world[first], image[first], K, None, r, t)
        projected = cv2.projectPoints(world, r, t, K, None)[0].reshape(-1, 2)
        rot = cv2.Rodrigues(r)[0]
    except cv2.error:
        return done("OPENCV_SOLVER_ERROR")
    if not all(np.isfinite(a).all() for a in (projected, rot, t)):
        return done("NONFINITE_POSE")
    residual = np.linalg.norm(projected - image, axis=1)
    positive = (world @ rot[2] + t[2, 0]) > 0
    final = positive & (residual <= 3.0)
    n = int(final.sum())
    row.update(final=ids[final].tolist(), inliers=n, inlier_fraction=n / len(ids))
    if not enough(n, len(ids)):
        return done("INSUFFICIENT_REFINED_INLIERS")
    pose = np.eye(4)
    pose[:3, :3] = rot.T
    pose[:3, 3] = (-rot.T @ t).ravel()
    ticks = perf_counter()
    xy = uv[final]
    inside = xy[((xy >= 0) & (xy < [640, 480])).all(axis=1)]
    geo = len(np.unique(np.floor(inside / 16), axis=0))
    middle = perf_counter()
    mesh = meshloc_score(uv, np.where(positive, residual**2, np.inf))
    end = perf_counter()
    row.update(
        estimate_c2w=pose.tolist(),
        median_px=float(np.median(residual[final])),
        geo=geo,
        mesh=mesh,
        geo_s=middle - ticks,
        mesh_s=end - middle,
    )
    return done("SOLVED")


def main():
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    with np.load("/input/arrays.npz", allow_pickle=False) as data:
        points, counts, slots, poses, z, halves = [
            data[k] for k in ("points", "counts", "slots", "poses", "z", "halves")
        ]
        np.testing.assert_array_equal(data["K"], K)
    if (
        sum(counts) != len(points)
        or (counts < 0).any()
        or len(slots) != len(counts)
        or z.shape != (len(poses), 480, 640)
        or poses.shape[1:] != (4, 4)
        or not np.isfinite(points).all()
        or not (0 <= slots.min() <= slots.max() < len(z))
    ):
        raise ValueError("Invalid opaque arrays")
    start = 0
    with gzip.open("/output/support.jsonl.gz", "wt", compresslevel=2) as out:
        for n, j, split in zip(counts, slots, halves, strict=True):
            rows = [
                fit(points[start : start + n], z[j], poses[j], h)
                for h in ((-1, 0, 1) if split else (-1,))
            ]
            out.write(json.dumps(rows, separators=(",", ":"), allow_nan=False) + "\n")
            start += n


if __name__ == "__main__":
    main()
