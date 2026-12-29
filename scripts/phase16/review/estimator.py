"""Independent fixed-parameter RANSAC+LM check on original floating-point observations."""
from hashlib import sha256

import cv2
import numpy as np
from .common import K


def depth_samples(points, z):
    uv = points[:, 2:4]
    ij = np.floor(uv + .5).astype(int)
    x, y = ij.T
    ids = np.where((x >= 0) & (x < 640) & (y >= 0) & (y < 480))[0]
    depths = z[y[ids], x[ids]]
    keep = np.isfinite(depths) & (depths > 0)
    return ids[keep], depths[keep]


def verify_z(points, depth, row):
    ids, z = depth_samples(points, depth)
    assert len(ids) == row['depth']
    assert sha256(ids.astype('<i4').tobytes()).hexdigest() == row['index_sha']
    return ids, z


def rerun(points, depth, pose):
    indices, lifted_z = depth_samples(points, depth)
    if len(points) < 12:
        return {'status':'INSUFFICIENT_MATCHES'}
    if len(indices) < 12:
        return {'status':'INSUFFICIENT_DEPTH_MATCHES'}
    observed = points[indices, :2]
    rays = np.column_stack([points[indices, 2:4], np.ones(len(indices))]) @ np.linalg.inv(K).T
    xyz = (rays * lifted_z[:,None]) @ pose[:3, :3].T + pose[:3, 3]
    # Match the source worker's principal-point subtraction and addition rounding.
    observed = (observed - K[:2, 2]) + K[:2, 2]
    cv2.setRNGSeed(13)
    ok, r, t, consensus = cv2.solvePnPRansac(xyz, observed, K, None, iterationsCount=1000,
                    reprojectionError=3., confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or consensus is None:
        return {'status':'RANSAC_FAILED'}
    n = len(consensus)
    if n < max(12, len(indices)/4):
        return {'status':'INSUFFICIENT_RANSAC_INLIERS', 'ransac_inliers':n}
    used = consensus.ravel()
    r, t = cv2.solvePnPRefineLM(xyz[used], observed[used], K, None, r, t)
    uv = cv2.projectPoints(xyz, r, t, K, None)[0].reshape(-1, 2)
    rot = cv2.Rodrigues(r)[0]
    residual = np.linalg.norm(uv-observed, axis=1)
    visible = (xyz @ rot[2] + t[2, 0]) > 0
    err = residual[visible & (residual <= 3.)]
    m = len(err)
    result = dict(inliers=m, ransac_inliers=n, inlier_fraction=m/len(indices))
    if m < max(12, len(indices)/4):
        return dict(status='INSUFFICIENT_REFINED_INLIERS', **result)
    cam = np.eye(4)
    cam[:3, :3] = rot.T
    cam[:3, 3] = (-rot.T @ t).ravel()
    return dict(status='SOLVED', estimate_c2w=cam.tolist(), median_px=float(np.median(err)), **result)


def verify_fit(points, depth, pose, sealed):
    independent = rerun(points, depth, pose)
    for key, value in independent.items():
        other = sealed[key]
        if isinstance(value, str):
            assert value == other, (key, value, other)
        else:
            assert np.allclose(value, other, atol=1e-9, rtol=0), (key, value, other)
