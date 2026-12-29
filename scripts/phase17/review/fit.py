"""Recover the original observation ordering and three native point-index sets."""
import cv2
import numpy as np
from .commons import K, array_sha


def refilter(raw, tool):
    if tool == 'SIFT':
        return raw.astype('<f8')
    assert tool == 'X'
    seen_q, seen_ref, accepted = set(), set(), []
    keys = np.floor(raw[:, :4] + .5).astype(int)
    for index in np.argsort(-raw[:, 4], kind='stable'):
        x, y, u, v = keys[index]
        if not (0 <= x < 640 and 0 <= u < 640 and 0 <= y < 480 and 0 <= v < 480):
            continue
        q, ref = x + 640*y, u + 640*v
        if q in seen_q or ref in seen_ref:
            continue
        accepted.append(index)
        seen_q.add(q)
        seen_ref.add(ref)
        if len(accepted) == 2048:
            break
    return raw[accepted].astype('<f8')


def estimate(raw, depth, ref, tool):
    pts = refilter(raw, tool)
    xy = np.floor(pts[:, 2:4] + .5).astype(int)
    ids = np.flatnonzero(((xy >= 0) & (xy < [640, 480])).all(axis=1))
    d = depth[xy[ids, 1], xy[ids, 0]]
    ids = ids[(d > 0) & np.isfinite(d)]
    d = depth[xy[ids, 1], xy[ids, 0]]
    rays = np.column_stack([pts[ids, 2:4], np.ones(len(ids))]) @ np.linalg.inv(K).T
    xyz = (rays * d[:, None]) @ ref[:3, :3].T + ref[:3, 3]
    observed = pts[ids, :2] - K[:2, 2] + K[:2, 2]
    sets = {'valid': ids, 'initial': np.array([], int), 'final': np.array([], int)}
    row = dict(matches=len(pts), depth=len(ids), points_sha=array_sha(pts))
    if len(pts) < 12:
        status = 'INSUFFICIENT_MATCHES'
    elif len(ids) < 12:
        status = 'INSUFFICIENT_DEPTH_MATCHES'
    else:
        cv2.setRNGSeed(13)
        ok, r, t, ix = cv2.solvePnPRansac(xyz, observed, K, None, iterationsCount=1000,
                                confidence=.999, reprojectionError=3., flags=cv2.SOLVEPNP_EPNP)
        if not ok or ix is None:
            status = 'RANSAC_FAILED'
        else:
            ix = ix.flatten()
            sets['initial'] = ids[ix]
            row['ransac_inliers'] = len(ix)
            if len(ix) < max(12, len(ids)/4):
                status = 'INSUFFICIENT_RANSAC_INLIERS'
            else:
                r, t = cv2.solvePnPRefineLM(xyz[ix], observed[ix], K, None, r, t)
                rot = cv2.Rodrigues(r)[0]
                projected = cv2.projectPoints(xyz, r, t, K, None)[0].reshape(-1, 2)
                err = np.linalg.norm(projected - observed, axis=1)
                final = (xyz @ rot[2] + t[2, 0] > 0) & (err <= 3.)
                sets['final'] = ids[final]
                n = int(final.sum())
                row.update(inliers=n, inlier_fraction=n/len(ids))
                if n < max(12, len(ids)/4):
                    status = 'INSUFFICIENT_REFINED_INLIERS'
                else:
                    status = 'SOLVED'
                    c2w = np.eye(4)
                    c2w[:3, :3] = rot.T
                    c2w[:3, 3] = (-rot.T @ t).ravel()
                    row.update(estimate_c2w=c2w.tolist(), median_px=float(np.median(err[final])))
    row['status'] = status
    row['index_sha'] = array_sha(ids.astype('<i4'))
    row['indices_sha'] = {name: array_sha(v.astype('<i4')) for name, v in sets.items()}
    row['uv_sha'] = {name: array_sha(pts[v, :2]) for name, v in sets.items()}
    q = {name: pts[v, :2] for name, v in sets.items()}
    return row, q, sets
