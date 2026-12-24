"""One optional exploration. Select 36 stations from 72 charged shared, high-only depth readings."""
from pathlib import Path
import argparse

import cv2
import numpy as np
from scipy.spatial import ConvexHull

from scripts.phase12.runtime import read, sha, write


def points_on_floor(observations, k):
    hull = []
    for pose, image in observations:
        hull.append(pose[None,:2,3])
        v,u = np.where(image > 0)
        if not len(v):
            continue
        rays = np.stack([(u-k[0,2])/k[0,0],(v-k[1,2])/k[1,1],np.ones_like(u)],axis=1)
        xy = (rays*(image[v,u,None]/5000.)) @ pose[:2,:3].T + pose[:2,3]
        hull.append(xy[ConvexHull(xy).vertices] if np.linalg.matrix_rank(xy-xy[0]) > 1 else xy)
    xy = np.concatenate(hull)
    region = ConvexHull(xy)
    lo = np.ceil(region.min_bound*10).astype(int)
    hi = np.floor(region.max_bound*10).astype(int)
    grid = np.mgrid[lo[0]:hi[0]+1,lo[1]:hi[1]+1].reshape(2,-1).T*.1
    inside = np.all(grid @ region.equations[:,:2].T + region.equations[:,2] <= 1.e-10,axis=1)
    return np.vstack([np.column_stack((grid[inside],np.full(int(inside.sum()),z))) for z in (0,.1,.2)])


def project(points, pose, k, far):
    local = (points-pose[:3,3]) @ pose[:3,:3]
    z = local[:,2]
    uv = local[:,:2]/np.maximum(z[:,None], .01)*np.diag(k)[:2]+k[:2,2]
    keep = np.flatnonzero((z >= .5) & (z <= far) & (uv[:,0] >= -.5) & (uv[:,0] < 639.5)
                          & (uv[:,1] >= -.5) & (uv[:,1] < 479.5))
    return keep, z[keep], np.rint(uv[keep]).astype(int)


def propose(build, depth, prereg, out):
    cv2.setNumThreads(1)
    poses = read(build)
    k = np.asarray(poses["K"])
    by_id = {r["id"]:r for r in poses["frames"]}
    files = sorted(depth.glob("*.png"))
    if len(files) != 72 or any(not p.stem.endswith("_h140") for p in files):
        raise ValueError("The selector must see exactly 72 charged high stations")
    scouts = {by_id[p.stem]["site"] for p in files}
    options = [r for r in poses["frames"] if r["height_m"] == .18 and r["site"] not in scouts]
    if len(options) != 290:
        raise ValueError("Wrong remaining pool")
    reads = [(np.array(by_id[p.stem]["c2w"]),cv2.imread(str(p),-1)) for p in files]
    points = points_on_floor(reads,k)
    agree, free = np.zeros((2,len(points)),dtype="i4")
    for pose,image in reads:
        hit,z,uv = project(points, pose, k, 6.)
        if not len(hit):
            continue
        measured = image[uv[:,1],uv[:,0]]/5000.
        agree[hit] += np.abs(measured-z) <= .05
        free[hit] += measured-z > .05
    unknown = (agree < 3) & ((agree > 0) | (free < 3))
    pool = points[unknown]
    weights = np.zeros((len(options),len(pool)))
    for i,row in enumerate(options):
        hit,z,_ = project(pool,np.asarray(row["c2w"]),k,3.)
        weights[i,hit] = 1./z
    membership, steps = set(), []
    occupancy = np.zeros(len(pool))
    for _ in range(36):
        score = weights @ (1./(1+occupancy))
        i = int(np.argmax(score))
        name = options[i]["site"]
        if name in membership or score[i] <= 0:
            raise RuntimeError("Exhausted candidates")
        membership.add(name)
        steps.append(dict(site=name, gain=float(score[i]), in_frustum=int((weights[i] > 0).sum()),
                          first_cover=int(((weights[i] > 0) & (occupancy == 0)).sum())))
        occupancy += weights[i] > 0
        weights[i] = 0.
    chosen = [r["id"] for r in poses["frames"] if (r["site"] in membership) == (r["height_m"] == .18)]
    if len(chosen) != 362 or not {p.stem for p in files} <= set(chosen):
        raise ValueError("Shared cost missing from selection")
    write(out/"groups.json",dict(G36=chosen))
    write(out/"selection.json",dict(steps=steps, voxels=len(points), unknown=len(pool),
                                  precommit=sha(prereg), scout_depth={p.stem:sha(p) for p in files},
                                  eligible_low=len(options), build=sha(build)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("build","depth","prereg","out"):
        cli.add_argument(field,type=Path)
    propose(**vars(cli.parse_args()))
