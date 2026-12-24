"""Post-hoc evaluator. Trace raw reference points into one arm's measured depth and retained surface."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from scripts.phase12.runtime import read, sha, write
from scripts.phase13.support_audit import X, Y, UV
from .quality import table


def trace(raw, rows, xyz):
    # The six mutually exclusive categories sum to 362 for *each* point. Tolerance is axial.
    counts = np.zeros((len(xyz), 9), dtype="u2")
    for item in rows:
        depth = raw/item["depth"]
        if sha(depth) != item["sha256"]["depth"]:
            raise ValueError("Depth provenance")
        image = cv2.imread(str(depth), cv2.IMREAD_UNCHANGED)
        p = np.array(item["c2w"])
        k = np.array(item["K"])
        local = (xyz-p[:3,3]) @ p[:3,:3]
        z = local[:,2]
        uv = local[:,:2]/np.maximum(z[:,None], 1.e-10)*np.diag(k)[:2]+k[:2,2]
        inside = ((z > 0) & (uv[:,0] >= -.5) & (uv[:,0] < 639.5)
                  & (uv[:,1] >= -.5) & (uv[:,1] < 479.5))
        within = (z >= .5) & (z <= 6.)
        counts[:,0] += ~inside
        counts[:,1] += inside & ~within
        ids = np.flatnonzero(inside & within)
        u,v = np.rint(uv[ids]).astype(int).T
        d = image[v,u] / 5000.
        present = (d >= .5) & (d <= 6.)
        error = d-z[ids]
        found = present & (np.abs(error) <= .05)
        counts[ids,2] += ~present
        counts[ids,3] += present & (error < -.05)
        counts[ids,4] += present & (error > .05)
        counts[ids,5] += found
        counts[ids,6] += present & (np.abs(error) <= .025)
        counts[ids,7] += present & (np.abs(error) <= .10)
        if item["height_m"] == .18:
            counts[ids,8] += found
    if len(rows) != 362 or not np.all(counts[:,:6].sum(axis=1) == 362):
        raise AssertionError("Non-exclusive construction support")
    return counts


def summarize(count, distance):
    fov,rng,empty,occ,conf,agree,strict,loose,low = count.T
    votes = dict(zip(("outside_fov","outside_range","no_depth","occluded","conflict","support"),
                     map(int, count[:,:6].sum(axis=0))))
    return dict(points=len(agree), never_in_fov=int((fov == 362).sum()),
          never_in_range=int(((fov < 362) & (fov+rng == 362)).sum()),
          no_measured=int(((fov+rng < 362) & (fov+rng+empty == 362)).sum()),
          behind_only=int(((occ > 0) & (conf+agree == 0)).sum()),
          conflict_no_support=int(((conf > 0) & (agree == 0)).sum()),
          weak_support=int(((agree > 0) & (agree < 3)).sum()), multi=int((agree >= 3).sum()),
          conflict3_no_support=int(((conf >= 3) & (agree == 0)).sum()),
          multi_and_conflict3=int(((agree >= 3) & (conf >= 3)).sum()),
          multi_025=int((strict >= 3).sum()), multi_10=int((loose >= 3).sum()),
          low_multi=int((low >= 3).sum()), near_surface=int((distance <= .05).sum()),
          multi_and_near=int(((agree >= 3) & (distance <= .05)).sum()), **votes)


def support(raw, mesh, target, query, out):
    cv2.setNumThreads(1)
    manifest = read(raw/"manifest.json")
    rows = read(query)["frames"]
    pool = {r["id"]: r for r in read(target/"manifest.json")["frames"]}
    xyz, offsets = [], [0]
    records = []
    for row in rows:
        name = row["id"]
        path = target/"z"/(name+".npy")
        if sha(path) != pool[name]["sha256"]["z"] or pool[name]["c2w"] != row["c2w"]:
            raise ValueError("Reference identity")
        p = np.array(row["c2w"])
        z = np.load(path, allow_pickle=False)[Y,X].ravel()
        rays = np.linalg.solve(row["K"],UV.T).T
        points = ((rays * z[:,None]) @ p[:3,:3].T + p[:3,3])
        ok = np.flatnonzero(np.isfinite(z) & (z > 0))
        xyz.append(points[ok])
        offsets.append(offsets[-1]+len(ok))
        records.append(dict(id=name, segment=row["segment"], indices=ok, depth=z[ok]))
    points = np.concatenate(xyz)
    votes = trace(raw,manifest["frames"],points)
    surface = o3d.io.read_triangle_mesh(str(mesh))
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(surface))
    distances = scene.compute_distance(o3d.core.Tensor(points.astype("f4")), nthreads=4).numpy()
    group = manifest["group"]
    reports = []
    arrays = {}
    for i, item in enumerate(records):
        sl = slice(offsets[i],offsets[i+1])
        name = item["id"]
        detail = summarize(votes[sl],distances[sl])
        if sum(list(detail.values())[1:8]) != detail["points"]:
            raise ValueError("Point classes are not a partition")
        reports.append(dict(group=group,id=name,segment=item["segment"],**detail))
        for key, value in (("uv_index",item["indices"]),("z",item["depth"]),("counts",votes[sl]),
                           ("distance",distances[sl])):
            arrays[name+"_"+key] = value
    np.savez_compressed(out/"votes.npz", **arrays)
    table(out/"support.csv",reports)
    write(out/"audit.json", dict(group=group, n=len(points), source=sha(raw/"manifest.json"), mesh=sha(mesh),
        query=sha(query), reference=sha(target/"manifest.json"), votes=sha(out/"votes.npz"),
        summary=summarize(votes,distances), tolerance_m=.05))
    print(group,len(points),summarize(votes,distances))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("raw","mesh","target","query","out"):
        cli.add_argument(key,type=Path)
    support(**vars(cli.parse_args()))
