"""Post-selection diagnostic of color continuity at identical, shared UV edges."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


def samples(image, uv):
    # Pixel centres at (i + .5) / size. USD's v increases up the image.
    xy = (uv * [image.shape[1], -image.shape[0]] + [-.5, image.shape[0] - .5])
    base = np.floor(xy).astype(np.int32)
    if (base < 0).any() or (base + 1 >= image.shape[:2][::-1]).any():
        raise ValueError("Assigned source outside UV image")
    x, y = base.T
    u, v = (xy - base).T[:, :, None]
    return ((1-u) * (1-v) * image[y, x] + u * (1-v) * image[y, x+1] +
            (1-u) * v * image[y+1, x] + u * v * image[y+1, x+1])


def probe(display, mesh_path):
    with np.load(display / "atlas_final/layout.npz") as layout:
        uv, faces, source = (layout[k] for k in ("uv", "faces", "labels"))
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if not np.array_equal(faces, np.asarray(mesh.triangles)):
        raise ValueError("Triangle indexing differs from layout")
    points = np.asarray(mesh.vertices)
    normals = np.asarray(mesh.compute_triangle_normals().triangle_normals)
    # Pair each manifold edge with its two incident triangles, in either direction.
    u0 = faces.reshape(-1).astype(np.int64)
    u1 = np.roll(faces, -1, axis=1).reshape(-1)
    keys = np.minimum(u0, u1) * len(points) + np.maximum(u0, u1)
    idx = np.argsort(keys)
    start = np.flatnonzero(np.r_[True, np.diff(keys[idx]) != 0])
    start = start[np.diff(np.r_[start, len(idx)]) == 2]
    side = np.column_stack([idx[start], idx[start+1]])
    tri = side // 3
    chosen = source[tri]
    consistent = np.sum(normals[tri[:, 0]] * normals[tri[:, 1]], axis=1) >= np.cos(np.deg2rad(20))
    assigned = (chosen >= 0).all(axis=1)
    seam = consistent & assigned & (chosen[:, 0] != chosen[:, 1])
    side = side[seam]
    n = side[:, 0]
    length = np.linalg.norm(points[u0[n]] - points[u1[n]], axis=1)
    mid = (uv + np.roll(uv, -1, axis=1)).reshape(-1, 2)[side] * .5
    result = dict(manifold_edges=len(start), assigned_nearly_coplanar=int((assigned & consistent).sum()),
                  source_switch_edges=len(side), total_length_m=float(length.sum()), arms={},
                  method=("After selection. Midpoint of each common manifold edge with both faces assigned, "
                          "sources different and angle between normals <=20 degrees. Bilinear level-0 texture. "
                          "Mean absolute RGB channel difference in encoded 8-bit values. No visibility or tone map. "
                          "This is a seam diagnostic and is not used for ranking."))
    for name in ('M-GS-old', 'M-GS-new', 'M-RGB'):
        path = display / name / 'appearance.png'
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        delta = abs(samples(image, mid[:, 0]) - samples(image, mid[:, 1])).mean(axis=1)
        result['arms'][name] = dict(length_weighted_mae=float(np.average(delta, weights=length)),
                                    midpoint_median=float(np.median(delta)), midpoint_p90=float(np.percentile(delta, 90)),
                                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("display", "mesh", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    a.output.write_text(json.dumps(probe(a.display, a.mesh), indent=2, allow_nan=False) + '\n')
