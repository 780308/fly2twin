#!/usr/bin/env python3
"""Bundle aligned static Truck meshes and reference rays for Isaac Sim."""

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from mesh_sweep import input_paths, inputs, read, sha, write
from score_assets import sim3_components


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assets, out = args.assets.resolve(), args.output.resolve()
    out.mkdir(exist_ok=True)
    card = read(assets / "run.json")
    work = Path(card["work_root"])
    paths, ids, _, dev, poses, k, depth, _, _ = inputs(work)
    row = card["variants"]["base_60k"]
    mesh_path = Path(row["collision"]["file"])
    visual_path = Path(row["surface"]["file"])
    if sha(mesh_path) != row["collision"]["sha256"] or sha(visual_path) != row["surface"]["sha256"]:
        raise ValueError("simulation mesh identity changed")
    xform = np.array(read(paths["alignment"])["work_to_gt_final"])
    scale, rotate, translate = sim3_components(xform)
    if sha(paths["alignment"]) != card["inputs"][str(paths["alignment"])]:
        raise ValueError("simulation alignment identity changed")
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    visual = o3d.io.read_triangle_mesh(str(visual_path))
    v, vv = np.asarray(mesh.vertices), np.asarray(visual.vertices)
    f, ff = np.asarray(mesh.triangles), np.asarray(visual.triangles)
    if v.shape != vv.shape:
        raise ValueError("visual/collider vertex counts differ")
    _, vertex_order = cKDTree(vv).query(v)
    if len(np.unique(vertex_order)) != len(v) or not np.array_equal(vertex_order[f], ff):
        raise ValueError("visual/collider geometric correspondence is not bijective")
    vv = vv[vertex_order]
    scan = scale * v @ rotate.T + translate
    minimum, maximum = scan.min(0), scan.max(0)
    origin = np.array([(minimum[0] + maximum[0]) / 2, (minimum[1] + maximum[1]) / 2, minimum[2]])
    local, colored = (scan - origin).astype("f4"), (scale * vv @ rotate.T + translate - origin).astype("f4")
    delta = float(np.max(np.linalg.norm(local - colored, axis=1)))
    if delta > 1e-4:
        raise ValueError(f"visual/collider offset {delta} m")
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    transformed = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(local), o3d.utility.Vector3iVector(f))
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(transformed))
    height, width = depth.shape[-2:]
    y, x = np.mgrid[8:height-8:8, 8:width-8:8]
    records = []
    for index in dev[:10:3]:
        cam, cam_k = poses[index], k[index]
        ray_d = np.stack(((x - cam_k[0, 2]) / cam_k[0, 0], (y - cam_k[1, 2]) / cam_k[1, 1], np.ones_like(x)),
                         axis=-1).reshape(-1, 3) @ cam[:3, :3].T @ rotate.T
        ray_d = ray_d / np.linalg.norm(ray_d, axis=1, keepdims=True)
        ray_o = cam[:3, 3] @ rotate.T * scale + translate - origin
        ray = np.c_[np.broadcast_to(ray_o, ray_d.shape), ray_d].astype("f4")
        results = scene.cast_rays(o3d.core.Tensor(ray))
        distances, normals = results["t_hit"].numpy(), results["primitive_normals"].numpy()
        good = np.flatnonzero(np.isfinite(distances) & (distances > .05) & (distances < 25) &
                              ((normals * ray_d).sum(1) < -.25))
        misses = np.flatnonzero(~np.isfinite(distances))
        for group, n in ((good, 3), (misses, 2)):
            if len(group) < n:
                raise ValueError("insufficient reference rays in one view")
            for at in group[np.linspace(len(group) * .15, len(group) * .85, n).astype(int)]:
                r = ray[at]
                records.append({"id": len(records), "frame_id": int(ids[index]), "pixel_uv": [int(x.flat[at]), int(y.flat[at])],
                                "origin": r[:3].tolist(), "direction": r[3:].tolist(), "max_distance_m": 30.0,
                                "expected_hit": bool(np.isfinite(distances[at])),
                                "expected_distance_m": float(distances[at]) if np.isfinite(distances[at]) else None})
    np.savez(out / "mesh_payload.npz", visual_vertices=colored, collision_vertices=local, faces=f.astype("i4"),
             colors=np.asarray(visual.vertex_colors)[vertex_order].astype("f4"))
    write(out / "mesh_payload.json", {"source_visual": str(visual_path), "source_visual_sha256": sha(visual_path),
          "source_collision": str(mesh_path), "source_collision_sha256": sha(mesh_path),
          "vertices": len(v), "triangles": len(f),
          "source_frame": "D work coordinates", "usd_frame": "official scan-oriented aligned units, local origin",
          "stage_meters_per_unit": 1.0, "stage_up_axis": "Z", "stage_gravity": "test convention",
          "scan_origin_m": origin.tolist(), "work_to_scan": xform.tolist(),
          "work_to_scan_scale": scale, "visual_collision_max_vertex_delta_m": delta,
          "stage_bounds": [local.min(0).tolist(), local.max(0).tolist()],
          "payload_sha256": sha(out / "mesh_payload.npz"), "rays": records,
          "scope": "static query in benchmark-aligned coordinates; physical gravity and navigation unverified"})


if __name__ == "__main__":
    main()
