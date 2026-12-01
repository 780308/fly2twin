#!/usr/bin/env python3
"""Evaluate the reloaded D candidate surfaces with fixed scan and camera protocols."""

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from mesh_sweep import input_paths, inputs, read, sha, write, write_csv


SAMPLES = 2_000_000
TAU = 0.005
VOXEL = 0.0025


def sim3_components(matrix):
    scale = np.cbrt(np.linalg.det(matrix[:3, :3]))
    rotation = matrix[:3, :3] / scale
    if (
        scale <= 0
        or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-8)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-8)
        or not np.allclose(matrix[3], (0, 0, 0, 1), atol=1e-12)
    ):
        raise ValueError("alignment is not a proper positive-scale homogeneous Sim(3)")
    return float(scale), rotation, matrix[:3, 3]


def coordinate_audit(matrix, official, poses, mesh, crop_axis):
    scale, rotate, translate = sim3_components(matrix)
    official_scale, official_rotation, official_t = sim3_components(official)
    cameras = poses[:, :3, 3]
    vertices = np.asarray(mesh.vertices)
    moved_cameras = scale * cameras @ rotate.T + translate
    moved_rotation = rotate @ poses[:, :3, :3]
    moved_vertices = scale * vertices @ rotate.T + translate
    check_ids = (0, len(poses) // 2, len(poses) - 1)
    errors = []
    for i in check_ids:
        p_local = (vertices - cameras[i]) @ poses[i, :3, :3]
        moved_local = (moved_vertices - moved_cameras[i]) @ moved_rotation[i]
        errors.append(float(np.abs(moved_local - scale * p_local).max()))
    inv = np.linalg.inv(matrix)
    inv_vertices = moved_vertices @ inv[:3, :3].T + inv[:3, 3]
    if max(errors) > 1e-8 or np.abs(inv_vertices - vertices).max() > 1e-8 or crop_axis != "Z":
        raise ValueError("coordinate transform consistency failed")
    return {"work_to_scan": matrix.tolist(), "work_to_scan_scale": scale, "work_to_scan_rotation": rotate.tolist(),
            "work_to_scan_translation": translate.tolist(), "official_reference_to_scan": official.tolist(),
            "official_reference_to_scan_scale": official_scale, "official_rotation": official_rotation.tolist(),
            "official_translation": official_t.tolist(), "axis_order": "scan point = scale*R@work_point + t",
            "crop_scan_axis": crop_axis, "scan_positive_z_in_work_basis": (rotate.T @ [0, 0, 1]).tolist(),
            "work_axis_status": "arbitrary reconstruction axes; scan Z crop axis recorded; no physical gravity surveyed",
            "original_coordinates_are_metric": False, "scan_distances_m": "track protocol meters after fixed alignment",
            "camera_vertex_consistency_max": max(errors), "inverse_roundtrip_max_work": float(np.abs(inv_vertices - vertices).max()),
            "scan_vertex_bounds": [moved_vertices.min(0).tolist(), moved_vertices.max(0).tolist()],
            "scan_camera_center_bounds": [moved_cameras.min(0).tolist(), moved_cameras.max(0).tolist()]}


def geometry(mesh, matrix, crop, target_xyz, target_tree, threads):
    o3d.utility.random.seed(42)
    sampled = mesh.sample_points_uniformly(number_of_points=SAMPLES)
    aligned = sampled.transform(matrix)
    cropped = crop.crop_point_cloud(aligned).voxel_down_sample(VOXEL)
    predicted = np.asarray(cropped.points)
    if not len(predicted):
        raise ValueError("mesh has no samples inside frozen scan crop")
    pd = target_tree.query(predicted, workers=threads)[0]
    rd = cKDTree(predicted).query(target_xyz, workers=threads)[0]
    precision_hits, recall_hits = int(np.count_nonzero(pd < TAU)), int(np.count_nonzero(rd < TAU))
    precision, recall = precision_hits / len(pd), recall_hits / len(rd)
    return {"predicted_voxels": len(pd), "scan_voxels": len(rd), "precision_hits": precision_hits,
            "recall_hits": recall_hits, "precision": precision, "recall": recall,
            "fscore": 2 * precision * recall / (precision + recall) if precision + recall else 0,
            "prediction_to_scan_p50_m": float(np.median(pd)), "prediction_to_scan_p90_m": float(np.percentile(pd, 90)),
            "scan_to_prediction_p50_m": float(np.median(rd)), "scan_to_prediction_p90_m": float(np.percentile(rd, 90))}


def cast_rays(mesh, k, poses, ids, train, dev, supported, images, out):
    height, width = supported.shape[1:]
    vv, uu = np.mgrid[:height:4, :width:4]
    rays_shape = uu.shape
    regions = {"full": np.ones(rays_shape, dtype=bool),
               "central_rectangle": (uu > .25 * width) & (uu < .75 * width) & (vv > .25 * height) & (vv < .75 * height),
               "upper_strip": vv < .25 * height, "lower_strip": vv >= .75 * height}
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    samples = {index: nth for nth, index in enumerate(train)}
    rows, panels = [], []
    for index in [*train[::max(1, len(train) // 8)], *dev]:
        ki, c2w = k[index], poses[index]
        direc = np.stack(((uu - ki[0, 2]) / ki[0, 0], (vv - ki[1, 2]) / ki[1, 1], np.ones(rays_shape)), axis=-1)
        rays = np.concatenate((np.broadcast_to(c2w[:3, 3], direc.shape), direc @ c2w[:3, :3].T), axis=-1).astype("f4")
        z = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        hit = np.isfinite(z) & (z > 0)
        bounded = hit & (z > 0.3) & (z < 4.0)
        depth = supported[samples[index], ::4, ::4] if index in samples else None
        for region, selector in regions.items():
            overlap = selector & hit & (depth > 0) if depth is not None else np.zeros(rays_shape, dtype=bool)
            rows.append({"frame_id": int(ids[index]), "split": "train" if index in samples else "development",
                         "region": region, "rays": int(selector.sum()), "hits": int((selector & hit).sum()),
                         "hits_in_depth_band": int((selector & bounded).sum()), "train_supported_overlap": int(overlap.sum()),
                         "train_overlap_median_abs_z_work": float(np.median(np.abs(z[overlap] - depth[overlap])))
                         if overlap.any() else ""})
        if index in dev[::max(1, len(dev) // 4)]:
            rgb = cv2.imread(str(images[index]))
            rgb = cv2.resize(rgb, (uu.shape[1] * 2, uu.shape[0] * 2))
            depthcolor = cv2.applyColorMap(np.uint8(np.where(hit, np.minimum(z, 4) / 4, 0) * 255), cv2.COLORMAP_TURBO)
            depthcolor[~hit] = 0
            panel = np.hstack((rgb, cv2.resize(depthcolor, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)))
            cv2.putText(panel, f"{ids[index]} | RGB / visible triangle hits", (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(panel)
    if not cv2.imwrite(str(out / "raycast.jpg"), np.vstack(panels)):
        raise IOError(out)
    write_csv(out / "rays.csv", rows)
    dev_stats = {}
    for region in regions:
        selected = [r for r in rows if r["region"] == region and r["split"] == "development"]
        hits, total, band = (sum(r[field] for r in selected) for field in ("hits", "rays", "hits_in_depth_band"))
        dev_stats[region] = {"hits": hits, "rays": total, "hit_fraction": hits / total, "hits_in_depth_band": band}
    return dev_stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    assets, out = args.assets.resolve(), args.output.resolve()
    out.mkdir()
    card = read(assets / "run.json")
    if "total_elapsed_seconds" not in card:
        raise ValueError("mesh sweep must finish before scoring")
    work = Path(card["work_root"])
    _, ids, train, dev, poses, k, _, _, images = inputs(work)
    paths = input_paths(work)
    gt = paths["ground_truth"]
    align = read(paths["alignment"])
    for file, key in ((gt / "Truck.ply", "gt_sha256"), (gt / "Truck.json", "crop_sha256"),
                      (paths["fuse"] / "initial.npz", "fuse_sha256")):
        if sha(file) != align[key]:
            raise ValueError(f"historical geometry identity changed: {file}")
    if sha(paths["alignment"]) != card["inputs"][str(paths["alignment"])]:
        raise ValueError("frozen transform change")
    matrix = np.array(align["work_to_gt_final"])
    official = np.loadtxt(gt / "Truck_trans.txt")
    supported = np.load(assets / "supported_depth.npy", mmap_mode="r")
    if sha(assets / "supported_depth.npy") != card["support_counts"]["depth_cache_sha256"]:
        raise ValueError("support cache fingerprint mismatch")
    crop = o3d.visualization.read_selection_polygon_volume(str(gt / "Truck.json"))
    cloud = o3d.io.read_point_cloud(str(gt / "Truck.ply"))
    target = crop.crop_point_cloud(cloud).voxel_down_sample(VOXEL)
    target_xyz = np.asarray(target.points)
    target_tree = cKDTree(target_xyz)
    result = {"scope": "static surface raycast and one frozen scan alignment",
              "frozen_alignment_sha256": sha(paths["alignment"]), "driver_sha256": sha(Path(__file__)),
              "threshold_strict_m": TAU, "voxel_down_sample_m": VOXEL, "area_uniform_samples_per_mesh": SAMPLES,
              "seed": 42, "source": str(assets), "open3d": o3d.__version__, "score": {}}
    variants = {name + "_raw": desc["raw_mesh"] for name, desc in card["volumes"].items()}
    variants.update({name: desc["collision"] for name, desc in card["variants"].items()})
    flat = []
    for name, identity in variants.items():
        start = time.perf_counter()
        print(f"Scoring {name}", flush=True)
        path = Path(identity["file"])
        if sha(path) != identity["sha256"]:
            raise ValueError(f"mesh fingerprint changed: {path}")
        mesh = o3d.io.read_triangle_mesh(str(path))
        if (len(mesh.vertices), len(mesh.triangles)) != (identity["vertices"], identity["triangles"]):
            raise ValueError(f"topology changed on independent reload: {path}")
        if name == "base_120k":
            write(out / "coordinates.json", coordinate_audit(matrix, official, poses, mesh, crop.orthogonal_axis))
        sub = out / name
        sub.mkdir()
        numeric = geometry(mesh, matrix, crop, target_xyz, target_tree, threads=6)
        rays = cast_rays(mesh, k, poses, ids, train, dev, supported, images, sub)
        result["score"][name] = {"reloaded": identity, "geometry": numeric, "development_rays": rays,
                                 "elapsed_s": time.perf_counter() - start}
        row = {"candidate": name, "triangles": identity["triangles"], "vertices": identity["vertices"],
               "components": identity["components"], "boundary_edges": identity["boundary_edges"],
               "nonmanifold_edges": identity["nonmanifold_edges"], "degenerate": identity["degenerate"], **numeric}
        row.update({f"dev_{region}_hits": v["hits"] for region, v in rays.items()})
        row.update({f"dev_{region}_rays": v["rays"] for region, v in rays.items()})
        flat.append(row)
        write(out / "summary.json", result)
        write_csv(out / "comparison.csv", flat)
        print(f"{name} F={numeric['fscore']:.5f}, {rays['full']['hits']}/{rays['full']['rays']} dev hits", flush=True)


if __name__ == "__main__":
    main()
