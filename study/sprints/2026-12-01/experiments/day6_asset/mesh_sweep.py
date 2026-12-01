#!/usr/bin/env python3
"""Integrate frozen D depth and create isolated static-surface candidates."""

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
import open3d as o3d

from recon.geometry.transforms import resize_K
from recon_core import fusion
from scripts.truck.surface_asset import mesh_stats


VOLUMES = {"baseline": (0.025, 0.10), "finer_voxel": (0.020, 0.10), "wider_truncation": (0.025, 0.14)}
VARIANTS = {
    "base_120k": ("baseline", 12, 120000),
    "base_60k": ("baseline", 12, 60000),
    "filter_60faces": ("baseline", 60, 120000),
    "finer_120k": ("finer_voxel", 12, 120000),
    "wider_120k": ("wider_truncation", 12, 120000),
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def write_csv(path, data):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def input_paths(work):
    return {"prepared": work / "data/prepared/D", "fuse": work / "truck/D/fuse/vggt-1b",
            "alignment": work / "truck/D/laser/vggt-1b/summary.json",
            "ground_truth": work / "data/sources/truck_tnt_gt",
            "train_identity": work / "truck/runs/D-vggt-15000/train/identity.json"}


def inputs(work):
    paths = input_paths(work)
    prep, cache = paths["prepared"], paths["fuse"] / "cache"
    split = read(prep / "selection.json")
    manifest = read(prep / "manifest.json")
    identity = read(paths["train_identity"])
    for filename, key in (("manifest.json", "manifest_sha256"), ("selection.json", "selection_sha256"),
                          ("cameras.npz", "cameras_sha256")):
        if sha(prep / filename) != identity[key]:
            raise ValueError(f"historical D identity mismatch: {filename}")
    with np.load(prep / "cameras.npz", allow_pickle=False) as data:
        ids, intrinsics, poses = data["frame_ids"], data["K"], data["c2w"]
    train, dev = np.array(split["train_indices"]), np.array(split["test_indices"])
    if len(train) != 220 or len(dev) != 31 or set(train) & set(dev):
        raise ValueError("expected frozen 220/31 population")
    with np.load(cache / "frames.npz", allow_pickle=False) as data:
        cache_ids = data["frame_ids"]
    if len(set(cache_ids)) != len(cache_ids):
        raise ValueError("cache repeats frame IDs")
    lookup = dict(zip(cache_ids, range(len(cache_ids))))
    train_ix = np.array([lookup[f] for f in ids[train]])
    raw = np.load(cache / "depth_m.npy", mmap_mode="r")
    good = np.load(cache / "good.npy", mmap_mode="r")
    if raw.shape != good.shape or not np.isfinite(raw).all() or not np.allclose(np.linalg.det(poses[:, :3, :3]), 1):
        raise ValueError("invalid D depth/mask/camera arrays")
    depth, valid = raw[train_ix], good[train_ix]
    h, w = depth.shape[1:]
    paths["cache"] = cache
    images = [prep / frame["path"] for frame in manifest["frames"]]
    with (prep / "frame_map.csv").open(newline="") as f:
        frame_rows = list(csv.DictReader(f))
    if [str(i) for i in ids] != [row["frame_id"] for row in frame_rows]:
        raise ValueError("RGB and camera order mismatch")
    for img, row in zip(images, frame_rows):
        if img.resolve() != Path(row["path"]).resolve() or sha(img) != row["image_sha256"]:
            raise ValueError(f"RGB changed: {img}")
    return paths, ids, train, dev, poses, resize_K(intrinsics, w, h, *manifest["resolution"]), depth, valid, images


def make_supported(paths, out, depth, valid, ids, train, poses, k, images):
    h, w = depth.shape[1:]
    rows, columns = (v.ravel() for v in np.mgrid[:h, :w])
    neighbors = fusion.partners(poses[train])
    z = np.lib.format.open_memmap(out / "supported_depth.npy", mode="w+", dtype="f4", shape=depth.shape)
    colors = np.lib.format.open_memmap(out / "train_rgb.npy", mode="w+", dtype="u1", shape=(*depth.shape, 3))
    support_rows = []
    for local, index in enumerate(train):
        _, keep = fusion.supported_points(local, poses[train], k[train], depth, valid, neighbors, rows, columns)
        z[local] = np.where(keep.reshape(h, w), depth[local], 0)
        rgb = cv2.imread(str(images[index]))
        if rgb is None:
            raise ValueError(f"cannot decode {images[index]}")
        colors[local] = cv2.cvtColor(cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        support_rows.append({"frame_id": int(ids[index]), "valid_mask_pixels": int(valid[local].sum()),
                             "support_pixels": int(keep.sum()), "neighbor_count": len(neighbors[local])})
        if local % 40 == 0:
            print(f"Joint support mask: {local + 1}/{len(train)}", flush=True)
    z.flush()
    colors.flush()
    write_csv(out / "support.csv", support_rows)
    return z, colors, support_rows


def integrate(z, colors, poses, k, voxel, trunc):
    h, w = z.shape[1:]
    extrinsics = np.linalg.inv(poses)
    volume = o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=voxel, sdf_trunc=trunc,
              color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8, depth_sampling_stride=2)
    for i in range(len(z)):
        intr = o3d.camera.PinholeCameraIntrinsic(w, h, k[i, 0, 0], k[i, 1, 1], k[i, 0, 2], k[i, 1, 2])
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(colors[i])), o3d.geometry.Image(np.ascontiguousarray(z[i])),
            depth_scale=1.0, depth_trunc=4.0, convert_rgb_to_intensity=False)
        volume.integrate(rgbd, intr, extrinsics[i])
    return volume.extract_triangle_mesh()


def clean(mesh, min_faces, cap):
    mesh = copy.deepcopy(mesh)
    mesh.remove_degenerate_triangles().remove_duplicated_triangles().remove_duplicated_vertices().remove_unreferenced_vertices()
    labels, counts, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.array(counts)[np.asarray(labels)] < min_faces)
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) > cap:
        mesh = mesh.simplify_quadric_decimation(cap)
    mesh.remove_degenerate_triangles().remove_duplicated_triangles().remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def save(path, mesh):
    if not len(mesh.triangles) or not o3d.io.write_triangle_mesh(str(path), mesh, write_triangle_uvs=False,
                                                               write_vertex_colors=path.suffix.lower() == ".ply"):
        raise ValueError(f"cannot write mesh {path}")
    loaded = o3d.io.read_triangle_mesh(str(path))
    summary = mesh_stats(loaded)
    summary.update(file=str(path), sha256=sha(path), work_bounds_min=loaded.get_min_bound().tolist(),
                   work_bounds_max=loaded.get_max_bound().tolist())
    if not summary["finite_vertices"] or summary["triangles"] != len(mesh.triangles) or summary["vertices"] != len(mesh.vertices):
        raise ValueError(f"reload validation failed: {path}")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    work, out = args.work.resolve(), args.output.resolve()
    out.mkdir()
    cv2.setNumThreads(2)
    started = time.perf_counter()
    paths, ids, train, dev, poses, k, depth, valid, images = inputs(work)
    align = read(paths["alignment"])
    for path, key in ((paths["fuse"] / "initial.npz", "fuse_sha256"),
                      (paths["ground_truth"] / "Truck.ply", "gt_sha256"),
                      (paths["ground_truth"] / "Truck.json", "crop_sha256")):
        if sha(path) != align[key]:
            raise ValueError(f"fixed alignment does not match historical input {path}")
    q = [paths["prepared"] / n for n in ("manifest.json", "cameras.npz", "selection.json", "frame_map.csv")]
    q += list(paths["cache"].glob("*")) + [paths["alignment"], paths["train_identity"],
                                           paths["ground_truth"] / "Truck_trans.txt"]
    card = {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "driver_sha256": sha(Path(__file__)), "work_root": str(work),
            "inputs": {str(path): sha(path) for path in q}, "open3d": o3d.__version__,
            "training_frame_ids": ids[train].tolist(), "development_frame_ids": ids[dev].tolist(),
            "depth_grid_hw": list(depth.shape[1:]), "work_units": "arbitrary D camera-z units",
            "volumes": {}, "variants": {}, "world_from_camera": "c2w; Open3D integrate receives inv(c2w)",
            "decimation": "Open3D quadric, triangle face cap", "hole_filling": False}
    write(out / "run.json", card)
    supported, colors, support_rows = make_supported(paths, out, depth, valid, ids, train, poses, k, images)
    card["support_counts"] = {"usable_pixels": sum(row["support_pixels"] for row in support_rows),
                              "depth_cache_sha256": sha(out / "supported_depth.npy"),
                              "rgb_cache_sha256": sha(out / "train_rgb.npy")}
    for name, (voxel, trunc) in VOLUMES.items():
        start = time.perf_counter()
        print(f"Integrating {name}: voxel={voxel}, trunc={trunc}", flush=True)
        dest = out / name
        dest.mkdir()
        mesh = integrate(supported, colors, poses[train], k[train], voxel, trunc)
        raw = save(dest / "observed-raw.ply", mesh)
        card["volumes"][name] = {"voxel": voxel, "truncation": trunc, "elapsed_seconds": time.perf_counter() - start,
                                 "raw_mesh": raw}
        for variant, (src, min_faces, cap) in VARIANTS.items():
            if src != name:
                continue
            start = time.perf_counter()
            variant_dir = out / variant
            variant_dir.mkdir()
            cooked = clean(mesh, min_faces, cap)
            surface = save(variant_dir / "surface.ply", cooked)
            collision = save(variant_dir / "collision.obj", cooked)
            if collision["degenerate"]:
                raise ValueError(f"{variant} produced degenerate OBJ faces")
            card["variants"][variant] = {"volume": name, "raw_file": raw["file"], "raw_sha256": raw["sha256"],
                                          "min_component_faces": min_faces, "target_faces": cap, "surface": surface,
                                          "collision": collision, "elapsed_seconds": time.perf_counter() - start}
            print(f"{variant}: {collision['triangles']} triangles, {collision['components']} components", flush=True)
        write(out / "run.json", card)
    card["total_elapsed_seconds"] = time.perf_counter() - started
    write(out / "run.json", card)


if __name__ == "__main__":
    main()
