#!/usr/bin/env python3
"""Freeze the public Counter cameras and fuse the historical PGSR camera-z maps."""
import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import scipy
from PIL import Image
from scipy.ndimage import maximum_filter, minimum_filter

from recon_core import fusion, revisit
from recon_core.ply import write_ply


REPO = Path(__file__).resolve().parents[2]
BASE = REPO.parent / "s20_work/method_baselines"
HISTORICAL_INPUT = BASE / "inputs/mipnerf360_counter_v1"
PGSR_INPUT = BASE / "pgsr_r1_prepare_20260926T115509Z/private_input/pgsr_input_manifest.json"
PGSR_TRAIN = BASE / "pgsr_r1_counter_20260926T120223Z"
PGSR_EXPORT = BASE / "pgsr_r1_mesh_20260926T125111Z"
TRAIN_COUNT = 80
WINDOW_SIZE = 10
DEPTH_STRIDE = 3
ALPHA_MIN = 0.5
CORE_PER_SCENE = 0.5
MAX_POINTS = 120_000


def file_identity(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def write_json(path, obj):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def stat(values):
    values = np.asarray(values)
    if not values.size:
        return None
    return dict(zip(("min", "p05", "p50", "p95", "max"), np.percentile(values, [0, 5, 50, 95, 100]).tolist()))


def get_center_arc(positions, count):
    """Minimize squared errors from evenly spaced arc targets in capture order."""
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))]
    targets = np.linspace(0.0, arc[-1], count)
    previous = np.full(len(arc), np.inf)
    previous[0] = 0.0
    parents = np.full((count, len(arc)), -1, dtype=int)
    for index in range(1, count):
        current = np.full_like(previous, np.inf)
        best = 0
        for candidate in range(1, len(arc)):
            if previous[candidate - 1] < previous[best]:
                best = candidate - 1
            current[candidate] = previous[best] + (arc[candidate] - targets[index]) ** 2
            parents[index, candidate] = best
        previous = current
    selected = [len(arc) - 1]
    for index in range(count - 1, 0, -1):
        selected.append(int(parents[index, selected[-1]]))
    selected = np.array(selected[::-1])
    if len(set(selected)) != count:
        raise ValueError("nonunique arc selection")
    return arc, targets, selected


def to_homogeneous(matrix):
    homogeneous = np.eye(4)
    homogeneous[:3] = matrix
    return homogeneous


def project(xyz, c2w, K):
    camera = (xyz - c2w[:3, 3]) @ c2w[:3, :3]
    z = camera[:, 2]
    xy = camera @ K.T
    return xy[:, :2] / xy[:, 2:3], z


def image_check(row, historical, image, rec, K_source):
    path = Path(row["image"])
    with Image.open(path) as photo:
        if photo.size != (row["width"], row["height"]):
            raise ValueError(f"Unexpected RGB size at {path}")
    identity = file_identity(path)
    if identity["sha256"] != historical["sha256"] or identity["bytes"] != historical["bytes"]:
        raise ValueError(f"RGB hash differs from frozen input at {path}")

    observations = image.points2D
    step = max(1, len(observations) // 1000)
    sampled = [observations[index] for index in range(0, len(observations), step)]
    valid = [p for p in sampled if p.has_point3D()]
    if len(valid) < 100:
        raise ValueError(f"Few registered observations in {path.name}")
    xyz = np.stack([rec.points3D[p.point3D_id].xyz for p in valid])
    original_xy = np.stack([p.xy for p in valid])
    c2w = np.asarray(row["c2w"])
    projected, z = project(xyz, c2w, np.asarray(row["K"]))
    original, source_z = project(xyz, c2w, K_source)
    scale_xy = np.array([row["width"] / image.camera.width, row["height"] / image.camera.height])
    resize_consistency = np.max(np.abs(projected - scale_xy * original))
    if (z <= 0).any() or not np.allclose(z, source_z) or resize_consistency > 1e-8:
        raise ValueError(f"Camera reprojection convention failed in {path.name}")
    source_error = np.linalg.norm(original_xy - original, axis=1)
    resized_error = np.linalg.norm(scale_xy * original_xy - projected, axis=1)
    if np.median(resized_error) > 2 or np.percentile(resized_error, 95) > 4:
        raise ValueError(f"Large reprojection error in {path.name}")
    return identity, {
        "id": row["id"], "name": path.name, "split": row["split"], "observations": len(valid),
        "all_sampled_points_in_front": True,
        "colmap_px": stat(source_error), "rgb_1558x1038_px": stat(resized_error),
        "scaled_projection_agreement_max_px": float(resize_consistency),
    }, resized_error


def freeze_input(run):
    out = run / "input"
    out.mkdir(parents=True, exist_ok=True)
    sparse = HISTORICAL_INPUT / "counter/sparse/0"
    split_path = HISTORICAL_INPUT / "split.json"
    historical = {Path(row["source_uri"]).name: row for row in read_json(PGSR_INPUT)["images"]}
    train_camera_path = PGSR_TRAIN / "model/cameras.json"
    train_cameras = {row["img_name"]: row for row in read_json(train_camera_path)}
    depth_paths = {path.stem.split("_", 1)[1]: path
                   for path in (PGSR_EXPORT / "outputs/train_diagnostics").glob("*.npz")}
    split = {key: {Path(path).name: Path(path) for path in paths}
             for key, paths in read_json(split_path).items()}
    if len(split["train"]) != 210 or len(split["test"]) != 30 or set(split["train"]) & set(split["test"]):
        raise ValueError("Historical training and evaluation split changed")
    rec = pycolmap.Reconstruction(sparse)
    images = {image.name: image for image in rec.images.values()}
    if set(split["train"]) | set(split["test"]) != set(images):
        raise ValueError("COLMAP image set and historical split differ")
    train_names = sorted(split["train"])
    centers = np.stack([images[name].projection_center() for name in train_names])
    arc, targets, indices = get_center_arc(centers, TRAIN_COUNT)

    rows, identities, projections, all_errors, all_centers = [], [], [], {"train": [], "test": []}, []
    for name in sorted(images):
        image = images[name]
        all_centers.append({"id": image.image_id, "name": name, "center": image.projection_center().tolist()})
    train_info = {train_names[index]: (place, index) for place, index in enumerate(indices)}
    for role, names in (("train", list(train_info)), ("test", sorted(split["test"]))):
        for name in names:
            image, entry = images[name], historical[name]
            camera = image.camera
            if camera.model_name != "PINHOLE" or entry["role"] != role:
                raise ValueError(f"Camera model or split changed at {name}")
            width, height = entry["camera"]["source_size_px"]
            if [width, height] != [round(camera.width / 2), round(camera.height / 2)]:
                raise ValueError(f"Historical PGSR -r2 dimensions differ at {name}")
            K_source = camera.calibration_matrix()
            K = np.diag([width / camera.width, height / camera.height, 1]) @ K_source
            historic_fx, historic_fy, historic_cx, historic_cy = entry["camera"]["K_r2_px"]
            if not np.allclose(K, [[historic_fx, 0, historic_cx], [0, historic_fy, historic_cy], [0, 0, 1]],
                               atol=1e-9, rtol=0):
                raise ValueError(f"Historical PGSR -r2 K differs at {name}")
            c2w = to_homogeneous(image.cam_from_world().inverse().matrix())
            if not np.allclose(c2w @ to_homogeneous(image.cam_from_world().matrix()), np.eye(4), atol=1e-10, rtol=0):
                raise ValueError(f"Pose inverse differs at {name}")
            row = dict(id=image.image_id, name=name, image=str(split[role][name].resolve()), split=role,
                       width=width, height=height, K=K.tolist(), c2w=c2w.tolist())
            if role == "train":
                stem = Path(name).stem
                pgsr_camera = train_cameras[stem]
                if (not np.allclose(pgsr_camera["rotation"], c2w[:3, :3], atol=1e-10, rtol=0)
                    or not np.allclose(pgsr_camera["position"], c2w[:3, 3], atol=1e-10, rtol=0)):
                    raise ValueError(f"Historical PGSR -r2 c2w differs at {name}")
                place, index = train_info[name]
                row.update(depth=str(depth_paths[stem].resolve()), window_id=place // WINDOW_SIZE,
                           historical_train_index=int(index),
                           trajectory_arc_scene_units=float(arc[index]), target_arc_scene_units=float(targets[place]))
            identity, projection, errors = image_check(row, entry, image, rec, K_source)
            rows.append(row)
            identities.append({"id": row["id"], "split": role, **identity})
            projections.append(projection)
            all_errors[role].append(errors)
    write_json(out / "camera_reprojection.json", {
        "source": "Frozen mip-NeRF 360 Counter COLMAP PINHOLE tracks and registered points",
        "scope": "In-sample sparse SfM observation consistency. The historical SfM contains all 240 cameras.",
        "checks": "Native inverse composition, positive camera z, per-axis RGB scaling, historical -r2 K, "
                  "training camera c2w agreement with PGSR training record, sparse track residuals",
        "reprojection_rgb_px": {role: {"pixels": int(sum(len(a) for a in samples)),
                                       **stat(np.concatenate(samples))} for role, samples in all_errors.items()},
        "by_view": projections,
    })
    write_json(out / "trajectory.json", {"all_registered": all_centers,
                                         "historical_train": [{"name": name, "arc_scene_units": float(t)}
                                                              for name, t in zip(train_names, arc)]})
    write_json(out / "views.json", rows)
    write_json(out / "manifest.json", {
        "scene": "mip-NeRF 360 Counter",
        "frozen_counts": {"historical_train": 210, "train": TRAIN_COUNT, "test": 30},
        "historical_sources": [file_identity(path) for path in
                               [split_path, PGSR_INPUT, train_camera_path, sparse / "cameras.bin",
                                sparse / "images.bin", sparse / "points3D.bin"]],
        "photo_files": identities, "views": file_identity(out / "views.json"),
        "selection": "Use COLMAP camera centers in lexicographic DSCF capture order within the frozen historical 210 train. "
                     "Include both endpoints and choose 80 ordered, distinct frames minimizing summed squared distance "
                     "to evenly spaced targets along cumulative consecutive-center Euclidean arc.",
        "trajectory_length_scene_units": float(arc[-1]),
        "selected_arc_gap_scene_units": stat(np.diff(arc[indices])),
        "selected_target_abs_errors_scene_units": stat(np.abs(arc[indices] - targets)),
        "scene_unit": "arbitrary COLMAP/PGSR photogrammetry scene unit",
        "camera_convention": "4x4 camera-to-world, optical x right, y down, z forward. "
                             "World and camera z retain COLMAP/PGSR scale and axes.",
        "intrinsics": "PINHOLE K scaled row-wise by actual RGB width/3115 and height/2076 and checked against historical PGSR -r2 K.",
        "depth_sequence": "Only selected historical train views may supply PGSR camera-z/alpha. All 30 fixed evaluation RGB views are retained.",
        "reprojection_report": file_identity(out / "camera_reprojection.json"),
        "trajectory": file_identity(out / "trajectory.json"),
    })
    print(f"Frozen {len(rows)} views: {out / 'views.json'}", flush=True)


def read_depth(row, inventory):
    path = Path(row["depth"])
    identity = file_identity(path)
    old = inventory[str(path)]
    if identity["sha256"] != old["sha256"] or identity["bytes"] != old["bytes"]:
        raise ValueError(f"Historical depth differs from PGSR artifact inventory at {path}")
    shape = (row["height"], row["width"])
    with np.load(path, allow_pickle=False) as field:
        depth, alpha = field["camera_z"], field["alpha"]
        if (depth.shape != shape or alpha.shape != shape or depth.dtype != np.float32 or alpha.dtype != np.float32
            or not np.isfinite(depth).all() or not np.isfinite(alpha).all() or (alpha < 0).any() or alpha.max() > 1.0):
            raise ValueError(f"Invalid PGSR camera-z or alpha at {path}")
        depth = depth[::DEPTH_STRIDE, ::DEPTH_STRIDE].copy()
        alpha = alpha[::DEPTH_STRIDE, ::DEPTH_STRIDE].copy()
    valid = (depth > 0) & (alpha >= ALPHA_MIN)
    edge = maximum_filter(depth, 3) - minimum_filter(depth, 3)
    good = valid & (edge <= fusion.EDGE_REL * depth)
    near, far = np.array(fusion.DEPTH_RANGE_M) / CORE_PER_SCENE
    identity.update({"view": row["name"], "shape_height_width": list(shape),
                     "positive_fraction": float(np.mean(depth > 0)),
                     "alpha_fraction": float(np.mean(alpha >= ALPHA_MIN)),
                     "in_range_fraction": float(np.mean(valid & (depth > near) & (depth < far))),
                     "alpha_edge_mask_fraction": float(np.mean(good)),
                     "camera_z_scene_units": stat(depth[depth > 0])})
    # Invalid neighbours have no depth to support an observation. Retain the true
    # source depths elsewhere, and convert the distance thresholds together.
    depth[~valid] = 0
    return depth * CORE_PER_SCENE, good, identity


def support_cloud(rows, poses, intrinsics, depths, good):
    neighbors = fusion.partners(poses)
    height, width = depths.shape[1:]
    v, u = np.mgrid[0:height:2, 0:width:2]
    points, colors, support = [], [], []
    for index, row in enumerate(rows):
        xyz, selected = fusion.supported_points(index, poses, intrinsics, depths, good, neighbors, v.ravel(), u.ravel())
        image = cv2.imread(row["image"])
        if image is None or image.shape[:2] != (row["height"], row["width"]):
            raise ValueError(f"Cannot read native RGB at {row['image']}")
        # Keep original pixel centers aligned with the exact-stride depth lattice.
        sampled = image[::DEPTH_STRIDE * 2, ::DEPTH_STRIDE * 2]
        points.append(xyz)
        colors.append(fusion.frame_colors(sampled, selected.reshape(v.shape)))
        support.append({"id": row["id"], "window": row["window_id"], "name": row["name"],
                        "neighbors": [rows[j]["id"] for j in neighbors[index]],
                        "checked_pixels": int(v.size), "supported_points": len(xyz),
                        "supported_fraction": float(selected.mean())})
    return np.concatenate(points), np.concatenate(colors), support


def compact_pair(off, on):
    base_voxel = fusion.VOXEL_M
    base = [fusion.voxel_down_sample(points, colors, base_voxel) for points, colors, _ in (off, on)]
    voxel = base_voxel
    clouds = base
    while max(len(points) for points, _ in clouds) > MAX_POINTS:
        worst = max(len(points) for points, _ in clouds)
        voxel *= max(1.1, (worst / MAX_POINTS) ** (1 / 3))
        clouds = [fusion.voxel_down_sample(points, colors, voxel) for points, colors in base]
    return clouds, voxel / CORE_PER_SCENE, [len(points) for points, _ in base]


def write_cloud(out, points, colors):
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Fused cloud must contain finite points")
    out.mkdir(parents=True, exist_ok=True)
    points = (points / CORE_PER_SCENE).astype(np.float32)
    colors_u8 = np.rint(np.clip(colors, 0, 1) * 255).astype(np.uint8)
    ply_path, npz_path = out / "initial.ply", out / "initial.npz"
    temporary = ply_path.with_suffix(".tmp.ply")
    write_ply(temporary, points, colors_u8 / 255.0, comment="Counter COLMAP scene units, native world axes; RGB uint8")
    temporary.replace(ply_path)
    # Publish the trainer input only after the matching PLY has been written.
    temporary = npz_path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, points=points, colors=colors_u8)
    temporary.replace(npz_path)
    return {
        "points": len(points), "aabb_scene_units": [points.min(0).tolist(), points.max(0).tolist()],
        "xyz_p01_p50_p99_scene_units": np.percentile(points, [1, 50, 99], axis=0).tolist(),
        "npz": file_identity(npz_path), "ply": file_identity(ply_path),
    }


def source_record():
    sources = [Path(__file__), REPO / "recon_core/fusion.py", REPO / "recon_core/revisit.py", REPO / "recon_core/ply.py"]
    git = lambda *args: subprocess.check_output(["git", "-C", REPO, *args], text=True).strip()
    return {
        "repository_head": git("rev-parse", "HEAD"), "workspace_status": git("status", "--short").splitlines(),
        "sources": [file_identity(path) for path in sources],
        "cwd": str(Path.cwd()), "argv": [sys.executable, "-m", "scripts.reproduction.counter_geometry", *sys.argv[1:]],
        "python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
        "scipy": scipy.__version__, "cv2": cv2.__version__, "pycolmap": pycolmap.__version__,
        "environment": {key: os.environ.get(key) for key in ("CUDA_VISIBLE_DEVICES", "OPENBLAS_NUM_THREADS",
                                                               "OMP_NUM_THREADS")},
        "gpu_used": False,
    }


def fuse_geometry(run):
    started = time.perf_counter()
    out = run / "geometry"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "source.json", source_record())
    views_path = run / "input/views.json"
    identity = file_identity(views_path)
    if identity != read_json(run / "input/manifest.json")["views"]:
        raise ValueError("Frozen views identity changed")
    rows = [row for row in read_json(views_path) if row["split"] == "train"]
    if len(rows) != TRAIN_COUNT:
        raise ValueError("Frozen training view count changed")
    historical_artifacts = PGSR_EXPORT / "artifacts.json"
    inventory = {row["uri"]: row for row in read_json(historical_artifacts)["files"]}
    with ThreadPoolExecutor(max_workers=4) as pool:
        payloads = list(pool.map(lambda row: read_depth(row, inventory), rows))
    depths, good, depths_identities = zip(*payloads)
    depths, good = np.stack(depths), np.stack(good)
    del payloads
    poses = np.stack([row["c2w"] for row in rows])
    poses[:, :3, 3] *= CORE_PER_SCENE
    intrinsics = np.diag([1 / DEPTH_STRIDE, 1 / DEPTH_STRIDE, 1]) @ np.stack([row["K"] for row in rows])
    window = np.array([row["window_id"] for row in rows])
    write_json(out / "depth_manifest.json", {
        "historical_training": file_identity(PGSR_TRAIN / "run_manifest.json"),
        "historical_depth_export": file_identity(PGSR_EXPORT / "run_manifest.json"),
        "historical_artifact_inventory": file_identity(historical_artifacts),
        "views": identity, "diagnostics": depths_identities,
        "arrays_read": ["camera_z", "alpha"], "depth_unit": "arbitrary COLMAP/PGSR scene unit",
        "scope": "Historical PGSR 30,000-step model rendered in its 210 training cameras. "
                 "Only 80 frozen training depth files are consumed. No evaluation depth or RGB is consumed by fusion.",
        "depth_stride_rgb_pixels": DEPTH_STRIDE, "depth_shape_height_width": list(depths.shape[1:]),
    })
    print(f"Verified {len(rows)} PGSR depth files and built the {depths.shape[2]}×{depths.shape[1]} fusion grid", flush=True)

    off = support_cloud(rows, poses, intrinsics, depths, good)
    print(f"off support: {len(off[0]):,} samples", flush=True)
    log_scale, diagnostics = revisit.frame_log_scale_corrections(poses, intrinsics, depths, good, window)
    if not diagnostics["rounds"] or not np.isfinite(log_scale).all():
        raise RuntimeError("No finite revisit constraints")
    corrected = depths * np.exp(log_scale).astype(np.float32)[:, None, None]
    on = support_cloud(rows, poses, intrinsics, corrected, good)
    print(f"on support: {len(on[0]):,} samples", flush=True)
    rounds = [
        {"matches": info["matches"], "gate_scene_units": info["gate_m"] / CORE_PER_SCENE,
         "residual_median_scene_units": info["residual_median_m"] / CORE_PER_SCENE}
        for info in diagnostics["rounds"]
    ]
    write_json(out / "scale_corrections.json", {
        "off": "Identity scale in the historical PGSR world", "on": "Fly2Twin cross-window point-to-plane correction",
        "window_frames": [[row["id"] for row in rows if row["window_id"] == index] for index in np.unique(window)],
        "window_policy": f"Adjacent groups of {WINDOW_SIZE} frames in capture order after uniform arc selection",
        "member_points": diagnostics["member_points"], "solver_rounds": rounds,
        "absolute_scale_change_fraction": stat(np.abs(np.expm1(log_scale))),
        "by_view": [{"id": row["id"], "window": row["window_id"], "name": row["name"], "off": 1.0,
                     "on": float(np.exp(x)), "on_log": float(x)} for row, x in zip(rows, log_scale)],
    })
    clouds, voxel, base_counts = compact_pair(off, on)
    summary = {}
    for arm, (points, colors), base_count, variant in zip(("off", "on"), clouds, base_counts, (off, on)):
        summary[arm] = {**write_cloud(out / arm, points, colors), "supported_samples": len(variant[0]),
                        "base_voxel_point_count": base_count, "by_view": variant[2]}
        print(f"{arm}: {len(points):,} points at {voxel:.5g} scene units", flush=True)
    write_json(out / "summary.json", {
        "status": "COMPLETE",
        "backend": "Fly2Twin recon_core.fusion.partners, supported_points, voxel_down_sample; "
                   "recon_core.revisit.frame_log_scale_corrections in the on arm",
        "shared_inputs": ["80 RGB, COLMAP K/c2w and fixed frame groups", "PGSR camera-z/alpha", "sampling, mask and support rules"],
        "common_export_unit": "COLMAP arbitrary scene unit with original world axes and poses",
        "internal_core_units_per_scene_unit": CORE_PER_SCENE,
        "normalization_basis": "Maps the native max fusion depth of 4 core units to 8 Counter scene units, "
                               "retaining more measured image support than the historical 5-unit surface-export band. "
                               "Every internal translation and depth is scaled together, and the exported cloud is scaled back.",
        "filter": {
            "depth_range_scene_units": [float(value / CORE_PER_SCENE) for value in fusion.DEPTH_RANGE_M],
            "alpha_min": ALPHA_MIN, "depth_edge_relative_limit": fusion.EDGE_REL,
            "view_partner_radius_scene_units": fusion.NEIGHBOR_RADIUS_M / CORE_PER_SCENE,
            "view_partner_angle_deg": fusion.NEIGHBOR_ANGLE_DEG,
            "support_log_ratio": fusion.SUPPORT_LOG_RATIO, "support_min_rule": "min(2, max(1, visible partners))",
            "source_rgb_pixel_stride": DEPTH_STRIDE * 2,
        },
        "base_voxel_scene_units": fusion.VOXEL_M / CORE_PER_SCENE,
        "export_voxel_scene_units": voxel, "max_cloud_points_per_arm": MAX_POINTS,
        "budget_basis": "Same 120k initialization ceiling for both short splat runs; start from core voxel, "
                        "if needed increase voxel for both arms together until both fit.",
        "voxel_origin": "Core grid anchors each cloud at its own coordinate minimum minus half a voxel.",
        "units_of_colors": "RGB uint8 in PLY and initial.npz; points float32 Nx3",
        "scope": "Fixed-scale PGSR-derived geometry and cross-window correction comparison. The input is already in "
                 "the COLMAP frame, so the Fly2Twin Omega trajectory and shared-window initialization scale solve is bypassed. "
                 "PGSR rendered alpha controls support masking. Cross-window alignment optimizes self-consistency.",
        "seconds": time.perf_counter() - started,
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "arms": summary,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--stage", choices=("input", "geometry"), default="geometry")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.stage == "input":
        freeze_input(args.run.resolve())
    else:
        fuse_geometry(args.run.resolve())


if __name__ == "__main__":
    main()
