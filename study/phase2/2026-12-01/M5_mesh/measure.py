#!/usr/bin/env python3
"""Measure both D6 meshes against the unchanged official Truck evaluation domain."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import open3d as o3d
import scipy
from scipy.spatial import cKDTree


BUDGETS = (250_000, 500_000, 1_000_000, 2_000_000, 4_000_000)
SEEDS = (42, 31415, 20261201)
MESHES = ("base_60k", "base_120k")
THRESHOLDS = (5, 10, 20)
VOXEL = .0025
BLOCK_M = .50
HIST_MAX_MM = 500
BLOCK_BIAS = 1 << 19
BLOCK_MASK = (1 << 20) - 1


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def rss_mib(field):
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(f"{field}:"):
            return int(line.split()[1]) / 1024
    raise RuntimeError(f"Missing {field}")


def blocks(xyz):
    cells = np.floor(xyz / BLOCK_M).astype(np.int64)
    if np.any((cells < -BLOCK_BIAS) | (cells >= BLOCK_BIAS)):
        raise ValueError("Block coordinates out of range")
    cells += BLOCK_BIAS
    ids = (cells[:, 0] << 40) | (cells[:, 1] << 20) | cells[:, 2]
    return np.unique(ids, return_inverse=True)


def scores(prediction, reference):
    result = {"predicted_voxels": len(prediction), "scan_voxels": len(reference)}
    for direction, d in (("prediction_to_scan", prediction), ("scan_to_prediction", reference)):
        quantiles = np.percentile(d, [50, 90]) * 1000
        result[f"{direction}_p50_mm"], result[f"{direction}_p90_mm"] = map(float, quantiles)
    for t in THRESHOLDS:
        hits_p = int(np.count_nonzero(prediction < t / 1000))
        hits_r = int(np.count_nonzero(reference < t / 1000))
        p, r = hits_p / len(prediction), hits_r / len(reference)
        result.update({f"precision_hits_{t}mm": hits_p, f"recall_hits_{t}mm": hits_r,
                       f"precision_{t}mm": p, f"recall_{t}mm": r, f"fscore_{t}mm": 2 * p * r / (p + r) if p + r else 0.0})
    return result


def block_stats(ids, inverse, distances):
    counts = np.bincount(inverse, minlength=len(ids))
    hits = np.stack([np.bincount(inverse[distances < t / 1000], minlength=len(ids)) for t in THRESHOLDS], axis=1)
    mm = np.minimum((distances * 1000).astype(np.int64), HIST_MAX_MM)
    hist = np.bincount(inverse * (HIST_MAX_MM + 1) + mm, minlength=len(ids) * (HIST_MAX_MM + 1))
    # Single stable group sort provides the exact within-block distance quantiles.
    order = np.argsort(inverse, kind="stable")
    grouped_distances = distances[order]
    starts = np.r_[0, counts.cumsum()]
    quantiles = np.stack([np.percentile(grouped_distances[a:b], [50, 90]) * 1000
                          for a, b in zip(starts[:-1], starts[1:])])
    return counts, hits, hist.reshape(len(ids), -1).astype(np.int32), quantiles


def fixtures(work, out):
    d6 = work / "sprint_20261201/d6_surface_01"
    scores_path = d6 / "evaluation/summary.json"
    historical = json.loads(scores_path.read_text())
    gt = work / "data/sources/truck_tnt_gt"
    alignment = work / "truck/D/laser/vggt-1b/summary.json"
    scan, crop = gt / "Truck.ply", gt / "Truck.json"
    transform = json.loads(alignment.read_text())
    inputs = {"alignment": alignment, "scan": scan, "crop": crop,
              "historical_scores": scores_path, "official_transform_record": gt / "Truck_trans.txt"}
    mesh_info = {name: historical["score"][name]["reloaded"] for name in MESHES}
    inputs.update({name: Path(info["file"]) for name, info in mesh_info.items()})
    digests = {key: sha(path) for key, path in inputs.items()}
    expected = {"alignment": historical["frozen_alignment_sha256"], "scan": transform["gt_sha256"],
                "crop": transform["crop_sha256"], **{name: info["sha256"] for name, info in mesh_info.items()}}
    if any(digests[key] != value for key, value in expected.items()):
        raise ValueError("One or more frozen D6 inputs changed")
    matrix = np.array(transform["work_to_gt_final"], dtype=np.float64)
    s = np.cbrt(np.linalg.det(matrix[:3, :3]))
    rotation = matrix[:3, :3] / s
    if s <= 0 or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-8) or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError("Invalid frozen Sim(3)")
    crop_volume = o3d.visualization.read_selection_polygon_volume(str(crop))
    if crop_volume.orthogonal_axis != "Z":
        raise ValueError("Unexpected official crop axis")
    target = crop_volume.crop_point_cloud(o3d.io.read_point_cloud(str(scan))).voxel_down_sample(VOXEL)
    target_xyz = np.array(target.points)
    if len(target_xyz) != 6_251_918 or not np.isfinite(target_xyz).all():
        raise ValueError("Official downsampled reference differs from D6")
    meshes = {name: o3d.io.read_triangle_mesh(str(path)) for name, path in inputs.items() if name in MESHES}
    for name, mesh in meshes.items():
        counts = (len(mesh.vertices), len(mesh.triangles))
        if counts != (mesh_info[name]["vertices"], mesh_info[name]["triangles"]):
            raise ValueError(f"Native readback changed {name} topology")
    meta = {"inputs": {key: {"path": str(path), "sha256": digests[key]} for key, path in inputs.items()},
            "mesh_identity": mesh_info, "work_to_scan": matrix.tolist(), "work_to_scan_scale": float(s),
            "official_crop_axis": crop_volume.orthogonal_axis, "voxel_m": VOXEL,
            "scan_voxels": len(target_xyz), "scan_bounds_m": [target_xyz.min(0).tolist(), target_xyz.max(0).tolist()],
            "exact_nn": {"algorithm": "scipy.spatial.cKDTree", "eps": 0, "p": 2, "k": 1, "upper_bound": "infinity"},
            "uniform_sampler": "Open3D sample_points_uniformly", "seeds": SEEDS, "budgets": BUDGETS,
            "thresholds_strict_mm": THRESHOLDS, "block_m": BLOCK_M, "block_origin_scan_m": [0, 0, 0],
            "histogram_width_mm": 1, "histogram_overflow_mm": HIST_MAX_MM,
            "numpy": np.__version__, "open3d": o3d.__version__, "scipy": scipy.__version__,
            "cpu_affinity": sorted(os.sched_getaffinity(0)), "driver_sha256": sha(Path(__file__))}
    write(out / "M5_inputs.json", meta)
    return meshes, matrix, crop_volume, target_xyz, historical, meta


def run_case(name, mesh, sampling, n, seed, matrix, crop, target, target_tree, target_blocks, out, workers):
    Path("/proc/self/clear_refs").write_text("5")
    start = time.perf_counter()
    before_rss = rss_mib("VmRSS")
    if sampling == "area":
        o3d.utility.random.seed(seed)
        samples = mesh.sample_points_uniformly(number_of_points=n)
    else:
        samples = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(mesh.vertices)))
    if len(samples.points) != n:
        raise ValueError(f"Expected {n} points before cropping")
    aligned = samples.transform(matrix)
    cropped = crop.crop_point_cloud(aligned)
    cropped_count = len(cropped.points)
    predicted_cloud = cropped.voxel_down_sample(VOXEL)
    predicted = np.asarray(predicted_cloud.points)
    if not len(predicted) or not np.isfinite(predicted).all():
        raise ValueError("Invalid predicted domain")
    crop_done = time.perf_counter()
    pd, _ = target_tree.query(predicted, eps=0, workers=workers)
    rd, _ = cKDTree(predicted).query(target, eps=0, workers=workers)
    nn_done = time.perf_counter()
    row = {"mesh": name, "sampling": sampling, "budget": n, "seed": seed, "cropped_samples": cropped_count,
           **scores(pd, rd)}
    pred_ids, pred_inv = blocks(predicted)
    arrays = {}
    for prefix, (ids, inverse), distance in (("pred", (pred_ids, pred_inv), pd), ("scan", target_blocks, rd)):
        counts, hits, hist, quantiles = block_stats(ids, inverse, distance)
        if counts.sum() != len(distance) or not np.array_equal(hist.sum(1), counts):
            raise ValueError("Block counts fail to reconstruct a score domain")
        fields = {"id": ids, "count": counts, "hits": hits, "hist": hist, "exact_q_mm": quantiles}
        arrays.update({f"{prefix}_{key}": val for key, val in fields.items()})
    case_id = f"{name}_{sampling}_{n}_{seed if seed is not None else 'all'}"
    np.savez_compressed(out / (case_id + ".npz"), **arrays)
    row.update(wall_seconds=time.perf_counter() - start, sample_crop_voxel_seconds=crop_done - start,
               exact_nn_seconds=nn_done - crop_done, rss_before_arm_mib=before_rss, peak_rss_mib=rss_mib("VmHWM"),
               blocks_npz=case_id + ".npz")
    write(out / (case_id + ".json"), row)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir()
    (out / "arms").mkdir()
    start = time.perf_counter()
    now = datetime.now(timezone.utc).isoformat()
    meshes, matrix, crop, target, historical, meta = fixtures(args.work.resolve(), out)
    tree = cKDTree(target)
    target_blocks = blocks(target)
    init_seconds = time.perf_counter() - start
    init_rss = rss_mib("VmHWM")
    rows = []
    tasks = [(name, "area", n, seed) for n in BUDGETS for seed in SEEDS for name in MESHES]
    tasks.extend((name, "vertices", len(mesh.vertices), None) for name, mesh in meshes.items())
    for i, (name, sampling, n, seed) in enumerate(tasks, 1):
        row = run_case(name, meshes[name], sampling, n, seed, matrix, crop, target, tree, target_blocks, out / "arms", args.workers)
        if n == 2_000_000 and seed == 42:
            old = historical["score"][name]["geometry"]
            check = (row["predicted_voxels"], row["precision_hits_5mm"], row["recall_hits_5mm"])
            if check != tuple(old[k] for k in ("predicted_voxels", "precision_hits", "recall_hits")):
                raise ValueError(f"D6 seed-42 regression failed for {name}: {check}")
            for direction in ("prediction_to_scan", "scan_to_prediction"):
                for q in ("p50", "p90"):
                    edge = f"{direction}_{q}"
                    if abs(row[f"{edge}_mm"] - 1000 * old[f"{edge}_m"]) > 1e-10:
                        raise ValueError(f"D6 distance regression failed: {name} {edge}")
        rows.append(row)
        print(f"{i:2d}/{len(tasks)} {name} {sampling} {n} seed={seed} F5={row['fscore_5mm']:.7f} "
              f"wall={row['wall_seconds']:.2f}s peak={row['peak_rss_mib']:.1f}MiB", flush=True)
    output = {"started_utc": now, "setup_seconds": init_seconds, "setup_peak_rss_mib": init_rss,
              "wall_seconds": time.perf_counter() - start, "exact_nn_workers": args.workers,
              "arm_count": len(rows), "d6_regression": "2M seed 42 exact in both arms for counts and distance quantiles",
              "frozen_fingerprints": {key: val["sha256"] for key, val in meta["inputs"].items()}}
    for key, val in meta["inputs"].items():
        if sha(Path(val["path"])) != val["sha256"]:
            raise ValueError(f"Frozen input changed during evaluation: {key}")
    write(out / "run.json", output)


if __name__ == "__main__":
    main()
