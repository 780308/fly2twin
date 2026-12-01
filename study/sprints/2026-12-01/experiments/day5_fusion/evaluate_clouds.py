"""Score fusion controls on fixed cameras and a frozen official Truck scan transform."""

import argparse
import csv
from pathlib import Path
import sys

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from recon.geometry.transforms import resize_K
from scripts.truck.geometry_score import apply

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "E01_pipeline"))
from run import WORK, read, sha, write


GRID = (518, 294)
GT_LIMIT = 1_000_000
NEAR_WORK = .3
FAR_WORK = 4.0
LASER_OCCLUSION_BAND_M = .03
OCCUPANCY_GRID = 8


def project(points, pose, K, *, low=.1, high=np.inf):
    w, h = GRID
    optical = (points - pose[:3, 3]) @ pose[:3, :3]
    depth = optical[:, 2]
    usable = np.flatnonzero((depth > low) & (depth < high))
    x, y, z = optical[usable].T
    u = np.rint(K[0, 0] * x/z + K[0, 2]).astype(np.int32)
    v = np.rint(K[1, 1] * y/z + K[1, 2]).astype(np.int32)
    inside = (u >= 0) & (v >= 0) & (u < w) & (v < h)
    chosen = usable[inside]
    return u[inside], v[inside], depth[chosen], chosen


def visible_laser(points, poses, K, transform):
    """Union of training frusta with a fixed projected-laser nearest-z check."""
    w, h = GRID
    in_work = apply(np.linalg.inv(transform), points)
    scale = np.cbrt(np.linalg.det(transform[:3, :3]))
    keep = np.zeros(len(points), dtype=bool)
    for pose, intr in zip(poses, K):
        u, v, z, indices = project(in_work, pose, intr, low=NEAR_WORK, high=FAR_WORK)
        flat = v*w+u
        nearest = np.full(w*h, np.inf)
        np.minimum.at(nearest, flat, z)
        keep[indices[z <= nearest[flat]+LASER_OCCLUSION_BAND_M/scale]] = True
    return keep


def image_coverage(points, pose, intr):
    w, h = GRID
    u, v, z, chosen = project(points, pose, intr)
    pixel_count = len(np.unique(v*w+u))
    box = (v*OCCUPANCY_GRID//h)*OCCUPANCY_GRID+(u*OCCUPANCY_GRID//w)
    return len(np.unique(box)), pixel_count, u, v, z, chosen


def cloud_panel(points, colors, pose, intr, title):
    w, h = GRID
    _, _, u, v, z, used = image_coverage(points, pose, intr)
    flat = v*w+u
    ordered = np.argsort(z)
    unique = ordered[np.unique(flat[ordered], return_index=True)[1]]
    tile = np.full((h+24, w, 3), 21, np.uint8)
    tile[v[unique], u[unique]] = np.rint(255*np.clip(colors[used[unique], ::-1], 0, 1)).astype(np.uint8)
    cv2.putText(tile, title, (6,h+17), cv2.FONT_HERSHEY_SIMPLEX, .45, (225,230,233),1,cv2.LINE_AA)
    return tile


def distance_summary(pred_to_ref, ref_to_pred, visible):
    fields = {}
    for gate in (.005, .01, .02):
        p = float((pred_to_ref < gate).mean())
        r = float((ref_to_pred < gate).mean())
        fields[str(int(gate*1000))] = dict(precision=p, recall=r, fscore=2*p*r/(p+r) if p+r else 0.,
            visible_recall=float((ref_to_pred[visible] < gate).mean()) if visible is not None and visible.any() else None)
    return dict(metric_at_mm=fields, pred_to_ref_q50_q90_m=np.quantile(pred_to_ref, [.5,.9]).tolist(),
                ref_to_pred_q50_q90_m=np.quantile(ref_to_pred, [.5,.9]).tolist(),
                visible_ref_to_pred_q50_q90_m=np.quantile(ref_to_pred[visible], [.5,.9]).tolist()
                if visible is not None and visible.any() else None)


def open_cloud(path):
    with np.load(path, allow_pickle=False) as record:
        return record["points"].astype(np.float64), record["colors"]


def fixed_reference(target, gt_root, arm):
    path = WORK / "truck" / arm / "laser/vggt-1b/summary.json"
    frozen = read(path)
    assert frozen["gt_sha256"] == sha(gt_root / "Truck.ply")
    assert frozen["crop_sha256"] == sha(gt_root / "Truck.json")
    assert frozen["fuse_sha256"] == sha(WORK / "truck" / arm / "fuse/vggt-1b/initial.npz")
    assert max(frozen["trajectory"]["train_p90_m"], frozen["trajectory"]["dev_p90_m"]) <= .2
    assert frozen["laser_points"] == len(target.points)
    return np.array(frozen["work_to_gt_final"]), sha(path), frozen["trajectory"]


def args_and_run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("d40_prepared", type=Path)
    parser.add_argument("arms", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--backend-root", type=Path)
    parser.add_argument("--long-revisit", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir()
    scan_dir = WORK / "data/sources/truck_tnt_gt"
    vol = o3d.visualization.read_selection_polygon_volume(str(scan_dir / "Truck.json"))
    laser = vol.crop_point_cloud(o3d.io.read_point_cloud(str(scan_dir / "Truck.ply"))).voxel_down_sample(.0025)
    target_stride = int(np.ceil(len(laser.points)/GT_LIMIT))
    target = np.asarray(laser.points)[::target_stride].copy()
    target_tree = cKDTree(target)
    transform, anchor_sha, camera_anchor = fixed_reference(laser, scan_dir, "D")
    prep = args.d40_prepared
    manifest, split = read(prep / "manifest.json"), read(prep / "selection.json")
    with np.load(prep / "cameras.npz", allow_pickle=False) as cameras:
        ids, poses = cameras["frame_ids"], cameras["c2w"]
        K = resize_K(cameras["K"], *GRID, *manifest["resolution"])
    train, dev = split["train_indices"], split["test_indices"]
    visible = visible_laser(target, poses[train], K[train], transform)
    result = dict(grid=list(GRID), all_official_voxel_laser_points=len(laser.points),
                  sampled_laser_points=len(target), sample_stride=target_stride, visible_laser_points=int(visible.sum()),
                  visible_protocol="Reference-only union of D40 training frusta, optical work-z in (0.3,4), and within 3 cm of the per-pixel nearest projected laser point",
                  capture_ids=ids.tolist(), dev_ids=ids[dev].tolist(), anchor_summary_sha256=anchor_sha,
                  D_camera_anchor=camera_anchor, work_to_scan=transform.tolist(), ref_crop_sha256=sha(scan_dir / "Truck.json"),
                  ref_laser_sha256=sha(scan_dir / "Truck.ply"))
    fid = 24
    camera_slot = int(np.flatnonzero(ids == fid)[0])
    img_path = Path(manifest["frames"][camera_slot]["path"])
    photo = cv2.resize(cv2.imread(str(img_path)), GRID, interpolation=cv2.INTER_AREA)
    label = cv2.copyMakeBorder(photo, 0, 24, 0, 0, cv2.BORDER_CONSTANT, value=(21,21,21))
    cv2.putText(label, f"Fixed development RGB {fid:02d}", (6, GRID[1]+17), cv2.FONT_HERSHEY_SIMPLEX,
                .45, (225,230,233),1,cv2.LINE_AA)
    panels, per_case = {"rgb": label}, {}
    csv_rows = []

    def score(path, matrix, subset):
        points, colors = open_cloud(path)
        scan_cloud = vol.crop_point_cloud(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(apply(matrix, points))))
        scan_points = np.asarray(scan_cloud.voxel_down_sample(.0025).points).copy()
        if not len(scan_points):
            raise ValueError(f"Empty cloud in fixed crop: {path}")
        pred_to_ref = target_tree.query(scan_points, workers=4)[0]
        ref_to_pred = cKDTree(scan_points).query(target, workers=4)[0]
        stats = distance_summary(pred_to_ref, ref_to_pred, subset)
        return points, colors, dict(**stats, cloud_points_in_crop=len(scan_points),
                                   reference_points=len(target), cloud_sha256=sha(path))

    for f in sorted(args.arms.glob("*/report.json")):
        name = f.parent.name
        report = read(f)
        points, colors, stats = score(f.parent / "initial.npz", transform, visible)
        panels[name] = cloud_panel(points, colors, poses[camera_slot], K[camera_slot], f"{name} | {len(points):,} cloud points")
        frames = []
        for j, (pose, intr) in enumerate(zip(poses, K)):
            cells, pixels, *_ = image_coverage(points, pose, intr)
            frames.append((cells, pixels))
            csv_rows.append(dict(case=name, frame_id=int(ids[j]), split="dev" if j in dev else "train",
                                 occupied_cells=cells, occupied_pixels=pixels))
        coverage = np.array(frames)
        stats.update(cloud_points=len(points), dev_mean_pixel_coverage=float(coverage[dev,1].mean()/np.prod(GRID)),
                     dev_mean_cell_coverage=float(coverage[dev,0].mean()/OCCUPANCY_GRID**2),
                     train_mean_pixel_coverage=float(coverage[train,1].mean()/np.prod(GRID)),
                     train_mean_cell_coverage=float(coverage[train,0].mean()/OCCUPANCY_GRID**2),
                     scale_sha256=sha(f.parent / "scale.json"), report_sha256=sha(f),
                     fusion_parameters=report["fusion_parameters"], counts=report["filter_counts"], seconds=report["seconds"])
        per_case[name] = stats
    result["D40"] = per_case
    if args.backend_root:
        results = {}
        for arm in ("D", "A"):
            matrix, digest, _ = fixed_reference(laser, scan_dir, arm)
            lane = dict(anchor_summary_sha256=digest, work_to_scan=matrix.tolist(), cases={})
            for model in ("vggt-1b", "da3"):
                for typ, path in (("common", args.backend_root / f"{arm}-{model}-common-cloud.npz"),
                                  ("native", WORK / "truck" / arm / "fuse" / model / "initial.npz")):
                    _, _, stats = score(path, matrix, None)
                    lane["cases"][f"{typ}-{model}"] = stats
            results[arm] = lane
        result["backend_common_and_native"] = results
    if args.long_revisit:
        _, _, stats = score(args.long_revisit / "initial.npz", transform, None)
        result["D220_revisit"] = stats
    write(args.out / "geometry.json", result)
    with (args.out / "coverage-per-frame.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_rows[0])
        writer.writeheader()
        writer.writerows(csv_rows)
    names = ("rgb", "baseline", "voxel-003", "support-3", "agreement-0015", "confidence-q25", "revisit",
             "trajectory", "overlap-16-8-8")
    selected = [panels[n] for n in names if n in panels]
    for i in range(0, len(selected), 3):
        while len(selected[i:i+3]) < 3:
            selected.append(np.full_like(label, 21))
    if not cv2.imwrite(str(args.out / "D40-frame24-fixed-coverage.jpg"),
                       np.vstack([np.hstack(selected[i:i+3]) for i in range(0,len(selected),3)])):
        raise IOError("Cannot write coverage image")


if __name__ == "__main__":
    args_and_run()
