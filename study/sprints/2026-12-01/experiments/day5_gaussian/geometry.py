"""Build a constant laser-depth evaluation domain on the D40 development cameras."""

import argparse
import json
from pathlib import Path

import numpy as np

from recon.geometry.transforms import resize_K
from recon.io.common import digest, dump


def laser_depth(xyz, pose, K, width, height):
    xyz_camera = (xyz - pose[:3, 3]) @ pose[:3, :3]
    xyz_camera = xyz_camera[xyz_camera[:, 2] > 0]
    uv = xyz_camera @ K.T
    pixels = np.rint(uv[:, :2] / uv[:, 2, None]).astype(np.int64)
    valid = ((pixels >= 0) & (pixels < [width, height])).all(axis=1)
    x, y = pixels[valid].T
    zbuffer = np.full((height, width), np.inf, dtype=np.float32)
    np.minimum.at(zbuffer, (y, x), xyz_camera[valid, 2])
    return zbuffer


def prepare(work, prepared, output, width):
    import open3d as o3d

    ground_truth = work / "data/sources/truck_tnt_gt"
    scan_path, crop_path = (ground_truth / f"Truck.{ext}" for ext in ("ply", "json"))
    alignment_path = work / "truck/D/laser/vggt-1b/summary.json"
    alignment = json.loads(alignment_path.read_text())
    if (digest(scan_path), digest(crop_path)) != (alignment["gt_sha256"], alignment["crop_sha256"]):
        raise ValueError("The official scan/crop differs from verified Truck D evaluation")
    camera_fit = alignment["trajectory"]
    work_to_m = np.asarray(camera_fit["work_to_gt_initial"])
    m_per_work = camera_fit["meters_per_work_unit"]
    if not np.isclose(np.cbrt(np.linalg.det(work_to_m[:3, :3])), m_per_work):
        raise ValueError("Invalid scale on camera-based alignment")
    # Verify that D40 really preserves the D working coordinate frame.
    full_prepared = work / "data/prepared/D/cameras.npz"
    with np.load(prepared / "cameras.npz", allow_pickle=False) as local, np.load(full_prepared, allow_pickle=False) as full:
        full_ix = np.searchsorted(full["frame_ids"], local["frame_ids"])
        for key in ("frame_ids", "c2w", "K"):
            np.testing.assert_array_equal(local[key], full[key][full_ix])
        indices = json.loads((prepared / "selection.json").read_text())["test_indices"]
        poses, K, ids = (local[key][indices] for key in ("c2w", "K", "frame_ids"))
        native_w, native_h = local["resolution"]
    height = round(width * native_h / native_w)
    K = resize_K(K, width, height, native_w, native_h)
    crop = o3d.visualization.read_selection_polygon_volume(str(crop_path))
    scan = o3d.io.read_point_cloud(str(scan_path))
    cropped = crop.crop_point_cloud(scan)
    inverse = np.linalg.inv(work_to_m)
    points = np.asarray(cropped.points) @ inverse[:3, :3].T + inverse[:3, 3]
    depths = np.stack([laser_depth(points, pose, intrinsics, width, height) * m_per_work
                       for pose, intrinsics in zip(poses, K)])
    output.mkdir(parents=True)
    np.savez_compressed(output / "fixed-laser-depth.npz", frame_ids=ids, optical_z_m=depths)
    dump(output / "geometry.json", dict(alignment=str(alignment_path), alignment_sha256=digest(alignment_path),
         work_to_scan=work_to_m.tolist(), meters_per_work_unit=m_per_work, alignment_inputs="220 full-D training camera centers; no ICP",
         camera_pair_dev_p90_m=camera_fit["dev_p90_m"], native_scan_count=len(scan.points), cropped_scan_count=len(points),
         laser_depth_pixels=dict(zip(map(str, ids), np.isfinite(depths).sum(axis=(1, 2)).tolist())),
         scan_sha256=alignment["gt_sha256"], crop_sha256=alignment["crop_sha256"],
         cameras_sha256=digest(prepared / "cameras.npz"), resolution=[width, height],
         protocol="fixed historical camera-only Sim(3); reproject every cropped laser point, nearest camera-z per integer pixel",
         projection_limit="Projected laser samples form a fixed visible-surface proxy; unmatched foreground occlusions can affect the comparison.",
         alpha_threshold=0.5, match_threshold_m=0.05))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "prepared", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--width", type=int, default=640)
    args = parser.parse_args()
    prepare(args.work, args.prepared, args.output, args.width)
