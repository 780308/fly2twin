"""Compare fixed 3D samples of the reopened models' visible surface proxies."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from recon.geometry.transforms import resize_K
from recon.io.common import digest, dump, load_json


def surface(z_m, xx, yy, pose, k, unit_to_meter, transform):
    z_work = z_m / unit_to_meter
    optical = np.column_stack(((xx - k[0, 2]) * z_work / k[0, 0],
                               (yy - k[1, 2]) * z_work / k[1, 1], z_work))
    world = optical @ pose[:3, :3].T + pose[:3, 3]
    return world @ transform[:3, :3].T + transform[:3, 3]


def compare(a, b):
    distances = cKDTree(b).query(a, k=1, workers=2)[0]
    return dict(mean=float(np.mean(distances)), median=float(np.median(distances)),
                p90=float(np.quantile(distances, .9)), under_5_cm=float((distances < .05).mean()))


def main(history, r1, root, seed):
    matrix = load_json(history / "frozen.json")
    reference = Path(matrix["reference"])
    metadata = load_json(reference / "geometry.json")
    transform = np.asarray(metadata["work_to_scan"])
    scale = metadata["meters_per_work_unit"]
    np.testing.assert_allclose(np.linalg.svd(transform[:3, :3], compute_uv=False), scale)
    prepared = Path(matrix["prepared"]) / "cameras.npz"
    with np.load(prepared, allow_pickle=False) as data:
        ids, poses = data["frame_ids"], data["c2w"]
        K = resize_K(data["K"], *metadata["resolution"], *data["resolution"])
    drawn = 3000
    rng = np.random.default_rng(41208)
    with np.load(reference / "fixed-laser-depth.npz", allow_pickle=False) as laser:
        frames, depths = laser["frame_ids"], laser["optical_z_m"]
    assert frames.tolist() == matrix["dev_ids"]
    result = root / f"G3-seed{seed}" / "evaluation"
    arms = {arm: r1 / "reopened" / f"{arm}-seed{seed}" for arm in ("G0", "G1")}
    arms["G3"] = result / "pixels"
    accum = {arm: [] for arm in arms}
    targets = []
    rows = []
    sample_indices = {}
    for frame, laser in zip(frames, depths):
        j = np.searchsorted(ids, frame)
        assert ids[j] == frame
        pixels = rng.choice(np.flatnonzero(np.isfinite(laser)), drawn, replace=False)
        sample_indices[str(frame)] = pixels
        yy, xx = np.unravel_index(pixels, laser.shape)
        laser_cloud = surface(laser[yy, xx], xx, yy, poses[j], K[j], scale, transform)
        targets.append(laser_cloud)
        for arm, folder in arms.items():
            with np.load(folder / f"{frame}.npz", allow_pickle=False) as saved:
                z, alpha = saved["z_m"][yy, xx], saved["alpha"][yy, xx]
            active = np.isfinite(z) & (z > 0) & (alpha >= .5)
            model = surface(z[active], xx[active], yy[active], poses[j], K[j], scale, transform)
            accum[arm].append(model)
            table = dict(frame_id=int(frame), arm=arm, model_points=len(model), laser_points=len(laser_cloud))
            for source, target, label in ((model, laser_cloud, "model_to_laser"), (laser_cloud, model, "laser_to_model")):
                table.update({f"{label}_{name}": value for name, value in compare(source, target).items()})
            rows.append(table)
    np.savez(result / "sample_pixels.npz", **sample_indices)
    with (result / "surface_distance_by_view.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    laser = np.concatenate(targets)
    all_values = {}
    for arm, projected in accum.items():
        model = np.concatenate(projected)
        all_values[arm] = dict(model_points=len(model), laser_points=len(laser), model_to_laser=compare(model, laser),
                               laser_to_model=compare(laser, model))
    dump(result / "surface_distance.json", dict(seed=seed, sampled_per_fixed_laser_projection=drawn,
         sample_seed=41208, sample_source="finite pixels in frozen laser footprint; independent of the models",
         surface_source="alpha-qualified expected-z pixel backprojections against frozen integer-pixel laser backprojections",
         domain="visible sampled surfaces across 31 development views, each cropped to fixed laser pixel footprint; pooled views duplicate surfaces",
         metric_unit="m", work_to_scan=transform.tolist(), native_camera_sha256=digest(prepared),
         laser_sha256=digest(reference / "fixed-laser-depth.npz"),
         sample_pixels_sha256=digest(result / "sample_pixels.npz"), arms=all_values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("r1", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=(42, 43), default=42)
    args = parser.parse_args()
    main(args.history, args.r1, args.root, args.seed)
