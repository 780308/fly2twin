"""Truth-side Q5/Q20 and colour diagnostics for the fixed A and W at the same camera."""
import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from scripts.phase12.runtime import read, sha, write
from scripts.phase13.mesh import Mesh, rays
from scripts.phase14.sensor.scene import pixel_rays
from scripts.phase15.room_sensor import Room
from scripts.phase16.gallery import HEIGHT, K, WIDTH, read_rgb, reopened_hits

from . import __main__ as pipeline
from .geometry import pose_metrics
from .world import VanGogh, open_icl

SEEN = ("hall_dev", "hall_confirm", "icl_old")
UNSEEN = ("room17", "route17")


def identity(root, dataset):
    new, work, phase14, phase16 = pipeline.paths(root)
    phase15 = work / "phase15_task_real2sim/room"
    hall = phase15 / "prep_001"
    hall_a = phase15 / "build_001/package/M90/scene"
    hall_cameras = hall / "lists/gallery_low.json"
    if dataset == "hall_dev":
        return dict(scene=hall_a, manifest=hall / "capture_001/confirm/manifest.json",
                    truth=hall / "lists/confirm_low.json", gallery=hall_cameras, world=None)
    if dataset == "hall_confirm":
        return dict(scene=hall_a, manifest=phase16 / "room/holdout_confirm_001/manifest.json",
                    truth=phase16 / "room/geometry_holdout_001/poses.json", gallery=hall_cameras,
                    world=Room(hall / "source/skokloster-castle.glb", color=True))
    if dataset == "icl_old":
        return dict(scene=phase14 / "package/M90/scene", manifest=phase14 / "capture/confirm/data/manifest.json",
                    truth=phase14 / "lists/confirm_low.json", gallery=phase14 / "lists/gallery_low.json",
                    world=None)
    item = new[dataset]
    if dataset == "room17":
        world = VanGogh(root / "new_room_001/source/van-gogh-room.glb", color=True)
    else:
        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
        world = open_icl(work / "phase13_real2sim", color=True)
    return dict(scene=item["scene"], manifest=item["query"] / "manifest.json", truth=item["truth"],
                gallery=item["cameras"], world=world)


def fraction(a, b):
    return a / b if b else None


def counts_and_color(w_rgb, w_z, a_rgb, a_z):
    w = np.isfinite(w_z) & (w_z > 0)
    a = np.isfinite(a_z) & (a_z > 0)
    both = w & a
    error = np.abs(w_z - a_z)
    q5 = both & (error <= .05)
    q20 = both & (error <= .20)
    rgb_err = a_rgb.astype(np.int16) - w_rgb.astype(np.int16)
    min_z = minimum_filter(a_z, size=3)
    max_z = maximum_filter(a_z, size=3)
    boundary = a & ((min_z <= 0) | (max_z - min_z > .02 + .01 * a_z))
    a_gray = cv2.cvtColor(a_rgb, cv2.COLOR_RGB2GRAY).astype("f4")
    kernel = (16, 16)
    mean_z = cv2.boxFilter(a_gray, -1, kernel)
    sigma2 = cv2.boxFilter(a_gray * a_gray, -1, kernel) - mean_z * mean_z
    interior = ~maximum_filter((~a).astype("u1"), size=16).astype(bool)
    interior[:8] = interior[-8:] = False
    interior[:, :8] = interior[:, -8:] = False
    n_w, n_both = int(w.sum()), int(both.sum())
    return dict(
        w_valid=n_w, a_valid=int(a.sum()), shared=n_both, a_missing_on_w=int((w & ~a).sum()),
        q5_good=int(q5.sum()), q20_good=int(q20.sum()), q5=fraction(int(q5.sum()), n_w),
        q20=fraction(int(q20.sum()), n_w), shared_coverage=fraction(n_both, n_w),
        a_depth_edge_risk=int(boundary.sum()), a_first_hit_gt_10m=int((a & (a_z > 10)).sum()),
        w_first_hit_gt_10m=int((w & (w_z > 10)).sum()),
        a_valid_textured_16px_centers=int((interior & (sigma2 >= 25)).sum()),
        a_valid_16px_centers=int(interior.sum()), median_abs_depth_m=float(np.median(error[both])) if n_both else None,
        rgb_mae_shared=float(np.abs(rgb_err[both]).mean()) if n_both else None,
        rgb_mean_a_minus_w_shared=rgb_err[both].mean(axis=0).tolist() if n_both else None,
        rgb_mae_q20=float(np.abs(rgb_err[q20]).mean()) if q20.any() else None,
    )


def file_rgb(root, row):
    path = root / row["rgb"]
    if sha(path) != row["sha256"]["rgb"]:
        raise ValueError(f"W RGB digest changed: {path}")
    return read_rgb(path)


def native_z(root, row, frame):
    path = root / row["z"]
    if row["c2w"] != frame["c2w"] or sha(path) != row["sha256"]["z"]:
        raise ValueError(f"Stored W z disagrees with the frozen camera or digest: {path}")
    z = np.load(path, allow_pickle=False)
    if z.shape != (HEIGHT, WIDTH) or z.dtype != np.float32 or not np.isfinite(z).all() or np.any(z < 0):
        raise ValueError(f"Invalid stored W z: {path}")
    return z


def fingerprint(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def aggregate(rows):
    def average(key):
        values = [row[key] for row in rows if row[key] is not None]
        return mean(values) if values else None

    n = sum(r["w_valid"] for r in rows)
    out = {"N": len(rows), "w_valid": n, "A_first_hit_gt_10m": sum(r["a_first_hit_gt_10m"] for r in rows),
           "W_first_hit_gt_10m": sum(r["w_first_hit_gt_10m"] for r in rows)}
    for key, numerator in (("q5", "q5_good"), ("q20", "q20_good"), ("shared_coverage", "shared")):
        success = sum(r[numerator] for r in rows)
        out[key] = {"numerator": success, "denominator": n, "pixel_ratio": fraction(success, n),
                    "frame_mean": average(key)}
    out["rgb_mae_shared_frame_mean"] = average("rgb_mae_shared")
    return out


def analyze(root, dataset, out):
    t0 = perf_counter()
    item = identity(root, dataset)
    poses = read(item["truth"])
    frames = poses["frames"]
    references = read(item["gallery"])["frames"]
    frozen = {row["id"]: row for row in read(item["manifest"])["frames"]}
    if len(frames) != 40 or poses["K"] != K or len(references) != 96:
        raise ValueError(f"Incorrect frozen query/reference data: {dataset}")
    aligned, _, _ = pose_metrics(frames, references)
    calibration = np.asarray(K)
    patch = rays(WIDTH, HEIGHT, calibration)
    wrays = pixel_rays(calibration, WIDTH, HEIGHT)
    mesh = Mesh(item["scene"] / "scene.usda")
    rows = []
    for i, frame in enumerate(frames):
        key = frame["id"]
        pose = np.asarray(frame["c2w"])
        truth = frozen[key]
        w_rgb = file_rgb(item["manifest"].parent, truth)
        world = item["world"]
        if world is None:
            w_z = native_z(item["manifest"].parent, truth, frame)
        else:
            w_image, w_z = (world.render(calibration, pose) if isinstance(world, Room) else
                            world.render(wrays, pose)[:2])
            if not np.array_equal(w_rgb, w_image):
                raise ValueError(f"Independent W render did not match the sealed RGB: {dataset}, {key}")
        a_rgb, a_z = reopened_hits(mesh, patch, pose)
        dd = aligned[i]
        band = "no_same_heading" if not np.isfinite(dd) else "le_0.25m" if dd <= .25 else (
               "0.25_to_0.50m" if dd <= .50 else "gt_0.50m")
        rows.append(dict(dataset=dataset, id=key, segment=frame["segment"], distance_band=band,
          nearest_same_heading_m=float(dd) if np.isfinite(dd) else None,
          **counts_and_color(w_rgb, w_z, a_rgb, a_z),
          w_rgb_file_sha256=truth["sha256"]["rgb"], w_z_array_sha256=fingerprint(w_z),
          a_rgb_array_sha256=fingerprint(a_rgb), a_z_array_sha256=fingerprint(a_z)))
    out.mkdir(parents=True)
    with (out / "frames.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    segments = sorted({row["segment"] for row in rows})
    bands = sorted({row["distance_band"] for row in rows})
    result = dict(dataset=dataset, uses_truth=True, elapsed_s=perf_counter() - t0, frames_sha256=sha(out / "frames.csv"),
                  artifact_sha256=mesh.deps, poses_sha256=sha(item["truth"]), w_input_sha256=sha(item["manifest"]),
                  gallery_cameras_sha256=sha(item["gallery"]), aggregate=aggregate(rows),
                  by_segment={key: aggregate([row for row in rows if row["segment"] == key]) for key in segments},
                  by_distance={key: aggregate([row for row in rows if row["distance_band"] == key]) for key in bands})
    write(out / "summary.json", result)
    print(dataset, result["aggregate"], flush=True)


def main():
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", choices=SEEN + UNSEEN, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--score-receipt", type=Path)
    args = parser.parse_args()
    if args.dataset in UNSEEN and (args.score_receipt is None or not args.score_receipt.is_file()):
        raise SystemExit("New truth-side diagnostics require the sealed scoring receipt")
    root = args.root.resolve(strict=True)
    analyze(root, args.dataset, args.out)
    if args.score_receipt is not None:
        write(args.out / "score_parent.json", dict(path=str(args.score_receipt), sha256=sha(args.score_receipt)))


if __name__ == "__main__":
    main()
