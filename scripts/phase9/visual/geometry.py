"""Measure cloud distances on held-out camera rays and independently reopen T0 geometry."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from recon.io.common import dump
from scripts.phase9.visual.input_data import Survey, backproject, digest


def distributions(values):
    if len(values) == 0:
        return dict(n=0, mean_m=None, p50_m=None, p90_m=None, p95_m=None)
    p50, p90, p95 = np.percentile(values, [50, 90, 95])
    return dict(n=len(values), mean_m=float(np.mean(values)), p50_m=float(p50), p90_m=float(p90), p95_m=float(p95))


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(survey_path, render_paths, output, config, step):
    cv2.setNumThreads(2)
    survey = Survey(survey_path, config)
    mesh_path = survey_path / "registered_rgbd_tsdf.ply"
    if digest(mesh_path) != config["frozen_survey_sha256"][mesh_path.name]:
        raise ValueError("Wrong TSDF reference")
    tsdf = o3d.io.read_triangle_mesh(str(mesh_path))
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(tsdf))
    width, height = (config["formal"][name] for name in ("width", "height"))
    stride = np.s_[::step, ::step]
    rays = backproject(width, height, survey.intrinsics(width, height))[stride].astype("f4")
    output.mkdir(parents=True)
    arms = ("T0", "T1", "T2")
    labels = ("pred_to_raw", "raw_to_pred", "pred_to_tsdf")
    samples = {arm: {label: [] for label in labels} for arm in arms}
    frames = []
    for index in survey.holdout:
        depth, valid = survey.registered_depth(index, width, height)
        outputs = []
        for path in render_paths:
            with np.load(path / f"{index:03d}.npz", allow_pickle=False) as data:
                outputs.append((data["depth"][stride], data["alpha"][stride]))
        common = valid[stride] & np.logical_and.reduce([(z > 0.) & (a >= config["prediction_alpha_min"])
                                                       for z, a in outputs])
        pose = survey.rgb_poses[index]
        origins = pose[:3, 3].astype("f4")
        world_rays = rays[common] @ pose[:3, :3].astype("f4").T
        raw = origins + world_rays * depth[stride][common, None]
        raw_tree = cKDTree(raw)
        for arm, (z, _) in zip(arms, outputs):
            predicted = origins + world_rays * z[common, None]
            pred_tree = cKDTree(predicted)
            a = raw_tree.query(predicted, workers=1)[0]
            b = pred_tree.query(raw, workers=1)[0]
            c = scene.compute_distance(o3d.core.Tensor(predicted), nthreads=2).numpy()
            frames.append(dict(frame_id=int(index), arm=arm, common_sampled_points=len(predicted),
                               **{f"{label}_{key}": value for label, distance in zip(labels, (a, b, c))
                                  for key, value in distributions(distance).items()}))
            for label, distance in zip(labels, (a, b, c)):
                samples[arm][label].append(distance)

    results = []
    for arm, values in samples.items():
        stats = {f"{label}_{key}": value for label, parts in values.items()
                 for key, value in distributions(np.concatenate(parts)).items()}
        results.append(dict(arm=arm, **stats))
    write_csv(output / "geometric_distances.csv", results)
    write_csv(output / "geometric_per_frame.csv", frames)
    dump(output / "geometry_receipt.json", {
        "frames": len(survey.holdout), "step_in_resized_pixels": step, "tsdf_sha256": digest(mesh_path),
        "metrics": "3D nearest Euclidean distance on guaranteed common held-out camera rays; each direction computed separately. "
                   "Third distance queries the exact triangle surface; T0 gives the renderer/ray self-distance control.",
        "sampling": "Same fixed stride, sensor mask and common model visibility for all arms",
        "interpretation": "View-conditioned common-support visible point distances; no off-view or watertight surface claim."
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--renders", nargs=3, type=Path, required=True)
    parser.add_argument("--step", type=int, default=6)
    args = parser.parse_args()
    run(args.survey, args.renders, args.output, json.loads(args.config.read_text()), args.step)
