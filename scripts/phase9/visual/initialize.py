"""Build a depth-free, calibrated SfM seed and a matched-count RGB-D seed."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from recon.io.common import dump
from scripts.phase9.visual.input_data import Survey, digest


def project(points, matrix):
    uvz = points @ matrix[:, :3].T + matrix[:, 3]
    return uvz[:, :2] / uvz[:, 2:3], uvz[:, 2]


def triangulate(survey, settings):
    sift = cv2.SIFT_create(nfeatures=settings["sift_max_features"])
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    features = []
    for index in survey.train:
        rgb = survey.rgb(index)
        keypoints, descriptors = sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
        uv = np.asarray([keypoint.pt for keypoint in keypoints], dtype=np.float64)
        pixels = np.clip(np.rint(uv).astype(int), [0, 0], [639, 479]) if len(uv) else np.empty((0, 2), int)
        color = rgb[pixels[:, 1], pixels[:, 0]]
        features.append((uv, descriptors, color))
    poses = survey.rgb_poses[survey.train]
    projections = survey.K @ np.linalg.inv(poses)[:, :3]
    cloud, colors, pairs, matches = [], [], 0, 0
    for i, (uv1, desc1, color1) in enumerate(features):
        if desc1 is None or len(desc1) < 2:
            continue
        for offset in settings["pair_offsets_in_training_order"]:
            j = i + offset
            if j >= len(features) or poses[i, :3, 2] @ poses[j, :3, 2] < settings["min_forward_dot_product"]:
                continue
            if np.linalg.norm(poses[i, :3, 3] - poses[j, :3, 3]) < settings["min_baseline_m"]:
                continue
            uv2, desc2, color2 = features[j]
            if desc2 is None or len(desc2) < 2:
                continue
            ratio = settings["mutual_ratio"]
            forward = {a.queryIdx: a.trainIdx for a, b in matcher.knnMatch(desc1, desc2, k=2)
                       if a.distance < ratio * b.distance}
            backward = {a.queryIdx: a.trainIdx for a, b in matcher.knnMatch(desc2, desc1, k=2)
                        if a.distance < ratio * b.distance}
            mutual = [(a, b) for a, b in forward.items() if backward.get(b) == a]
            pairs += 1
            matches += len(mutual)
            if not mutual:
                continue
            a, b = np.array(mutual).T
            hom = cv2.triangulatePoints(projections[i], projections[j], uv1[a].T, uv2[b].T).T
            finite = np.abs(hom[:, 3]) > 1e-9
            points = hom[finite, :3] / hom[finite, 3:4]
            a, b = a[finite], b[finite]
            p1, z1 = project(points, projections[i])
            p2, z2 = project(points, projections[j])
            ray1 = points - poses[i, :3, 3]
            ray2 = points - poses[j, :3, 3]
            cosine = np.sum(ray1 * ray2, axis=1) / np.maximum(np.linalg.norm(ray1, axis=1) * np.linalg.norm(ray2, axis=1), 1e-9)
            good = (z1 >= .25) & (z2 >= .25) & (z1 <= settings["max_range_m"]) & (z2 <= settings["max_range_m"])
            good &= (cosine <= np.cos(np.deg2rad(settings["min_parallax_deg"])))
            good &= np.maximum(np.linalg.norm(p1 - uv1[a], axis=1), np.linalg.norm(p2 - uv2[b], axis=1)) <= settings["max_reprojection_px"]
            cloud.append(points[good])
            colors.append((color1[a[good]].astype(np.float32) + color2[b[good]]) / 510)
    xyz, rgb = np.concatenate(cloud), np.concatenate(colors)
    count = len(xyz)
    _, ids = np.unique(np.floor(xyz / settings["voxel_m"]).astype(int), axis=0, return_index=True)
    return xyz[ids], rgb[ids], dict(pairs=pairs, mutual_matches=matches, triangulated=count, occupied_voxels=len(ids))


def prepare(survey_path, output, config):
    cv2.setNumThreads(4)
    cv2.setRNGSeed(config["seed"])
    survey = Survey(survey_path, config)
    output.mkdir(parents=True)
    survey.input_audit(output)
    xyz, rgb, receipt = triangulate(survey, config["rgb_initialization"])
    rng = np.random.default_rng(config["seed"])
    count = min(config["max_initial_points"], len(xyz))
    if count < 1000:
        raise ValueError(f"Only {count} valid RGB-only points")
    indexes = rng.choice(len(xyz), count, replace=False)
    np.savez(output / "T1.npz", points=xyz[indexes].astype("f4"), colors=rgb[indexes].astype("f4"))
    with np.load(survey_path / "survey.npz", allow_pickle=False) as raw:
        points, colors = raw["points"], raw["colors"]
    if len(points) < count:
        raise ValueError("RGB-D seed cannot match the SfM seed point budget")
    indexes = rng.choice(len(points), count, replace=False)
    np.savez(output / "T2.npz", points=points[indexes].astype("f4"), colors=colors[indexes].astype("f4"))
    dump(output / "initialization.json", {
        "world": "Same unscaled right-handed Z-up metres as Phase VIII TSDF",
        "T1": dict(receipt, count=count, method="Training RGB SIFT matches triangulated under fixed mocap"),
        "T2": dict(count=count, source_points=len(points), method="Train-only RGB-D TSDF surface samples in frozen survey"),
        "initial_sha256": {arm: digest(output / f"{arm}.npz") for arm in ("T1", "T2")},
        "training_frames": survey.train.tolist(),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    prepare(args.survey, args.output, json.loads(args.config.read_text()))
