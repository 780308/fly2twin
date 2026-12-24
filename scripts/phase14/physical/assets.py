"""Build one sampling arm's observed map, measured floor and collision layer."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from scripts.phase9.engineering import projective_map
from scripts.phase9.navigation import tum_map
from scripts.phase12 import navigation_assets
from scripts.phase12.navigation import MAP_CONFIG, MODEL
from scripts.phase13.physical.freeze import MARGIN, RADIUS

from .common import COUNT, digest, load, read_manifest, write_frozen


SURVEY_FILES = ("survey.npz", "registered_rgbd_tsdf.ply")
GRID = Path("map/observed_free_map.npz")
COLLISION = Path("measured_collision.usdc")
MANIFEST = "manifest.json"


def fused_inputs(manifest, survey, arm):
    data, k, poses = read_manifest(manifest)
    protocol = load(survey / "protocol.json")
    if protocol["input_manifest_sha256"] != digest(manifest):
        raise ValueError("Fusion receipt names a different observation manifest")
    for name in SURVEY_FILES:
        if protocol["frozen_survey_sha256"][name] != digest(survey / name):
            raise ValueError(f"Same-arm fusion digest mismatch: {name}")
    if arm != "fixture":
        expected = np.array([[420, 0, 319.5], [0, 420, 239.5], [0, 0, 1]])
        np.testing.assert_array_equal(k, expected)
        heights = np.array([row["height_m"] for row in data["frames"]])
        sites = [row["site"] for row in data["frames"]]
        if (data["group"] != arm or data["scale"] != 5000 or data["range_m"] != [.5, 6.]
                or protocol["depth_range_m"] != [.5, 6.] or protocol["depth_png_units_per_m"] != 5000
                or len(set(sites)) != COUNT or not np.isin(heights, [.18, 1.4]).all()
                or np.count_nonzero(heights == .18) != {"H": 0, "M90": 90}[arm]):
            raise ValueError(f"Wrong height allocation in {arm}")
        np.testing.assert_allclose(heights, poses[:, 2, 3], atol=1e-7, rtol=0)
    with np.load(survey / "survey.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["K"], k)
        np.testing.assert_allclose(arrays["rgb_c2w"], poses, atol=1e-8, rtol=0)
        np.testing.assert_allclose(arrays["depth_c2w"], poses, atol=1e-8, rtol=0)
        np.testing.assert_array_equal(arrays["T_world_from_mocap"], np.eye(4))
        train = arrays["train"]
        if train.dtype == bool:
            train = np.flatnonzero(train)
        np.testing.assert_array_equal(train, np.arange(COUNT))
        holdout = arrays["holdout"]
        if np.any(holdout) or (len(holdout) and holdout.dtype != bool):
            raise ValueError("Fusion survey retained held-out inputs")
    for row in data["frames"]:
        for role in ("rgb", "depth"):
            if digest(manifest.parent / row[role]) != row["sha256"][role]:
                raise ValueError(f"Fusion input byte mismatch: {row[role]}")
    return data, k, poses


def map_inputs(out, data, k, poses, survey):
    frames = data["frames"]
    # The legacy map helpers name these three ledgers when recording provenance.
    # Both map passes receive exactly these validated, ordered poses directly.
    staging = out / "map_inputs"
    staging.mkdir()
    (staging / "survey.npz").symlink_to(survey / "survey.npz")
    write_frozen(staging / "survey.json", {"metric_registration_gate": "PASS",
                                           "TUM_recommended_ros_default_K": k.tolist()})
    with (staging / "frames.csv").open("x", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("index", "id", "rgb", "depth", "rgb_sha256", "depth_sha256"))
        writer.writerows((i, row["id"], row["rgb"], row["depth"], row["sha256"]["rgb"], row["sha256"]["depth"])
                         for i, row in enumerate(frames))
    np.savez_compressed(staging / "mapping.npz", c2w=poses,
                        names=np.asarray([row["depth"] for row in frames]))
    observations = [(i, (float(i), row["depth"]), 0., pose)
                    for i, (row, pose) in enumerate(zip(frames, poses, strict=True))]
    return staging, (observations, {"source": "same-arm sealed RGB-D", "depth_frames_used": len(observations),
                                    "sequence_clock": "manifest ordering; frame index used as dossier time"})


def build(manifest, survey, arm, out):
    started = perf_counter()
    cv2.setNumThreads(1)
    data, k, poses = fused_inputs(manifest, survey, arm)
    staging, observations = map_inputs(out, data, k, poses, survey)
    strict = out / "strict"
    tum_map.build(staging, MAP_CONFIG, strict, raw=manifest.parent,
                  safety={"envelope_radius_m": RADIUS, "min_margin_m": MARGIN}, observations=observations)
    projective_map.build(staging, strict, out / "map", raw=manifest.parent, supplied_frames=observations)
    # Preserve the actual digest record without retaining a sandbox-absolute symlink.
    (staging / "survey.npz").unlink()
    with np.load(out / GRID, allow_pickle=False) as observed:
        floor_p, floor_f, obst_p, obst_f = navigation_assets.tum_collision(
            survey / "registered_rgbd_tsdf.ply", observed)
    if not len(floor_f) or not len(obst_f):
        raise ValueError(f"Cannot export both measured collider meshes; faces floor={len(floor_f)} obstacle={len(obst_f)}")
    collision = out / COLLISION
    navigation_assets.write_collision(collision, floor_p, floor_f, obst_p, obst_f)
    navigation_assets.add_collision_properties(collision, load(MODEL))
    pairing = None
    if arm != "fixture":
        horizontal = poses.copy()
        horizontal[:, 2, 3] = 0.
        sites = [row["site"] for row in data["frames"]]
        pair_bytes = json.dumps(list(zip(sites, horizontal.tolist(), strict=True)), separators=(",", ":")).encode()
        pairing = {"ordered_site_xy_orientation_sha256": sha256(pair_bytes).hexdigest(),
                   "high_image_sha256": {row["site"]: row["sha256"] for row in data["frames"]
                                         if row["height_m"] == 1.4}}
    write_frozen(out / "build.json", {"arm": arm, "status": "PASS", "input_frames": COUNT,
        "manifest_sha256": digest(manifest), "fusion_protocol_sha256": digest(survey / "protocol.json"),
        "fusion_inputs": {name: digest(survey / name) for name in SURVEY_FILES},
        "map_config_sha256": digest(MAP_CONFIG), "robot_model_sha256": digest(MODEL),
        "assets": {str(path): digest(out / path) for path in (GRID, COLLISION)},
        "triangle_counts": {"support": len(floor_f), "obstacle": len(obst_f)},
        "pairing": pairing, "world": "fixed metric Z-up", "seconds": perf_counter() - started})
