"""Read and validate the exact Phase VIII Freiburg1 Room survey."""

import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from recon.geometry.transforms import resize_K
from recon.io.common import dump


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def backproject(width, height, intrinsic):
    y, x = np.mgrid[:height, :width]
    return np.stack([x, y, np.ones_like(x)], axis=-1) @ np.linalg.inv(intrinsic).T


class Survey:
    def __init__(self, path, config):
        self.path = path.resolve()
        self.config = config
        for name in ("frames.csv", "survey.npz", "survey.json"):
            if digest(path / name) != config["frozen_survey_sha256"][name]:
                raise ValueError(f"Frozen survey hash differs: {name}")
        metadata = json.loads((path / "survey.json").read_text())
        if metadata["metric_registration_gate"] != "PASS":
            raise ValueError("The frozen survey failed its metric registration gate")
        self.root = self.path.parent / "input/rgbd_dataset_freiburg1_room"
        with (path / "frames.csv").open(newline="") as stream:
            self.rows = list(csv.DictReader(stream))
        with np.load(path / "survey.npz", allow_pickle=False) as samples:
            self.K = samples["K"]
            self.rgb_poses = samples["rgb_c2w"]
            self.depth_poses = samples["depth_c2w"]
            self.train = samples["train"]
            self.holdout = samples["holdout"]
            self.world_from_mocap = samples["T_world_from_mocap"]
        self.train_set = set(map(int, self.train))
        self.holdout_set = set(map(int, self.holdout))
        # A new scene has a training-only camera archive. Its query cameras
        # and measurements are outside the arrays visible to the optimizer.
        if config.get("schema") == "fly2twin.phase13.build.v1":
            self.root = Path(metadata["dataset_root"])
            n_train, n_holdout = min(362, config["eligible_training_pairs"]), 0
            if (config["scene"] not in ("fr3", "icl") or n_train < 2
                    or self.train.tolist() != list(range(n_train))
                    or not np.array_equal(self.K, config["K"])
                    or len(self.holdout) or len(self.rows) != n_train
                    or any(row["group"] != "build" for row in self.rows)):
                raise ValueError("Unexpected construction roster or camera calibration")
        else:
            n_train, n_holdout = 362, 91
        if (len(self.train_set) != n_train or len(self.holdout_set) != n_holdout
                or self.train_set & self.holdout_set
                or self.train_set | self.holdout_set != set(range(len(self.rows)))
                or any(int(row["frame_id"]) != i or (row["training"] == "True") != (i in self.train_set)
                       for i, row in enumerate(self.rows))):
            raise ValueError("Camera archive does not match the required disjoint split")
        for poses in (self.rgb_poses, self.depth_poses):
            rotation = poses[:, :3, :3]
            if (poses.shape != (n_train+n_holdout, 4, 4) or not np.isfinite(poses).all()
                    or not np.allclose(rotation @ rotation.transpose(0, 2, 1), np.eye(3), atol=1e-6)
                    or not np.allclose(np.linalg.det(rotation), 1, atol=1e-6)):
                raise ValueError("Invalid optical camera-to-world transforms")
        self.native_rays = backproject(640, 480, self.K).astype(np.float32)

    def rgb(self, frame, width=640, height=480):
        path = self.root / self.rows[frame]["rgb"]
        rgb = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if rgb is None or rgb.shape != (480, 640, 3):
            raise ValueError(f"Missing or invalid RGB image: {path}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        return cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)

    def registered_depth(self, frame, width, height):
        """Transform raw samples to the RGB timestamp then z-buffer at native resolution."""
        path = self.root / self.rows[frame]["depth"]
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.shape != (480, 640) or raw.dtype != np.uint16:
            raise ValueError(f"Missing or invalid depth image: {path}")
        lower, upper = self.config["depth_range_m"]
        z = raw.astype(np.float32) / 5000
        valid = (z >= lower) & (z <= upper)
        points = self.native_rays[valid] * z[valid, None]
        color_from_depth = (np.linalg.inv(self.rgb_poses[frame]) @ self.depth_poses[frame]).astype(np.float32)
        rgb_frame = points @ color_from_depth[:3, :3].T + color_from_depth[:3, 3]
        rgb_frame = rgb_frame[(rgb_frame[:, 2] >= lower) & (rgb_frame[:, 2] <= upper)]
        uv = rgb_frame @ self.K.astype(np.float32).T
        pixels = np.rint(uv[:, :2] / uv[:, 2:3]).astype(np.int32)
        valid = (pixels[:, 0] >= 0) & (pixels[:, 0] < 640) & (pixels[:, 1] >= 0) & (pixels[:, 1] < 480)
        depth = np.full(640 * 480, np.inf, dtype=np.float32)
        np.minimum.at(depth, pixels[valid, 0] + 640 * pixels[valid, 1], rgb_frame[valid, 2])
        # Preserve nearest-source pixel centers when resampling depth and its holes.
        depth = cv2.resize(depth.reshape(480, 640), (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
        mask = np.isfinite(depth)
        depth[~mask] = 0
        return depth, mask

    def intrinsics(self, width, height):
        return resize_K(self.K, width, height, 640, 480)

    def input_audit(self, output):
        archive = self.path.parent / "room_from_validated_ranges.tgz"
        archive_sha = digest(archive)
        if archive_sha != self.config["official_archive_sha256"]:
            raise ValueError("Official TUM archive SHA-256 differs")
        if digest(self.path / "registered_rgbd_tsdf.ply") != self.config["frozen_survey_sha256"]["registered_rgbd_tsdf.ply"]:
            raise ValueError("Historical TSDF hash differs")
        rows = []
        for row in self.rows:
            for role in ("rgb", "depth"):
                relative = row[role]
                rows.append((relative, digest(self.root / relative)))
        for name in ("rgb.txt", "depth.txt", "groundtruth.txt", "accelerometer.txt"):
            rows.append((name, digest(self.root / name)))
        with (output / "raw_inputs.sha256").open("x") as stream:
            for path, sha in rows:
                stream.write(f"{sha}  {path}\n")
        dump(output / "input_audit.json", {
            "archive_sha256": archive_sha,
            "survey_sha256": self.config["frozen_survey_sha256"],
            "raw_frame_files": len(rows) - 4,
            "raw_manifest_sha256": digest(output / "raw_inputs.sha256"),
            "train_ids": self.train.tolist(),
            "holdout_ids": self.holdout.tolist(),
            "K": self.K.tolist(),
            "world_from_mocap": self.world_from_mocap.tolist(),
        })
