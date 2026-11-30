"""Read Truck's aligned manifest, camera and selection records for depth and fusion."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024**2):
            digest.update(chunk)
    return digest.hexdigest()


def verify_prediction_reuse(source, target_metadata, identity_fields):
    source = source.resolve(strict=True)
    original = read_json(source / "windows.json")
    changed = [key for key in identity_fields if original[key] != target_metadata[key]]
    if changed:
        raise ValueError(f"Prediction reuse requires identical RGBs and inference settings: {changed}")
    target_metadata["prediction_reused_from"] = str(source)
    return source


def reuse_prediction_file(source, dest, validate):
    source_prediction = source / "prediction.npz"
    report = read_json(source / "report.json")
    if sha256(source_prediction) != report["prediction_sha256"]:
        raise ValueError(f"Prediction reuse source differs from its recorded hash: {source_prediction}")
    with np.load(source_prediction, allow_pickle=False) as arrays:
        validate(arrays)
    temporary = dest / "prediction.reuse.npz"
    temporary.unlink(missing_ok=True)
    os.link(source_prediction, temporary)
    temporary.replace(dest / "prediction.npz")
    report["prediction_reused_from"] = str(source_prediction)
    write_json(dest / "report.json", report)
    print(f"{dest.name} reused byte-identical prediction from {source}", flush=True)


@dataclass
class Inputs:
    path: Path
    ids: np.ndarray
    paths: dict
    masks: dict
    size: tuple
    poses: np.ndarray
    K: np.ndarray
    train: np.ndarray
    test: np.ndarray
    identity: dict

    @classmethod
    def load(cls, path):
        path = path.resolve()
        manifest = read_json(path / "manifest.json")
        selection = read_json(path / "selection.json")
        ids = np.asarray([row["frame_id"] for row in manifest["frames"]], dtype=np.int64)
        paths, masks = {}, {}
        for row in manifest["frames"]:
            image_path = Path(row["path"])
            if not image_path.is_absolute():
                image_path = path / image_path
            frame = int(row["frame_id"])
            paths[frame] = image_path.resolve()
            if row.get("mask"):
                mask_path = Path(row["mask"])
                masks[frame] = (path / mask_path).resolve() if not mask_path.is_absolute() else mask_path.resolve()
        with np.load(path / "cameras.npz", allow_pickle=False) as data:
            if not np.array_equal(data["frame_ids"], ids):
                raise ValueError("Camera frame IDs differ from the ordered manifest")
            poses = np.asarray(data["c2w"], dtype=np.float64)
            K = np.asarray(data["K"], dtype=np.float64)
        train = np.sort(np.asarray(selection["train_indices"], dtype=np.int64))
        test = np.sort(np.asarray(selection["test_indices"], dtype=np.int64))
        if (len(ids) != len(paths) or len(train) < 4 or np.any(np.diff(ids) <= 0)
                or np.any(np.diff(train) <= 0) or np.any(np.diff(test) <= 0)
                or np.intersect1d(train, test).size
                or np.any(np.r_[train, test] < 0) or np.any(np.r_[train, test] >= len(ids))):
            raise ValueError("Invalid ordered frame manifest or train/evaluation selection")
        if "train_frame_ids" in selection and set(ids[train]) != set(selection["train_frame_ids"]):
            raise ValueError("Train frame IDs differ from selected manifest indices")
        if "test_frame_ids" in selection and set(ids[test]) != set(selection["test_frame_ids"]):
            raise ValueError("Evaluation frame IDs differ from selected manifest indices")
        rotation = poses[:, :3, :3]
        if (poses.shape != (len(ids), 4, 4) or K.shape != (len(ids), 3, 3)
                or not np.isfinite(poses).all() or not np.isfinite(K).all()
                or not np.allclose(rotation @ rotation.transpose(0, 2, 1), np.eye(3), atol=1e-5)
                or not np.allclose(np.linalg.det(rotation), 1, atol=1e-5)
                or not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-6)
                or not np.allclose(K[:, 2], [0, 0, 1], atol=1e-6)
                or np.any(K[:, [0, 1], [0, 1]] <= 0)):
            raise ValueError("Invalid prepared pinhole camera arrays")
        size = tuple(map(int, manifest["resolution"]))
        if len(size) != 2 or min(size) < 14:
            raise ValueError("Invalid manifest RGB width/height")
        identity = {name: sha256(path / name) for name in ("manifest.json", "selection.json", "cameras.npz")}
        return cls(path, ids, paths, masks, size, poses, K, train, test, identity)

    def select_rows(self, frame_ids):
        frame_ids = np.asarray(frame_ids, np.int64)
        if not np.isin(frame_ids, self.ids).all():
            raise ValueError("Window references unknown frame IDs")
        rows = np.searchsorted(self.ids, frame_ids)
        if not np.isin(rows, self.train).all():
            raise ValueError("A depth window references non-training RGB")
        return rows
