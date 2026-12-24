"""Read sealed physical-test inputs and preserve their path identity."""

from pathlib import Path
import re

import numpy as np

import json

from scripts.phase13.physical.freeze import MARGIN, RADIUS, digest, write_frozen


FRAME = "Z_UP_m"
SCAN_SIZE = (640, 480)
COUNT = 362
KINDS = ("natural", "diagnostic", "legacy_regression")
SPLITS = ("dev", "confirm", "regression")
ARMS = ("H", "M90")
CHECKERS = ("grid", "loaded_collision", "combined")
RADII = {"body": RADIUS, "with_margin": RADIUS + MARGIN}
STATES = ("PASS", "BLOCKED", "UNKNOWN")


def load(path):
    return json.loads(path.read_text())


def read_manifest(path):
    data = load(path)
    frames = data["frames"]
    k = np.asarray(data["K"], dtype=float)
    names = [row["id"] for row in frames]
    poses = np.asarray([row["c2w"] for row in frames], dtype=float)
    if poses.shape != (COUNT, 4, 4):
        raise ValueError("Expected 362 calibrated 4×4 camera-to-world matrices")
    rotations = poses[:, :3, :3]
    if ((data["width"], data["height"]) != SCAN_SIZE or len(frames) != COUNT
            or len(set(names)) != len(names) or k.shape != (3, 3)
            or k[0, 1] or k[1, 0] or not np.isfinite(k).all()
            or k[0, 0] <= 0 or k[1, 1] <= 0 or not np.array_equal(k[2], [0, 0, 1])
            or not np.isfinite(poses).all()
            or not np.allclose(poses[:, 3], [0, 0, 0, 1], rtol=0, atol=1e-9)
            or not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-7)
            or not np.allclose(np.linalg.det(rotations), 1, atol=1e-7)):
        raise ValueError("Expected 362 distinct calibrated 640×480 OpenCV c2w frames")
    for role in ("rgb", "depth"):
        seen = set()
        for row in frames:
            name = Path(row[role])
            if (name.parts != (role, name.name) or name.suffix != ".png" or name in seen
                    or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"][role])):
                raise ValueError(f"Invalid {role} path or digest: {name}")
            seen.add(name)
    return data, k, poses


def read_paths(path, split):
    doc = load(path)
    if (doc["schema_version"], doc["frame"], doc["split"]) != (1, FRAME, split):
        raise ValueError(f"Unexpected schema, frame or split: {path}")
    rows = doc["paths"]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Repeated path ID: {path}")
    for row in rows:
        points = np.asarray([row["start"], row["goal"]], dtype=float)
        if (points.shape != (2, 3) or not np.isfinite(points).all() or not (points[:, 2] == 0).all()
                or not np.isclose(np.linalg.norm(points[0] - points[1]), .4, rtol=0, atol=1e-7)
                or row["kind"] not in KINDS
                or (row["kind"] == "legacy_regression") != (split == "regression")):
            raise ValueError(f"Invalid frozen path: {row['id']}")
    return doc


def path_receipt(split, paths, **fields):
    return dict(schema_version=1, frame=FRAME, split=split, paths=paths, **fields)


def agreement(row, radii=RADII):
    for radius in radii:
        if row[radius]["status"] not in STATES:
            raise ValueError(f"Unexpected {radius} state")


def geometry_fields(row):
    return {field: row[field] for field in ("id", "kind", "start", "goal")}


def verify_exact_rows(expected, actual):
    if [geometry_fields(row) for row in expected] != [geometry_fields(row) for row in actual]:
        raise ValueError("Prediction or reference changed frozen membership, path order or endpoints")
