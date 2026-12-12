"""Phase X work roots and the two previously observed Freiburg1 Room lists."""

from pathlib import Path
import json

import numpy as np

from scripts.phase9.t3.render_holdouts import ExtraHoldout
from scripts.phase9.visual.input_data import Survey, digest

REPO = Path(__file__).resolve().parents[3]
WORK = REPO.parent / "fly2twin_work"
RUN = WORK / "phase10_tum_quality_20261212/run_001"
TRAINING = RUN / "training"
HISTORY = WORK / "phase9_completion_20261211"
BASE = REPO / "study/phase9/2026-12-11/P0_tum_3dgs/configs/protocol.json"
PROTOCOL = REPO / "study/phase9/2026-12-11/supplement/t3/protocol.json"
SURVEY = WORK / "phase2_20261201/m6_public_rgbd_01/survey"
FROZEN = HISTORY / "t3_holdout_001"
SEED_POINTS = WORK / "phase9_20261211/visual_prepare_001/T2.npz"
R0 = HISTORY / "t3_fit_001/export"
T0 = SURVEY / "registered_rgbd_tsdf.ply"
WIDTH, HEIGHT = 640, 480
CENTER = (160, 120, 480, 360)


def read(path):
    return json.loads(Path(path).read_text())


def old_survey():
    protocol = read(PROTOCOL)["training"]
    if digest(BASE) != protocol["base_protocol_sha256"]:
        raise ValueError("Phase IX input protocol changed")
    return Survey(SURVEY, read(BASE))


def dev_surveys(old):
    return {"legacy": old, "extra": ExtraHoldout(old, FROZEN, PROTOCOL)}


def camera_export_data(survey):
    ids = np.arange(len(survey.rows))
    return {
        "frame_ids": ids,
        "train_indices": survey.train,
        "c2w_m": survey.rgb_poses.astype(np.float32),
        "K_native": np.repeat(survey.K[None], len(ids), axis=0),
        "timestamp_ns": np.array([round(float(row["rgb_s"]) * 1e9) for row in survey.rows], dtype=np.int64),
        "manifest": {"resolution": [WIDTH, HEIGHT], "world_up": [0, 0, 1]},
        "meters_per_unit": 1.0,
        "center": [0.0, 0.0, 0.0],
    }
