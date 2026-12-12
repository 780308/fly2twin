"""CPU evidence helpers for the two Phase IX S20 supplements."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
WORK = REPO.parent / "fly2twin_work"
S20 = REPO.parent / "s20_work"
CAPTURES = Path("/data/dongxianghong/datasets/s20/s20_core_v0.1/captures")
PHASE9 = WORK / "phase9_20261211"
OUT_SOURCE = S20 / "s20_gs_outdoor1"
RAW_MANIFEST = OUT_SOURCE / "outdoor1_input_extract_v2_20260928T125700Z/frame_records.jsonl"
SFM = OUT_SOURCE / "outdoor1_sfm_accelerated_20260929T001023Z"
PREP = OUT_SOURCE / "outdoor1_pgsr_readiness_20261002T075645Z/input_prepare_v2"
VIEWS = WORK / "phase4_20261208/s_ablation_01/S80/input/views.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**21), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stamp(msg):
    return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def pct(values):
    return np.percentile(values, [50, 95]).tolist() if len(values) else None
