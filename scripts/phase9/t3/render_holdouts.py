"""Render the frozen T3 holdout from full exports at the Kinect RGB cameras."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from recon.io.common import dump
from scripts.phase9.t3.freeze_holdout import poses, source_paths
from scripts.phase9.visual.input_data import Survey, backproject, digest
from scripts.phase9.visual.render_views import gaussian_renderer, mesh_renderer


def read_json(path):
    return json.loads(path.read_text())


class ExtraHoldout(Survey):
    def __init__(self, old, frozen, protocol_path, *, rebuilt_roster=None):
        self.config = old.config
        self.root = old.root
        self.path = frozen
        published = protocol_path.parent
        protocol = read_json(protocol_path)
        receipt_path = frozen / "freeze_receipt.json"
        receipt = read_json(receipt_path)
        if rebuilt_roster is None:
            if read_json(published / "holdout_freeze_receipt.json") != receipt:
                raise ValueError("Frozen and published receipts disagree")
            roster = published / "extra_91_frames.csv"
        else:
            if digest(receipt_path) != protocol["extra_freeze_receipt_sha256"]:
                raise ValueError("Rebuilt holdout receipt changed")
            roster = rebuilt_roster
        for name, sha in receipt["frozen_sha256"].items():
            if digest(frozen / name) != sha:
                raise ValueError(f"Frozen holdout changed: {name}")
        if digest(roster) != receipt["frozen_sha256"]["frames.csv"]:
            raise ValueError("Published holdout differs from frozen cameras")
        observed = receipt["observed_at_freeze"]
        if rebuilt_roster is not None:
            current = source_paths(old.path, self.root)
            if set(current) != set(observed):
                raise ValueError("Rebuilt holdout receipt has unexpected source names")
        else:
            current = {name: Path(name) for name in observed}
        for name, path in current.items():
            if digest(path) != observed[name]:
                raise ValueError(f"Source changed since holdout freeze: {path}")
        with (frozen / "frames.csv").open(newline="") as stream:
            self.rows = list(csv.DictReader(stream))
        with np.load(frozen / "survey.npz", allow_pickle=False) as data:
            self.K = data["K"]
            self.rgb_poses = data["rgb_c2w"]
            self.depth_poses = data["depth_c2w"]
            self.world_from_mocap = data["T_world_from_mocap"]
            self.holdout = data["holdout"]
            self.train = data["train"]
        size = protocol["evaluation"]["new_holdout_size"]
        if (len(self.rows) != size or len(self.train) or not np.array_equal(self.holdout, np.arange(size))
                or not np.array_equal(self.K, old.K)
                or not np.array_equal(self.world_from_mocap, old.world_from_mocap)
                or any(int(row["frame_id"]) != i or row["training"] != "False" for i, row in enumerate(self.rows))):
            raise ValueError("Unexpected frozen camera or holdout contract")
        mocap = np.loadtxt(self.root / "groundtruth.txt")
        for name, camera in (("rgb", self.rgb_poses), ("depth", self.depth_poses)):
            history = {row[name] for row in old.rows}
            files = {row[name] for row in self.rows}
            if files & history or len(files) != size:
                raise ValueError(f"Holdout reuses {name} files")
            timestamps = np.array([float(row[f"{name}_s"]) for row in self.rows])
            if not np.all(np.diff(timestamps) > 0):
                raise ValueError(f"Unordered timestamps: {name}")
            np.testing.assert_allclose(camera, poses(mocap, timestamps, self.world_from_mocap), rtol=0, atol=1e-9)
        self.native_rays = backproject(640, 480, self.K).astype(np.float32)


def run(survey_path, frozen, model, output, base_path, protocol_path, arm, legacy):
    protocol = read_json(protocol_path)
    if digest(base_path) != protocol["training"]["base_protocol_sha256"]:
        raise ValueError("Historical metric and calibration protocol differs")
    config = read_json(base_path)
    old = Survey(survey_path, config)
    extra = ExtraHoldout(old, frozen, protocol_path)
    width, height = (config["formal"][name] for name in ("width", "height"))
    K = old.intrinsics(width, height)
    if arm == "T0":
        if digest(model) != config["frozen_survey_sha256"]["registered_rgbd_tsdf.ply"]:
            raise ValueError("Reopened TSDF differs from historical Phase VIII baseline")
        render, receipt = mesh_renderer(model, backproject(width, height, K))
    else:
        identity = read_json(model.parent / "identity.json")
        if identity["arm"] != arm:
            raise ValueError(f"Wrong Gaussian export arm: {identity['arm']}")
        if arm == "T3" and identity["metric_protocol_sha256"] != digest(protocol_path):
            raise ValueError("T3 export used a different training protocol")
        render, receipt = gaussian_renderer(model, old, width, height, K)
        import torch

        torch.cuda.reset_peak_memory_stats()
    output.mkdir(parents=True)
    start = perf_counter()
    surveys = [("extra", extra), ("legacy", old)] if legacy else [("extra", extra)]
    frame_ids = {}
    for name, survey in surveys:
        folder = output / name
        folder.mkdir()
        frame_ids[name] = survey.holdout.tolist()
        for index in survey.holdout:
            rgb, depth, alpha = render(survey.rgb_poses[index])
            if not all(np.isfinite(value).all() for value in (rgb, depth, alpha)):
                raise ValueError(f"Non-finite {arm} render: {name}/{index}")
            np.savez(folder / f"{index:03d}.npz", rgb=rgb, depth=depth, alpha=alpha)
            if (len(list(folder.glob("*.npz"))) % 30) == 0:
                print(f"{arm} {name}: rendered through {index}", flush=True)
    if arm != "T0":
        receipt.update(peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                       peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    dump(output / "render_receipt.json", dict(receipt, arm=arm, asset=str(model), frames=frame_ids,
                                             camera_K=K.tolist(), resolution=[width, height],
                                             extra_camera_sha256=digest(frozen / "survey.npz"),
                                             legacy_camera_sha256=digest(survey_path / "survey.npz") if legacy else None,
                                             model_frame="Phase VIII metric world, optical camera +z",
                                             elapsed_s=perf_counter() - start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("survey", "frozen", "model", "output", "base", "protocol"):
        parser.add_argument(name, type=Path)
    parser.add_argument("arm", choices=("T0", "T2", "T3"))
    parser.add_argument("--legacy", action="store_true")
    args = parser.parse_args()
    run(args.survey, args.frozen, args.model, args.output, args.base, args.protocol, args.arm, args.legacy)
