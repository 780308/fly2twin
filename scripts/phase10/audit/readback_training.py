"""Audit native input cache, optimizer visits, and checkpoint-to-PLY lineage."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .recompute_views import registered_native_depth, sha256
from recon.io.ply import read_ply


def inspect(run, checkpoint_path, export_dir, output):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    freeze = json.loads((run / "audit/split.json").read_text())
    cache = run / "training/input_cache"
    receipt = json.loads((cache / "receipt.json").read_text())
    if receipt["frames"] != freeze["train_ids"] or len(receipt["frames"]) != 362:
        raise ValueError("Training cache uses different frame IDs.")
    expected = set(receipt["frames"])
    raw = Path(freeze["dataset_root"])
    survey_path = Path(freeze["historical_survey"]) / "survey.npz"
    with (run / "audit/train.csv").open(newline="") as handle:
        rows = {int(row["frame_id"]): row for row in csv.DictReader(handle)}
    if set(rows) != expected or set(map(int, receipt["raw_inputs_sha256"])) != expected:
        raise ValueError("Training cache identities disagree with the frozen roster.")
    for ident, row in rows.items():
        for domain in ("rgb", "depth"):
            if sha256(raw / row[domain]) != receipt["raw_inputs_sha256"][str(ident)][domain]:
                raise ValueError(f"Training content hash mismatch at {domain}/{ident}")
    for name, sig in receipt["arrays_sha256"].items():
        if sha256(cache / name) != sig:
            raise ValueError(f"Training cache changed: {name}")
    frames = receipt["frames"]
    rgb, depth, mask = [np.load(cache / f"{key}.npy", mmap_mode="r", allow_pickle=False) for key in ("rgb", "depth", "mask")]
    for a, shape, dtype in ((rgb, (362,480,640,3), np.uint8), (depth, (362,480,640), np.float32),
                            (mask, (362,480,640), np.bool_)):
        if a.shape != shape or a.dtype != dtype:
            raise ValueError("Unexpected cached training sample grid or dtype.")
    checked = sorted(set([94, 95, 275, *np.asarray(frames)[::29].tolist()]))
    mask_delta, depth_delta = {}, {}
    with np.load(survey_path, allow_pickle=False) as survey:
        for ident in checked:
            i = frames.index(ident)
            row = rows[ident]
            truth = cv2.cvtColor(cv2.imread(str(raw / row["rgb"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            np.testing.assert_array_equal(rgb[i], truth)
            z = registered_native_depth(raw / row["depth"], survey["rgb_c2w"][ident],
                                        survey["depth_c2w"][ident], survey["K"])
            defined = np.isfinite(z)
            common = defined & mask[i]
            mask_delta[ident] = int(np.count_nonzero(defined ^ mask[i]))
            depth_delta[ident] = float(np.max(abs(depth[i][common] - z[common])))
    cp = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = cp["config"]
    if config["cache_receipt_sha256"] != sha256(cache / "receipt.json"):
        raise ValueError("Checkpoint did not use the audited cache.")
    for key in ("fixed_pose", "fixed_intrinsics", "fixed_exposure"):
        if config[key] is not True:
            raise ValueError(f"Unexpected optimization enablement: {key}")
    seed_path = Path(config["init"])
    if sha256(seed_path) != config["init_sha256"]:
        raise ValueError("Initialization bytes do not match the checkpoint.")
    if config["arm"] == "H2":
        initialization = json.loads(seed_path.with_suffix(".json").read_text())
        if (initialization["train_frames"] != frames or initialization["output_sha256"] != config["init_sha256"]
                or initialization["cache_receipt_sha256"] != config["cache_receipt_sha256"]):
            raise ValueError("Occupied-voxel seed source is not the audited training cache.")
    else:
        initialization = json.loads((seed_path.parent / "initialization.json").read_text())
        if initialization["training_frames"] != frames or initialization["initial_sha256"]["T2"] != config["init_sha256"]:
            raise ValueError("Metric seed source does not match Phase IX training-only provenance.")
    if len(cp["sequence"]) != cp["iteration"] or set(cp["sequence"]) != expected:
        raise ValueError("Unexpected checkpoint view sequence.")
    visits = Counter(cp["sequence"])
    np.testing.assert_array_equal(cp["visits"], [visits[frame] for frame in frames])
    rng = np.random.default_rng(config["seed"])
    ordinal = np.asarray(frames)
    expected_sequence = []
    while len(expected_sequence) < cp["iteration"]:
        expected_sequence.extend(ordinal[rng.permutation(len(frames))].tolist())
    np.testing.assert_array_equal(cp["sequence"], expected_sequence[:cp["iteration"]])
    identity = json.loads((export_dir.parent / "identity.json").read_text())
    if identity["checkpoint_sha256"] != sha256(checkpoint_path):
        raise ValueError("Scene references a different checkpoint.")
    for name, sig in identity["export_sha256"].items():
        if sha256(export_dir / name) != sig:
            raise ValueError(f"Scene export asset changed: {name}")
    ply = read_ply(export_dir / "gaussians.ply")
    splats = {key: tensor.numpy() for key,tensor in cp["splats"].items()}
    file_fields = {
        "means": list("xyz"), "scales": [f"scale_{k}" for k in range(3)],
        "quats": [f"rot_{k}" for k in range(4)], "sh0": [f"f_dc_{k}" for k in range(3)],
        "shN": [f"f_rest_{k}" for k in range(45)], "opacities": ["opacity"],
    }
    max_delta = dict.fromkeys(file_fields, 0.)
    for a in range(0, len(ply), 100_000):
        b = slice(a, a+100_000)
        values = {}
        for key, names in file_fields.items():
            column = np.column_stack([ply[field][b] for field in names])
            source = splats[key][b]
            if key == "shN":
                source = source.transpose(0, 2, 1).reshape(len(column), 45)
            elif key == "quats":
                source = source / np.linalg.norm(source, axis=1, keepdims=True)
            else:
                source = source.reshape(column.shape)
            values[key] = float(np.max(abs(column - source)))
        max_delta = {key: max(max_delta[key], values[key]) for key in values}
    if any(value != 0. for value in max_delta.values()):
        raise ValueError("Checkpoint floats differ from exported PLY projection.")
    proof = dict(
        tool="CPU raw-cache and checkpoint readback", training_paths_verified=len(rows)*2, training_views=len(rows),
        native_pixel_recheck_frame_ids=checked, number_mismatched_depth_pixels_in_each=mask_delta,
        registered_depth_max_delta_m_each=depth_delta, checkpoint=str(checkpoint_path), arm=config["arm"],
        training_steps=cp["iteration"], minimum_visits=min(visits.values()), maximum_visits=max(visits.values()),
        exact_seeded_view_order=True, active_sh_degree=cp["active_sh_degree"], fixed_intrinsics=config["fixed_intrinsics"],
        fixed_exposure=config["fixed_exposure"], fixed_pose=config["fixed_pose"],
        checkpoint_sha256=identity["checkpoint_sha256"], initialization_sha256=config["init_sha256"],
        ply_sha256=identity["export_sha256"]["gaussians.ply"], ply_gaussians=len(ply),
        checkpoint_to_PLY_float_group_max_delta=max_delta, fitted_source_hash=config["fit_sha256"],
    )
    with output.open("x") as handle:
        json.dump(proof, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "checkpoint", "export", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    inspect(args.run.resolve(), args.checkpoint.resolve(), args.export.resolve(), args.output)
