"""Prepare and run the one-parameter Truck G3 mechanism check."""

import argparse
from importlib import import_module
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
import torch

from recon.gaussian.losses import inverse_depth_pearson
from recon.gaussian.render import render
from recon.io.common import digest, dump
from scripts.reproduction.fit_scene import load_export
from weighted_pearson import weighted_inverse_depth_pearson

M4 = import_module("study.phase2.2026-12-01.M4_gaussian.run_arm")
TRAIN = import_module("recon.gaussian.train")


def prepare(history, r1, root):
    root.mkdir(parents=True, exist_ok=True)
    matrix_file = history / "frozen.json"
    (root / "frozen.json").write_bytes(matrix_file.read_bytes())
    matrix = M4.read(matrix_file)
    train_ids = np.array(matrix["train_ids"])
    baseline = Path(matrix["baseline"])
    with np.load(baseline / "cache/frames.npz", allow_pickle=False) as files:
        frame_ids = files["frame_ids"]
    slots = np.searchsorted(frame_ids, train_ids)
    np.testing.assert_array_equal(frame_ids[slots], train_ids)
    good = np.load(baseline / "cache/good.npy", mmap_mode="r", allow_pickle=False)
    depth = np.load(baseline / "cache/depth_m.npy", mmap_mode="r", allow_pickle=False)
    width, height = 640, 357
    weak = np.lib.format.open_memmap(root / "weak.npy", mode="w+", dtype=bool, shape=(len(slots), height, width))
    mask = np.lib.format.open_memmap(root / "good.npy", mode="w+", dtype=bool, shape=weak.shape)
    rows, sources = [], []
    for slot, index, fid in zip(slots, range(len(slots)), train_ids):
        label_path = r1 / "train_labels" / f"{fid}.npz"
        with np.load(label_path, allow_pickle=False) as labels:
            np.testing.assert_array_equal(labels["good"], good[slot])
            np.testing.assert_array_equal(labels["prior_z"], depth[slot])
            flag = (labels["front_conflict"] > 0) & good[slot]
        valid_z = cv2.resize(depth[slot], (width, height), interpolation=cv2.INTER_NEAREST)
        mask[index] = cv2.resize(good[slot].astype("u1"), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        mask[index] &= (valid_z > 0) & np.isfinite(valid_z)
        weak[index] = cv2.resize(flag.astype("u1"), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool) & mask[index]
        sources.append(str(label_path))
        rows.append(dict(frame_id=int(fid), valid=int(mask[index].sum()), weak=int(weak[index].sum()),
                         normal=int((mask[index] & ~weak[index]).sum())))
    weak.flush()
    mask.flush()
    assert all(row["valid"] > 1 for row in rows)
    M4.table(root / "weights_by_frame.csv", rows)
    folder = Path(__file__).resolve().parent
    record = dict(timestamp=subprocess.check_output(["date", "-Is"], text=True).strip(),
                  git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  train_ids=train_ids.tolist(), render_grid=[width, height], weak_weight=.5, other_valid_weight=1,
                  off_domain_weight=0, depth_lambda=.1, seed42_updates=15000,
                  candidate_query="any frozen training neighbor with positive z and log(observed_z/projected_z) < -0.03",
                  unknown_query="no positive neighbor depth: retain weight 1 in original good",
                  frozen_r1_sha256={name: digest(folder / name) for name in ("reliability_contrasts.csv",
                      "paired_region_metrics.csv", "adaptive_depth_supervision.md", "weighted_pearson.py",
                      "check_weighted_pearson.py", "fit_g3.py", "surface_distance.py", "run_g3.sh")},
                  original_inputs_sha256={str(p): digest(p) for p in [matrix_file, baseline / "cache/good.npy",
                      baseline / "cache/depth_m.npy", baseline / "initial.npz", r1 / "labels_identity.json"]},
                  prior_native_label_sha256={name:digest(name) for name in sources},
                  source_code_sha256={str(p): digest(p) for p in [Path(TRAIN.__file__), Path(M4.__file__)]},
                  output_mask_sha256={name: digest(root / name) for name in ("good.npy", "weak.npy", "weights_by_frame.csv")},
                  valid_pixels=sum(x["valid"] for x in rows), weak_pixels=sum(x["weak"] for x in rows))
    dump(root / "g3_policy.json", record)
    print("Frozen", root / "g3_policy.json", "weak/valid:", record["weak_pixels"], record["valid_pixels"], flush=True)


def fit(history, root, seed):
    run = root / f"G3-seed{seed}"
    run.mkdir(exist_ok=False)
    matrix = M4.read(root / "frozen.json")
    policy = M4.read(root / "g3_policy.json")
    for file, expected in policy["output_mask_sha256"].items():
        assert digest(root / file) == expected, file
    org_inputs, org_loss = M4.inputs, TRAIN.inverse_depth_pearson
    valid = np.load(root / "good.npy", mmap_mode="r", allow_pickle=False)
    weak = np.load(root / "weak.npy", mmap_mode="r", allow_pickle=False)
    slots = {frame: index for index, frame in enumerate(policy["train_ids"])}
    current_frame = None
    losses = []
    calls = 0
    weights = {}

    def frozen_inputs(*args, **kwargs):
        data, image_loader, points, colors, indices = org_inputs(*args, **kwargs)
        for index in data["train_indices"]:
            frame = int(data["frame_ids"][index])
            slot = slots[frame]
            _, original = data["external_prior"](index, data["width"], data["height"])
            np.testing.assert_array_equal(valid[slot], original)
            assert not np.any(weak[slot] & ~original)
            weight = original.astype("f4")
            weight[weak[slot]] = policy["weak_weight"]
            weights[frame] = torch.from_numpy(weight).cuda()

        def image(frame_id, w, h):
            nonlocal current_frame
            current_frame = int(frame_id)
            return image_loader(frame_id, w, h)

        return data, image, points, colors, indices

    def loss(rendered, prior, mask):
        nonlocal calls
        calls += 1
        w = weights[current_frame]
        objective = weighted_inverse_depth_pearson(rendered, prior, mask, w)
        if calls == 1 or calls % 250 == 0:
            reference = inverse_depth_pearson(rendered, prior, mask)
            base_grad, = torch.autograd.grad(reference, rendered, retain_graph=True)
            new_grad, = torch.autograd.grad(objective, rendered, retain_graph=True)
            weight_mask = (w > 0)
            assert torch.equal(weight_mask, mask)
            if calls == 1:
                unit_loss = weighted_inverse_depth_pearson(rendered, prior, mask, weight_mask.to(w.dtype))
                unit_grad, = torch.autograd.grad(unit_loss, rendered, retain_graph=True)
                torch.testing.assert_close(unit_loss, reference, rtol=5e-6, atol=1e-7)
                torch.testing.assert_close(unit_grad, base_grad, rtol=1e-5, atol=1e-7)
            scale = policy["depth_lambda"]
            abs_base, abs_new = base_grad.abs() * scale, new_grad.abs() * scale
            weighted_group = w == policy["weak_weight"]
            losses.append(dict(step=calls, frame_id=current_frame, active=int(mask.sum()), weak=int(weighted_group.sum()),
                               weighted_loss=float(objective.detach()), unweighted_loss=float(reference.detach()),
                               base_total_L1=float(abs_base.sum()), weighted_total_L1=float(abs_new.sum()),
                               base_total_L2=float(base_grad.norm() * scale), weighted_total_L2=float(new_grad.norm() * scale),
                               base_weak_L1=float(abs_base[weighted_group].sum()), weighted_weak_L1=float(abs_new[weighted_group].sum())))
        return objective

    M4.inputs = frozen_inputs
    TRAIN.inverse_depth_pearson = loss
    try:
        M4.train_arm(run, matrix, "G3", seed)
    finally:
        M4.inputs, TRAIN.inverse_depth_pearson = org_inputs, org_loss
    assert calls == 15000
    old = history / f"G0-seed{seed}" / "train"
    fields = ("init_indices.npy", "initial_model.json", "frame_sequence.npy", "prior_pixels.json")
    parity = {file: digest(old / file) == digest(run / "train" / file) for file in fields}
    assert all(parity.values()), parity
    config_path = run / "train/config.json"
    config = M4.read(config_path)
    old_config = M4.read(old / "config.json")
    assert config == old_config, {key: (value, old_config.get(key)) for key, value in config.items() if old_config.get(key) != value}
    config["depth_loss"] = "1-weighted Pearson(1/rendered_z,1/prior_z), frozen good; nearer source conflict weight=0.5"
    config["g3_policy_sha256"] = digest(root / "g3_policy.json")
    config["rendered_z_gradient_audit"] = "lambda*partial depth loss with respect to predicted z in SfM work units"
    dump(config_path, config)
    dump(run / "train/baseline_parity.json", dict(files_equal=parity, original_config_sha256=digest(old / "config.json"),
         original_config_equal_before_weight_record=True, every_training_good_mask_equal=True, observed_depth_updates=calls))
    M4.table(run / "train/depth_gradient_audit.csv", losses)


@torch.inference_mode()
def export_evaluate(root, seed):
    run = root / f"G3-seed{seed}"
    matrix = M4.read(root / "frozen.json")
    M4.export_arm(run, matrix)
    M4.evaluate_arm(run, matrix, "checkpoint")
    M4.evaluate_arm(run, matrix, "reopen")
    data, image, scene = M4.evaluation_data(run, matrix)
    norm = scene["world_from_normalized"]
    model = load_export(run / "export" / scene["preferred_model"]["path"], norm["center"], norm["work_units_per_normalized_unit"])
    metadata = M4.read(Path(matrix["reference"]) / "geometry.json")
    width, height = data["width"], data["height"]
    depth_folder = run / "evaluation/pixels"
    depth_folder.mkdir()
    for index in data["test_indices"]:
        pred, alpha, _ = render(model, data["c2w"][index:index+1], data["K"][index:index+1],
                                width, height, depth=True)
        fid = int(data["frame_ids"][index])
        zs = pred[0, ..., 3].cpu().numpy() * (data["meters_per_unit"] * metadata["meters_per_work_unit"])
        np.savez(depth_folder / f"{fid}.npz", z_m=zs, alpha=alpha[0, ..., 0].cpu().numpy(),
                 rgb=pred[0, ..., :3].clamp(0, 1).cpu().numpy())
    dump(depth_folder / "receipt.json", dict(model_sha256=digest(run / "export/gaussians.ply"),
         visits=len(data["test_indices"]), resolution=[width, height], camera_z_units="m",
         peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
         peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "evaluate"))
    parser.add_argument("history", type=Path)
    parser.add_argument("r1", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=(42, 43), default=42)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.history, args.r1, args.root)
    elif args.stage == "train":
        fit(args.history, args.root, args.seed)
    else:
        export_evaluate(args.root, args.seed)
