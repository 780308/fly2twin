"""Recreate E01's step-zero model and render its two fixed development views."""

import argparse
from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import EXPECTED_DEV, EXPECTED_TRAIN, REPO, SPRINT, read, sha, stage, write


def render_initial(run, output):
    import cv2
    import torch

    from recon.gaussian.render import initialize
    from recon.geometry.transforms import resize_K
    from scripts.truck.appearance import evaluate, inputs

    cv2.setNumThreads(1)
    identity = read(run / "train/identity.json")
    config = read(run / "train/config.json")
    checks = read(run / "teaching/checks.json")
    scene = read(run / "export/scene.json")
    for relpath in ("geometry/initial.npz", "prepared/cameras.npz", "prepared/manifest.json",
                    "prepared/selection.json", "export/cameras.npz", "export/scene.json", "export/gaussians.ply"):
        if sha(run / relpath) != checks["artifacts"][relpath]["sha256"]:
            raise ValueError(f"Archived E01 input changed: {relpath}")
    for src, key in (("scripts/truck/appearance.py", "adapter_sha256"),
                     ("recon/gaussian/train.py", "trainer_sha256")):
        if sha(REPO / src) != identity[key]:
            raise ValueError(f"Training code differs from archived E01: {src}")
    data, image, _, _, seed_indices = inputs(
        run / "prepared", run / "geometry", identity["width"], identity["seed_cap"], identity["pilot"])
    saved_indices = run / "train/init_indices.npy"
    np.testing.assert_array_equal(seed_indices, np.load(saved_indices, allow_pickle=False))
    np.testing.assert_array_equal(data["frame_ids"][data["train_indices"]], EXPECTED_TRAIN)
    np.testing.assert_array_equal(data["frame_ids"][data["test_indices"]], EXPECTED_DEV)
    np.testing.assert_array_equal(data["center"], config["normalization_center"])
    assert data["meters_per_unit"] == config["meters_per_unit"]
    assert data["scene_scale"] == config["scene_scale"]
    with np.load(run / "export/cameras.npz", allow_pickle=False) as cameras:
        np.testing.assert_array_equal(cameras["frame_ids"], data["frame_ids"])
        np.testing.assert_array_equal(cameras["c2w"], data["c2w_m"])
        np.testing.assert_array_equal(cameras["K"], data["K_native"])
        expected_K = resize_K(cameras["K"], data["width"], data["height"], *data["manifest"]["resolution"])
        expected_K[:, :2, 2] += .5
        np.testing.assert_array_equal(data["K"].cpu().numpy(), expected_K.astype(np.float32))
    seed = config["seed"]
    if seed != 42 or config["steps"] != 500 or not scene["preferred_model"]["full_sh"]:
        raise ValueError("Unexpected E01 identity")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    model, _optimizers = initialize(data["points"], data["colors"], data["scene_scale"])
    evaluate(output, data, image, model, "step-zero", degree=0)
    write(output / "identity.json", dict(
        source_run=str(run), train_git=identity["git"], training_schedule_steps=config["steps"],
        optimizer_updates_in_this_render=0, seed=seed, initial_gaussians=len(model["means"]),
        renderer="gsplat via recon.gaussian.render.render", initial_sh_degree=0,
        original_views=EXPECTED_DEV, resolution=[data["width"], data["height"]],
        normalization_center=data["center"], units=scene["units"],
        work_units_per_normalized_unit=data["meters_per_unit"],
        source_artifacts={rel: sha(run / rel) for rel in (
            "train/init_indices.npy", "geometry/initial.npz", "prepared/cameras.npz", "prepared/selection.json",
            "export/cameras.npz", "export/gaussians.ply", "evaluation/ply/8.png", "evaluation/ply/16.png")},
        source_rgb_sha256={str(row["frame_id"]): row["sha256"] for row in read(run / "identity.json")["image_fingerprints"]
                           if row["frame_id"] in EXPECTED_DEV},
        implementation_sha256={name: sha(REPO / name) for name in (
            "scripts/truck/appearance.py", "recon/gaussian/render.py", "recon/gaussian/train.py")},
        step_zero_pngs_sha256={str(fid): sha(output / f"evaluation/step-zero/{fid}.png") for fid in EXPECTED_DEV},
        torch_version=str(torch.__version__), torch_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        torch_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    source, output = args.run.resolve(strict=True), args.output.resolve()
    if output.parent != SPRINT or not output.name.startswith("day2_learning"):
        parser.error(f"Choose a new day2_learning* directory below {SPRINT}")
    if args.worker:
        render_initial(source, output)
    else:
        output.mkdir()
        (output / "evidence").mkdir()
        stage(output, "initial-render", [sys.executable, Path(__file__).resolve(), source, output, "--worker"], gpu=True)
