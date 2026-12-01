"""Re-render historical D checkpoint and independent export into a new E01 directory."""

from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from recon.io.ply import read_ply
from scripts.reproduction.fit_scene import load_export
from scripts.truck.appearance import evaluate, inputs

from run import SOURCE, WORK, read, sha, write


def main(run):
    cv2.setNumThreads(1)
    stored = WORK / "truck/runs/D-vggt-15000"
    geometry = WORK / "truck/D/fuse/vggt-1b"
    out = run / "historical-D"
    out.mkdir()
    (out / "export").symlink_to(stored / "export", target_is_directory=True)
    identity = read(stored / "train/identity.json")
    files = [SOURCE / "manifest.json", SOURCE / "selection.json", SOURCE / "cameras.npz",
             geometry / "initial.npz", stored / "export/scene.json", stored / "export/cameras.npz",
             stored / "export/cloud.ply", stored / "export/gaussians.ply", stored / "train/final.pt"]
    hashes = {str(path): sha(path) for path in files}
    write(out / "inputs.json", hashes)
    for path, key in zip(files[:4], ["manifest_sha256", "selection_sha256", "cameras_sha256", "initial_sha256"]):
        if hashes[str(path)] != identity[key]:
            raise ValueError(f"Historical identity mismatch: {path}")
    data, image, *_ = inputs(SOURCE, geometry, identity["width"], identity["seed_cap"], identity["pilot"])
    expected = np.asarray(identity["dev_ids"])
    np.testing.assert_array_equal(data["frame_ids"][data["test_indices"]], expected)
    if len(expected) != 31:
        raise ValueError(f"D must be evaluated on its frozen 31 views, got {len(expected)}")
    scene = read(stored / "export/scene.json")
    with np.load(stored / "export/cameras.npz", allow_pickle=False) as cameras:
        np.testing.assert_array_equal(cameras["frame_ids"], data["frame_ids"])
        np.testing.assert_array_equal(cameras["K"], data["K_native"])
        np.testing.assert_array_equal(cameras["c2w"], data["c2w_m"])
    cloud = read_ply(stored / "export" / scene["cloud"])
    if not len(cloud) or not all(np.isfinite(cloud[key]).all() for key in "xyz"):
        raise ValueError("Historical export cloud is empty or nonfinite")
    normal = scene["world_from_normalized"]
    np.testing.assert_array_equal(normal["center"], data["center"])
    if normal["meters_per_unit"] != data["meters_per_unit"] or scene["units"] != "arbitrary":
        raise ValueError("Historical scene normalization or units mismatch")
    checkpoint = torch.load(stored / "train/final.pt", map_location="cpu", weights_only=False)
    model = {key: value.cuda() for key, value in checkpoint["splats"].items()}
    degree = checkpoint["config"]["sh_degree"]
    evaluate(out, data, image, model, "checkpoint", degree)
    del model, checkpoint
    torch.cuda.empty_cache()
    model = load_export(stored / "export" / scene["preferred_model"]["path"], normal["center"], normal["meters_per_unit"])
    if len(model["means"]) != scene["gaussian_count"]:
        raise ValueError("Historical PLY count disagrees with scene contract")
    evaluate(out, data, image, model, "ply", degree, out / "evaluation/checkpoint")
    result = read(out / "evaluation/ply/reload.json")
    write(out / "summary.json", dict(**result, frame_ids=expected.tolist(), comparison_views=len(expected),
                                    resolution=[data["width"], data["height"]], cloud_points=len(cloud),
                                    gaussians=len(model["means"]), degree=degree, camera_units=scene["units"],
                                    torch_allocated_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                                    torch_reserved_peak_mib=torch.cuda.max_memory_reserved() / 2**20,
                                    metrics=read(out / "evaluation/ply/summary.json")["metrics"]))
    print(result, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(strict=True))
