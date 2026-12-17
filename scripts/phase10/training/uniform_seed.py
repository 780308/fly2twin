"""Build independent, uniform occupied-voxel RGB-D seeds from the 362 training cameras."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from recon.io.common import dump
from scripts.phase9.visual.input_data import digest
from .inputs import TRAINING, old_survey, read

VOXEL_M = 0.02
GRID_SIDE = 2048
GRID_ZERO = GRID_SIDE // 2
COUNT = 60000


def run(cache, output, seed, *, survey=None):
    started = perf_counter()
    if survey is None:
        survey = old_survey()
    receipt = read(cache / "receipt.json")
    if receipt["frames"] != survey.train.tolist():
        raise ValueError("Independent initialization can only read training pixels")
    rgb, depths, masks = (np.load(cache / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                         for name in ("rgb", "depth", "mask"))
    keys, populations = [], []
    chunks = []
    valid_pixels = 0
    for local, index in enumerate(survey.train):
        mask = masks[local]
        valid_pixels += int(mask.sum())
        pose = survey.rgb_poses[index].astype(np.float32)
        points = (survey.native_rays[mask] * depths[local][mask, None]) @ pose[:3, :3].T + pose[:3, 3]
        colors = rgb[local][mask].astype(np.float32) / 255
        coords = np.floor(points / VOXEL_M).astype(np.int32) + GRID_ZERO
        code = np.ravel_multi_index(coords.T, (GRID_SIDE,) * 3)
        unique, inverse, sizes = np.unique(code, return_inverse=True, return_counts=True)
        keys.append(unique)
        populations.append(sizes.astype(np.int32))
        chunks.append(np.column_stack([np.bincount(inverse, item) for item in (*points.T, *colors.T)]))
    codes = np.concatenate(keys)
    table = np.concatenate(chunks)
    counts = np.concatenate(populations)
    uniques, inverse = np.unique(codes, return_inverse=True)
    n = len(uniques)
    if n < COUNT:
        raise RuntimeError(f"Need {COUNT} occupied seed voxels, had {n}")
    voxel_pop = np.bincount(inverse, counts)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(n, size=COUNT, replace=False)
    selected = np.column_stack([np.bincount(inverse, item)[chosen] / voxel_pop[chosen]
                                for item in table.T]).astype(np.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, points=selected[:, :3], colors=selected[:, 3:], voxel_keys=uniques[chosen])
    dump(output.with_suffix(".json"), {
        "method": "Uniform sample without replacement from occupied native registered RGB-D voxels; arithmetic xyz and RGB mean over each voxel.",
        "voxel_width_m": VOXEL_M, "seed": seed, "point_count": COUNT, "occupied_voxels": n,
        "valid_registered_training_pixels": valid_pixels, "train_frames": survey.train.tolist(),
        "cache_receipt_sha256": digest(cache / "receipt.json"), "output_sha256": digest(output),
        "seconds": perf_counter() - started,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=TRAINING / "input_cache")
    parser.add_argument("--seed", type=int, default=7331)
    args = parser.parse_args()
    run(args.cache, args.output, args.seed)
