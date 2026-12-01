#!/usr/bin/env python3
"""Replay the core support predicate on fixed D depth, changing only the camera inputs."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pycolmap as pc

from recon.geometry.transforms import resize_K
from recon_core import fusion

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "E03_frontend"))
from analyze import fit_sim3, native_poses  # noqa: E402
from run import sha, write  # noqa: E402


def transformed_candidate(path, frames, reference, train, size, w, h):
    model = pc.Reconstruction(path)
    native, images = native_poses(model, frames)
    if not np.isfinite(native).all():
        raise ValueError("all registered model images are required")
    scales, r, t = fit_sim3(native[train, :3, 3], reference[train, :3, 3])
    native[:, :3, 3] = scales * native[:, :3, 3] @ r.T + t
    native[:, :3, :3] = r @ native[:, :3, :3]
    k = np.stack([images[f["name"]].camera.calibration_matrix() for f in frames])
    k[:, :2, 2] -= .5
    return native[train], resize_K(k[train], w, h, *size), {"scale": scales, "fit_centers": len(train)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("e03", type=Path)
    parser.add_argument("ba", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    work, e03, ba, out = (p.resolve() for p in (args.work, args.e03, args.ba, args.out))
    out.mkdir()
    freeze = json.loads((e03 / "frames.json").read_text())
    prep = work / "data/prepared/D"
    cache = work / "truck/D/fuse/vggt-1b/cache"
    selection = json.loads((prep / "selection.json").read_text())
    manifest = json.loads((prep / "manifest.json").read_text())
    train = np.array(selection["train_indices"])
    with np.load(prep / "cameras.npz", allow_pickle=False) as data:
        ids, poses, k = data["frame_ids"], data["c2w"], data["K"]
    if not np.array_equal(ids, [r["frame_id"] for r in freeze]):
        raise ValueError("D reference frame order differs from E03")
    with np.load(cache / "frames.npz", allow_pickle=False) as data:
        ix = {frame_id: i for i, frame_id in enumerate(data["frame_ids"])}
    idx = [ix[f] for f in ids[train]]
    depth = np.load(cache / "depth_m.npy", mmap_mode="r")[idx]
    mask = np.load(cache / "good.npy", mmap_mode="r")[idx]
    height, width = depth.shape[1:]
    refk = resize_K(k[train], width, height, *manifest["resolution"])
    neighbors = fusion.partners(poses[train])
    jumps = {68, 69, 70, 71, 108, 109, 110, 111, 225, 226, 227, 228}
    positions = sorted(set(range(0, len(train), 12)) | {j for j, i in enumerate(train) if ids[i] in jumps})
    v, u = (x.ravel() for x in np.mgrid[:height:4, :width:4])
    options = {"historical_D": (poses[train], refk, {"fit_centers": 0, "scale": 1})}
    for route in ("global", "incremental"):
        for mode in ("original", "fixed", "refine_focal"):
            key = f"{route}_{mode}"
            path = e03 / route / "models/0" if mode == "original" else ba / key / "model"
            options[key] = transformed_candidate(path, freeze, poses, train, manifest["resolution"], width, height)
    summary = {}
    rows = []
    for name, (candidate, intrinsics, sim) in options.items():
        grouped = []
        for local in positions:
            sampled = depth[local, v, u]
            sample_count = int(np.count_nonzero(mask[local, v, u] & (sampled > .3) & (sampled < 4)))
            _, keep = fusion.supported_points(local, candidate, intrinsics, depth, mask, neighbors, v, u)
            count = int(keep.sum())
            if count > sample_count:
                raise ValueError("fusion accepted a pixel outside the candidate set")
            grouped.append({"route": name, "frame_id": int(ids[train[local]]), "fixed_neighbors": len(neighbors[local]),
                            "valid_depth_mask_pixels": sample_count, "supported_pixels": count,
                            "support_fraction": count / sample_count if sample_count else 0.})
        total, accepted = (sum(row[field] for row in grouped) for field in ("valid_depth_mask_pixels", "supported_pixels"))
        summary[name] = {"sample_frames": len(grouped), "candidate_depth_pixels": total, "supported_depth_pixels": accepted,
                         "fraction": accepted / total, "native_to_D": sim}
        rows.extend(grouped)
    with (out / "frame_support.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    names = [prep / "cameras.npz", prep / "selection.json", prep / "manifest.json",
             cache / "depth_m.npy", cache / "good.npy", cache / "frames.npz"]
    write(out / "sensitivity.json", {"analysis": "historical D depth/mask/fixed neighbor list, c2w and K substitution",
              "denominator": "grid stride four from deterministic training frames; common original good mask and depth band",
              "frozen_inputs": {str(path): sha(path) for path in names}, "script_sha256": sha(Path(__file__)),
              "units": "D work units", "status": "training-view support sensitivity, no training or rendering",
              "runs": summary})


if __name__ == "__main__":
    main()
