"""Render the six historical Truck SH3 PLYs on the original M4 grids."""

import argparse
import csv
from importlib import import_module
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from recon.gaussian.render import render
from recon.io.common import digest, dump
from scripts.reproduction.fit_scene import load_export

M4 = import_module("study.phase2.2026-12-01.M4_gaussian.run_arm")


@torch.inference_mode()
def main(history, output):
    cv2.setNumThreads(1)
    matrix = M4.read(history / "frozen.json")
    reference = Path(matrix["reference"])
    metadata = M4.read(reference / "geometry.json")
    with np.load(reference / "fixed-laser-depth.npz", allow_pickle=False) as saved:
        ids, depths = saved["frame_ids"], saved["optical_z_m"]
    assert ids.tolist() == matrix["dev_ids"]
    assert int(np.isfinite(depths).sum()) == 3444086
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "frame_ids.npy", ids)
    receipts = {}
    for seed in matrix["seeds"]:
        for arm in ("G0", "G1", "G2"):
            name = f"{arm}-seed{seed}"
            run = history / name
            data, image, scene = M4.evaluation_data(run, matrix)
            model = scene["preferred_model"]
            assert model["full_sh"] and model["sh_degree"] == 3
            width, height = data["width"], data["height"]
            assert [width, height] == metadata["resolution"]
            assert data["frame_ids"][data["test_indices"]].tolist() == ids.tolist()
            radius = data["meters_per_unit"]
            model_path = run / "export" / model["path"]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            splats = load_export(model_path, scene["world_from_normalized"]["center"], radius)
            assert len(splats["means"]) == scene["gaussian_count"]
            dest = output / name
            dest.mkdir(exist_ok=True)
            rgb_roundtrip_max = 0
            count_mismatch = []
            with (run / "evaluation/geometry.csv").open() as table:
                history_rows = {int(row["frame_id"]): row for row in csv.DictReader(table)}
            for index, frame, laser in zip(data["test_indices"], ids, depths):
                cam, k = data["c2w"][index:index + 1], data["K"][index:index + 1]
                pred_rgb, _, _ = render(splats, cam, k, width, height, degree=3)
                pred_depth, alpha, _ = render(splats, cam, k, width, height, degree=3, depth=True)
                rgb = pred_rgb[0].clamp(0, 1).cpu().numpy()
                a = alpha[0, ..., 0].cpu().numpy()
                z = pred_depth[0, ..., 3].cpu().numpy() * (radius * metadata["meters_per_work_unit"])
                src_png = cv2.imread(str(run / f"evaluation/ply/{frame}.png"))[..., ::-1]
                rgb_roundtrip_max = max(rgb_roundtrip_max, int(np.abs(np.rint(rgb * 255).astype("i2") - src_png).max()))
                ref = np.isfinite(laser)
                visible = np.isfinite(z) & (z > 0) & (a >= metadata["alpha_threshold"])
                error = np.abs(z[ref & visible] - laser[ref & visible])
                nums = dict(laser_pixels=ref.sum(), covered_pixels=(ref & visible).sum(),
                            hits_5cm=(error < .05).sum(), hits_10cm=(error < .10).sum())
                for key, measured in nums.items():
                    old = int(history_rows[int(frame)][key])
                    if old != measured:
                        count_mismatch.append(dict(frame_id=int(frame), metric=key, historical=old, current=int(measured)))
                np.savez(dest / f"{frame}.npz", rgb=rgb, z_m=z, alpha=a)
                if arm == "G0" and seed == matrix["seeds"][0]:
                    np.save(output / f"target-{frame}.npy", image(int(frame), width, height))
            torch.cuda.synchronize()
            receipts[name] = dict(seconds=time.perf_counter() - start,
                                  gaussian_count=len(splats["means"]), ply_sha256=digest(model_path),
                                  normalization_work_per_unit=radius, rgb_png_max_channel_delta=rgb_roundtrip_max,
                                  geometry_count_mismatch=count_mismatch,
                                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
            print(name, receipts[name], flush=True)
            assert rgb_roundtrip_max <= 1
            assert all(abs(r["historical"] - r["current"]) <= 1 for r in count_mismatch)
            del splats
            torch.cuda.empty_cache()
    dump(output / "receipt.json", dict(torch=torch.__version__, cuda=torch.version.cuda,
         device=torch.cuda.get_device_name(), views=len(ids), resolution=[width, height], models=receipts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.history, args.output)
