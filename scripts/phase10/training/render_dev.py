"""Render only the previous two dev lists, or explicit training-camera plates."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from recon.io.common import dump
from scripts.phase9.visual.input_data import backproject, digest
from scripts.phase9.visual.render_views import gaussian_renderer, mesh_renderer
from .inputs import HEIGHT, R0, T0, WIDTH, dev_surveys, old_survey, read


def checkpoint_renderer(checkpoint, survey):
    import torch
    from recon.gaussian.render import render

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    splats = {key: value.cuda() for key, value in state["splats"].items()}
    degree = state["active_sh_degree"]
    k = survey.K.astype(np.float32)
    k[:2, 2] += .5
    intrinsics = torch.from_numpy(k[None]).cuda()

    @torch.inference_mode()
    def render_camera(pose):
        c2w = torch.from_numpy(pose.astype(np.float32)[None]).cuda()
        rgbd, alpha, _ = render(splats, c2w, intrinsics, WIDTH, HEIGHT, degree=degree, depth=True)
        image = rgbd[0].cpu().numpy()
        return np.clip(image[..., :3], 0, 1), image[..., 3], alpha[0, ..., 0].cpu().numpy()

    return render_camera, {"gaussians": len(splats["means"]), "sh_degree": degree,
                           "checkpoint_sha256": digest(checkpoint)}


def subset(survey, split, diagnostic_path=None):
    ids = survey.holdout
    small = set(int(ids[i]) for i in np.rint(np.linspace(0, len(ids)-1, 12)).astype(int))
    if split == "extra":
        small.update([29, 56, 70, 78])
    if diagnostic_path and diagnostic_path.exists():
        diagnostics = read(diagnostic_path)
        small.update(int(frame) for frame in diagnostics["known_views"].get(split, {}))
    if not small <= set(ids.tolist()):
        raise ValueError("Small dev list outside the frozen roster")
    return [int(i) for i in ids if i in small]


def render_run(arm, output, model=None, small=False, train_ids=None, diagnostic_path=None):
    cv2.setNumThreads(2)
    start = perf_counter()
    old = old_survey()
    if arm == "T0":
        if digest(T0) != old.config["frozen_survey_sha256"][T0.name]:
            raise ValueError("T0 TSDF hash mismatch")
        camera, receipt = mesh_renderer(T0, backproject(WIDTH, HEIGHT, old.K))
        receipt["asset_sha256"] = digest(T0)
    else:
        import torch

        torch.set_num_threads(2)
        free, total = torch.cuda.mem_get_info()
        if free < 2100 * 2**20:
            raise RuntimeError(f"Render requires 2100 MiB free after CUDA context, had {free // 2**20}")
        torch.cuda.set_per_process_memory_fraction(min(3000 * 2**20, free - 550 * 2**20) / total)
        torch.cuda.reset_peak_memory_stats()
        if arm == "R0":
            camera, receipt = gaussian_renderer(R0, old, WIDTH, HEIGHT, old.K)
        elif model.is_dir():
            camera, receipt = gaussian_renderer(model, old, WIDTH, HEIGHT, old.K)
        else:
            camera, receipt = checkpoint_renderer(model, old)
        receipt["free_mib_after_cuda_init"] = free // 2**20
    output.mkdir(parents=True, exist_ok=True)
    if train_ids is not None:
        if not train_ids or not set(train_ids) <= old.train_set:
            raise ValueError("Train plates can only use explicit frozen training cameras")
        selections = {"train": (old, train_ids)}
    else:
        selections = {name: (survey, subset(survey, name, diagnostic_path) if small else survey.holdout.tolist())
                      for name, survey in dev_surveys(old).items()}
    request = {
        "renderer": dict(receipt), "model": str(model), "arm": arm, "resolution": [WIDTH, HEIGHT],
        "camera_sha256": {name: digest(survey.path / "survey.npz") for name, (survey, _) in selections.items()},
        "frames": {name: ids for name, (_, ids) in selections.items()}, "small": small,
    }
    request["renderer"].pop("free_mib_after_cuda_init", None)
    request_path = output / "render_request.json"
    existing_plates = any(output.glob("*/*.npz"))
    if request_path.exists() and read(request_path) != request:
        raise ValueError("This render directory is bound to another checkpoint or camera list")
    if existing_plates and not request_path.exists():
        raise ValueError("Existing pixels lack a restart identity; choose a new output directory")
    dump(request_path, request)
    for name, (survey, ids) in selections.items():
        folder = output / name
        folder.mkdir(exist_ok=True)
        for index in ids:
            path = folder / f"{index:03d}.npz"
            if path.exists():
                continue
            rgb, depth, alpha = camera(survey.rgb_poses[index])
            if not all(np.isfinite(array).all() for array in (rgb, depth, alpha)):
                raise ValueError(f"Nonfinite raster pixels at {name}/{index}")
            temp = path.with_suffix(".tmp.npz")
            np.savez(temp, rgb=rgb, depth=depth, alpha=alpha)
            temp.replace(path)
            if train_ids is not None:
                cv2.imwrite(str(folder / f"{index:03d}_rgb.png"),
                            cv2.cvtColor(np.rint(rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(folder / f"{index:03d}_alpha.png"), np.rint(alpha * 65535).astype(np.uint16))
        print(f"{arm} {name}: {len(ids)} cameras", flush=True)
    if arm != "T0":
        receipt.update(peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                       peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    dump(output / "render_receipt.json", {**receipt, "arm": arm, "model": str(model),
         "resolution": [WIDTH, HEIGHT], "K_opencv": old.K.tolist(), "fit_to_images": False,
         "camera_sha256": {name: digest(survey.path / "survey.npz") for name, (survey, _) in selections.items()},
         "frames": {name: ids for name, (_, ids) in selections.items()}, "small": small,
         "seconds": perf_counter() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--train-ids", type=int, nargs="+")
    parser.add_argument("--diagnostics", type=Path)
    args = parser.parse_args()
    if args.arm not in {"T0", "R0"} and args.model is None:
        parser.error("--model is required for new runs")
    render_run(args.arm, args.output, args.model, args.small, args.train_ids, args.diagnostics)
