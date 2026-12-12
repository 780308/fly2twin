"""Render frozen TUM cameras from full SH3 assets to the Phase XI work directory."""

import argparse
import subprocess
from pathlib import Path
from time import perf_counter

import cv2
import gsplat
import numpy as np
import torch

from recon.io.common import dump
from recon.io.ply import read_ply
from scripts.phase9.visual.input_data import digest
from scripts.phase10.training.inputs import HEIGHT, REPO, WIDTH, dev_surveys, old_survey, read


MODES = ("classic", "antialiased")
PROTOCOL = REPO / "study/phase11/protocol.json"
BASELINE = REPO / "study/phase11/baseline.json"


def verify(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return actual


def load_splats(path, count):
    if path.suffix == ".pt":
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["active_sh_degree"] != 3:
            raise ValueError("Checkpoint must have active SH degree 3")
        splats = state["splats"]
    else:
        points = read_ply(path)

        def fields(names):
            return np.column_stack([points[key] for key in names])

        arrays = dict(
            means=fields("xyz"),
            scales=fields([f"scale_{i}" for i in range(3)]),
            quats=fields([f"rot_{i}" for i in range(4)]),
            opacities=points["opacity"].copy(),
            sh0=fields([f"f_dc_{i}" for i in range(3)])[:, None, :],
            shN=fields([f"f_rest_{i}" for i in range(45)]).reshape(-1, 3, 15).transpose(0, 2, 1).copy(),
        )
        splats = {key: torch.from_numpy(value) for key, value in arrays.items()}
    if len(splats["means"]) != count or not all(value.isfinite().all() for value in splats.values()):
        raise ValueError("Unexpected Gaussian count or non-finite coefficients")
    return dict(
        means=splats["means"].cuda(),
        quats=splats["quats"].cuda(),
        scales=splats["scales"].cuda().exp(),
        opacities=splats["opacities"].cuda().sigmoid(),
        colors=torch.cat([splats["sh0"], splats["shN"]], 1).cuda(),
    )


def selection(work, protocol, old, scope):
    layout_sha = None
    if scope == "sources":
        source = protocol["sources"]["source_assignment"]
        path = work / source["path"]
        layout_sha = verify(path, source["sha256"])
        slots = read(path)["selected"]
        ids = [row["frame"] for row in slots]
        if (len(set(ids)) != 102 or not set(ids) <= old.train_set or
                [row["slot"] for row in slots] != list(range(102))):
            raise ValueError("Source roster differs from frozen training slots")
        return {"train": (old, ids)}, layout_sha

    diagnostic = protocol["diagnostic"]["default_views"]
    picked = {}
    for split, survey in dev_surveys(old).items():
        ids = [i for block in protocol["data"]["dev_blocks"][split].values() for i in block]
        if ids != survey.holdout.tolist():
            raise ValueError(f"Frozen cameras differ for {split}")
        if scope == "d1":
            ids = [i for i in ids if f"{split}_{i:03}" in diagnostic]
        picked[split] = (survey, ids)
    return picked, layout_sha


@torch.inference_mode()
def run(work, name, representation, scope, modes, output, continuation=None, continuation_export=None):
    start = perf_counter()
    protocol = read(PROTOCOL)
    allowed = (work / protocol["run"] / "model").resolve()
    baseline = read(BASELINE)["models"][name]
    source = baseline["checkpoint" if representation == "checkpoint" else "model"]
    path = work / source["path"]
    scene_sha = baseline["scene"]["sha256"]
    checkpoint_sha = None
    export_receipt_sha = None
    if continuation_export and not (continuation and representation == "ply"):
        raise ValueError("A continuation export requires its matching continuation receipt")
    if continuation:
        if not continuation.resolve().is_relative_to(allowed) or name != "H2-50k" or modes != ["classic"]:
            raise ValueError("Use only the recorded Phase XI H2 continuations in classic mode")
        info = read(continuation)
        if (info["source_checkpoint_sha256"] != baseline["checkpoint"]["sha256"] or info["stop"] != 52000 or
                info["mode"] != "classic" or info["sh_degree"] != 3 or
                info["gaussians"] != baseline["full_gaussian"]["n"]):
            raise ValueError("Continuation receipt differs from the frozen H2 start or endpoint")
        name = f"H2+2k-{info['arm']}"
        checkpoint_sha = info["final_checkpoint_sha256"]
        if representation == "checkpoint":
            path = continuation.parent / "restart.pt"
            source = {"sha256": checkpoint_sha}
        else:
            if not continuation_export or not continuation_export.resolve().is_relative_to(allowed):
                raise ValueError("Continuation PLY export must be under the new work directory")
            identity_path = continuation_export / "identity.json"
            identity = read(identity_path)
            if (identity["checkpoint_sha256"] != checkpoint_sha or identity["iteration"] != 52000 or
                    identity["active_sh_degree"] != 3 or identity["full_coefficient_count"] != 16 or
                    Path(identity["checkpoint"]).resolve() != (continuation.parent / "restart.pt").resolve()):
                raise ValueError("Continuation PLY source checkpoint or SH export identity differs")
            path = continuation_export / "export/gaussians.ply"
            source = {"sha256": identity["export_sha256"][path.name]}
            scene_sha = identity["export_sha256"]["scene.json"]
            export_receipt_sha = digest(identity_path)
    if not output.resolve().is_relative_to(allowed):
        raise ValueError(f"Output must be below {allowed}")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Choose an empty render output directory: {output}")
    print(f"Input work root: {work}; input asset: {path}; output root: {output}", flush=True)
    gpu_before = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free,memory.used", "--format=csv,noheader,nounits"], text=True
    ).strip()
    gpu_free_before = int(gpu_before.split(",")[0])
    if gpu_free_before < 3100:
        raise RuntimeError(f"Render preflight requires 3100 MiB free; had {gpu_free_before}")
    free, total = torch.cuda.mem_get_info()
    if free < 2500 * 2**20:
        raise RuntimeError(f"Render requires 2500 MiB free after CUDA context; had {free // 2**20}")
    torch.cuda.set_per_process_memory_fraction(min(2500 * 2**20, free - 750 * 2**20) / total)
    torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)

    old = old_survey()
    splits, layout_sha = selection(work, protocol, old, scope)
    if not np.array_equal(old.K, protocol["data"]["native_K"]):
        raise ValueError("Unexpected calibrated intrinsics")
    path_sha = verify(path, source["sha256"])
    count = baseline["full_gaussian"]["n"]
    if representation == "ply":
        verify(path.parent / "scene.json", scene_sha)
        scene = read(path.parent / "scene.json")
        preferred = scene["preferred_model"]
        if (preferred["sh_degree"] != 3 or not preferred["full_sh"] or preferred["path"] != path.name or
                scene["world_from_normalized"] != {"center": [0., 0., 0.], "meters_per_unit": 1.}):
            raise ValueError("Unexpected SH degree or metric scene transform")
    splats = load_splats(path, count)
    raster_k = old.K.astype(np.float32)
    raster_k[:2, 2] += .5
    intrinsics = torch.from_numpy(raster_k[None]).cuda()
    cameras = {split: {str(i): survey.rgb_poses[i].tolist() for i in ids}
               for split, (survey, ids) in splits.items()}
    camera_sha = {split: digest(survey.path / "survey.npz") for split, (survey, _) in splits.items()}
    camera_count = sum(len(ids) for _, ids in splits.values())
    for mode in modes:
        dest = output if len(modes) == 1 else output / mode
        print(f"{name} {representation} {mode}: {camera_count} cameras -> {dest}", flush=True)
        records = {}
        mode_start = perf_counter()
        for split, (survey, ids) in splits.items():
            folder = dest / split
            folder.mkdir(parents=True, exist_ok=True)
            for i in ids:
                c2w = torch.from_numpy(survey.rgb_poses[i].astype(np.float32)[None]).cuda()
                rgbd, alpha, info = gsplat.rasterization(
                    **splats, viewmats=torch.linalg.inv(c2w), Ks=intrinsics, width=WIDTH, height=HEIGHT,
                    sh_degree=3, near_plane=.01, far_plane=1e10, eps2d=.3, packed=False, sparse_grad=False,
                    absgrad=False, rasterize_mode=mode, camera_model="pinhole", render_mode="RGB+ED",
                )
                image = rgbd[0].cpu().numpy()
                rgb = np.clip(image[:, :, :3], 0, 1)
                depth = image[:, :, 3]
                opacity = alpha[0, :, :, 0].cpu().numpy()
                if not all(np.isfinite(a).all() for a in (image, opacity)):
                    raise ValueError(f"Nonfinite output at {split}/{i}")
                if scope == "sources":
                    dest_path = folder / f"{i:03d}_rgb.png"
                    pixels = np.rint(rgb * 255).astype(np.uint8)
                    if not cv2.imwrite(str(dest_path), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)):
                        raise IOError(dest_path)
                else:
                    dest_path = folder / f"{i:03d}.npz"
                    tmp = dest_path.with_suffix(".tmp.npz")
                    np.savez(tmp, rgb=rgb, depth=depth, alpha=opacity)
                    tmp.replace(dest_path)
                records[f"{split}_{i:03d}"] = {
                    "file": str(dest_path.relative_to(dest)), "sha256": digest(dest_path),
                    "low_alpha_pixels": int((opacity < .6).sum()),
                    "positive_projection_radii": int((info["radii"] > 0).all(dim=-1).sum().item()),
                }
        dump(dest / "render_receipt.json", {
            "asset": str(path.relative_to(work)), "asset_sha256": path_sha, "model": name,
            "representation": representation, "gaussians": count, "sh_degree": 3, "scope": scope,
            "continuation_checkpoint_sha256": checkpoint_sha, "continuation_export_receipt_sha256": export_receipt_sha,
            "rasterize_mode": mode, "render_mode": "RGB+ED", "packed": False, "eps2d": .3,
            "near_plane": .01, "far_plane": 1e10, "background_rgb": [0, 0, 0],
            "resolution": [WIDTH, HEIGHT], "gsplat": gsplat.__version__, "torch": torch.__version__,
            "K_opencv": old.K.tolist(), "K_gsplat": raster_k.tolist(), "camera_sha256": camera_sha,
            "frames": {split: ids for split, (_, ids) in splits.items()}, "c2w": cameras,
            "layout_sha256": layout_sha, "outputs": records, "free_mib_before_process": gpu_free_before,
            "free_mib_after_cuda_init": free // 2**20, "seconds": perf_counter() - mode_start,
            "seconds_since_job_start": perf_counter() - start,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        })
        print(f"Saved {dest / 'render_receipt.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--model", choices=("H2-50k", "R0"), required=True)
    parser.add_argument("--representation", choices=("ply", "checkpoint"), required=True)
    parser.add_argument("--scope", choices=("sources", "d1", "dev"), required=True)
    parser.add_argument("--mode", choices=MODES, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--continuation", type=Path)
    parser.add_argument("--continuation-export", type=Path)
    args = parser.parse_args()
    if args.model == "R0" and args.representation == "checkpoint":
        parser.error("R0 is available as a full PLY")
    if len(set(args.mode)) != len(args.mode):
        parser.error("Rasterization modes must be unique")
    run(args.work.resolve(), args.model, args.representation, args.scope, args.mode, args.output.resolve(),
        args.continuation.resolve() if args.continuation else None,
        args.continuation_export.resolve() if args.continuation_export else None)
