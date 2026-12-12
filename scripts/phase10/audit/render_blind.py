"""Render only frozen camera metadata using a model named in the decision lock."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.phase9.visual.input_data import Survey
from scripts.phase9.visual.render_views import gaussian_renderer
from .recompute_views import BASE_PROTOCOL, read_camera_list, read_json, require_hash, sha256

WIDTH, HEIGHT = 640, 480


def run(audit, decision_lock, output, model_label):
    started = perf_counter()
    protocol = read_json(audit / "split.json")
    decision = read_json(decision_lock)
    rows, camera_path, _ = read_camera_list(audit, protocol, "blind", decision_lock)
    entry = decision["models"][model_label]
    asset = Path(entry["asset"]).resolve()
    require_hash(asset, entry["sha256"])
    require_hash(asset.parent.parent / "identity.json", entry["identity_sha256"])
    if output.exists():
        raise FileExistsError(f"Render into a new immutable location: {output}")
    camera_sha = sha256(camera_path)
    with np.load(camera_path, allow_pickle=False) as cameras:
        K = cameras["K"]
        poses = cameras["rgb_c2w"]

    base = Survey(Path(protocol["historical_survey"]), read_json(BASE_PROTOCOL))
    if not np.array_equal(base.K, K):
        raise ValueError("Blind render requires the same native optical grid as the original survey")
    if entry["kind"] == "gaussian_ply":
        if asset.name != "gaussians.ply":
            raise ValueError("Lock must point to a complete INRIA PLY export")
        backend = entry["backend"]
        if backend == "cuda":
            import torch

            torch.set_num_threads(2)
            free, total = torch.cuda.mem_get_info()
            if free < 2100 * 2**20:
                raise RuntimeError(f"Blind render needs 2,100 MiB GPU headroom after context, had {free // 2**20} MiB")
            torch.cuda.set_per_process_memory_fraction(min(3000 * 2**20, free - 550 * 2**20) / total)
            torch.cuda.reset_peak_memory_stats()
            renderer, source = gaussian_renderer(asset.parent, base, WIDTH, HEIGHT, K)
            source["cuda_free_at_admission_mib"] = free // 2**20
        elif backend == "cpu":
            from scripts.phase9.visual.cpu_gaussian_plate import gaussian_plate

            identity = read_json(asset.parent.parent / "identity.json")
            scene = read_json(asset.parent / "scene.json")
            require_hash(asset, identity["export_sha256"][asset.name])
            if (scene["world_from_normalized"] != {"center": [0., 0., 0.], "meters_per_unit": 1.}
                    or scene["preferred_model"]["path"] != asset.name
                    or scene["preferred_model"]["full_sh"] is not True
                    or scene["preferred_model"]["sh_degree"] != 3):
                raise ValueError("CPU renderer requires a full SH3 metric export")
            source = dict(renderer="CPU reference using pure-Torch gsplat camera covariance and SH3, then depth-ordered Numba alpha compositing",
                          gaussians=scene["gaussian_count"], sh_degree=3)

            def renderer(pose):
                return gaussian_plate(asset, pose, K, WIDTH, HEIGHT)
        else:
            raise ValueError(f"Unsupported Gaussian rasterizer: {backend}")
        source["backend"] = backend
    else:
        raise ValueError(f"Unsupported locked representation: {entry['kind']}")

    folder = output / "blind"
    folder.mkdir(parents=True, exist_ok=False)
    frames = []
    artifacts = {}
    for row in rows:
        ident = int(row["frame_id"])
        rgb, depth, alpha = renderer(poses[ident])
        if not all(np.isfinite(array).all() for array in (rgb, depth, alpha)):
            raise ValueError(f"Nonfinite raster at blind/{ident}")
        path = folder / f"{ident:03d}.npz"
        np.savez_compressed(path, rgb=rgb, depth=depth, alpha=alpha)
        artifacts[path.name] = sha256(path)
        frames.append(ident)
    if source.get("backend") == "cuda":
        source["peak_cuda_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    receipt = dict(arm=model_label, role="blind", locked_display_representation=decision["representation"],
                   lock_sha256=sha256(decision_lock), model=str(asset), model_sha256=entry["sha256"],
                   K_opencv=K.tolist(), resolution=[WIDTH, HEIGHT], camera_sha256={"blind": camera_sha},
                   fit_to_images=False, frames={"blind": frames}, rendered_artifact_sha256=artifacts,
                   raw_pixel_loads=0, seconds=perf_counter()-started, **source)
    with (output / "render_receipt.json").open("x") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "decision_lock", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("model")
    args = parser.parse_args()
    run(args.audit.resolve(), args.decision_lock.resolve(), args.output.resolve(), args.model)
