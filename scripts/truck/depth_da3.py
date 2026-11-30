"""Run an independently labelled DA3 Truck pilot using a local public checkpoint."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import resource
import subprocess
import time

import numpy as np

from depth_inputs import Inputs, read_json, reuse_prediction_file, sha256, verify_prediction_reuse, write_json
from depth_vggt import image_grid, images_for_window, pilot_indices, verify_prediction
from recon.depth.backends import plan_windows


METHOD = "Depth Anything 3, DA3NESTED-GIANT-LARGE-1.1"
REVISION = "b2359bdf726fb44ef62acca04d629dcf158053e7"
WEIGHT_SHA256 = "8ebe871a022ed58d2fc8fdfb2ebdb31d57b60fe39611c849095851a7b7c6020c"


def prepare_model(snapshot):
    import torch
    from depth_anything_3.cfg import create_object
    from omegaconf import OmegaConf
    from safetensors import safe_open

    config_path = snapshot / "config.json"
    weights = snapshot / "model.safetensors"
    if sha256(weights) != WEIGHT_SHA256:
        raise ValueError("The DA3 local cache does not match the official pinned SHA-256")

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = create_object(OmegaConf.create(read_json(config_path)["config"]))

    outer = Model().eval().requires_grad_(False)
    # The 1.1 checkpoint omits six affine parameters in camera-ray projections.
    # Disable those unused layers explicitly. Camera pose uses the separate cam_dec.
    ray_projections = outer.model.da3.head.scratch.output_conv2_aux
    for index in (1, 2, 3):
        if not isinstance(ray_projections[index][2], torch.nn.LayerNorm):
            raise ValueError("Unexpected source layout for the unused DA3 ray head")
        ray_projections[index][2] = torch.nn.Identity()
    with safe_open(weights, framework="pt", device="cpu") as store:
        expected = {key: tuple(value.shape) for key, value in outer.state_dict().items()}
        actual = {key: tuple(store.get_slice(key).get_shape()) for key in store.keys()}
        if actual != expected:
            raise ValueError("DA3 checkpoint keys or shapes differ from the pinned model configuration")
        outer.load_state_dict({key: store.get_tensor(key) for key in actual}, strict=True, assign=True)
    model = outer.model
    for branch in (model.da3, model.da3_metric):
        # Depth and camera decoders retain FP32. Dormant Gaussian and camera-input heads stay on CPU.
        branch.backbone.to(dtype=torch.bfloat16, device="cuda")
        branch.head.to("cuda")
        if branch.cam_dec is not None:
            branch.cam_dec.to("cuda")
    return model, len(actual)


def forward(model, images, chunk_size):
    import torch
    from depth_anything_3.utils.alignment import compute_sky_mask
    from depth_anything_3.utils.geometry import affine_inverse
    from depth_anything_3.model.utils.transform import pose_encoding_to_extri_intri

    images = images[None].cuda()
    images = (images - images.new_tensor([0.485, 0.456, 0.406])[None, None, :, None, None]) / images.new_tensor(
        [0.229, 0.224, 0.225])[None, None, :, None, None]
    height, width = images.shape[-2:]
    with torch.inference_mode():
        def branch_forward(branch):
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                tokens, _ = branch.backbone(images, cam_token=None, export_feat_layers=[], ref_view_strategy="saddle_balanced")
            parts = []
            for start in range(0, images.shape[1], chunk_size):
                frame_slice = slice(start, start + chunk_size)
                features = [[layer[0][:, frame_slice].float()] for layer in tokens]
                parts.append(branch.head(features, height, width, patch_start_idx=0, chunk_size=chunk_size))
            output = type(parts[0])({key: torch.cat([part[key] for part in parts], dim=1) for key in parts[0]})
            if branch.cam_dec is not None:
                pose = branch.cam_dec(tokens[-1][1].float())
                camera_to_world, output.intrinsics = pose_encoding_to_extri_intri(pose, (height, width))
                output.extrinsics = affine_inverse(camera_to_world)
            output = branch._process_mono_sky_estimation(output)
            return output

        output = branch_forward(model.da3)
        metric = branch_forward(model.da3_metric)
        output = model._apply_metric_scaling(output, metric)
        output = model._apply_depth_alignment(output, metric)
        output = model._handle_sky_regions(output, metric)
        sky = ~compute_sky_mask(metric.sky, threshold=0.3)
        return {"depth": output.depth[0, ..., None].float().cpu().numpy(),
                "depth_conf": output.depth_conf[0].float().cpu().numpy(),
                "extrinsic": output.extrinsics[0, :, :3].float().cpu().numpy(),
                "intrinsic": output.intrinsics[0].float().cpu().numpy(),
                "sky": sky[0].cpu().numpy(), "da3_learned_metric_scale": float(output.scale_factor)}


def infer(args):
    import torch
    import depth_anything_3

    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    source = Path(next(iter(depth_anything_3.__path__))).resolve().parents[1]
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    data = Inputs.load(args.input)
    run_train = data.train if args.full else pilot_indices(data)
    ids = data.ids[run_train]
    hierarchy = plan_windows(ids, first=args.first, new=args.new, overlap=args.overlap)
    grid = image_grid(data.size, args.width)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "method": METHOD, "source_commit": revision, "source_path": str(source),
        "weight_revision": REVISION, "weight_sha256": WEIGHT_SHA256,
        "weight_path": str((args.snapshot / "model.safetensors").resolve()),
        "input": str(data.path), "input_identity": data.identity,
        "image_sha256": {str(i): sha256(data.paths[i]) for i in ids},
        "resolution": list(grid), "image_transform": "PIL RGB bicubic full-frame resize; ImageNet normalization",
        "aggregator_precision": "bf16", "head_precision": "float32", "seed": 42,
        "ray_head": "No ray pose; three layer norms omitted by checkpoint disabled in unused ray projection",
        "camera_axes": "OpenCV right/down/forward", "depth": "optical camera-z with DA3 learned metric estimate",
        "head_chunk": args.chunk, "pilot_four": not args.full, "windows": hierarchy,
        "train_rgb_frame_ids": ids.tolist(), "excluded_evaluation_frame_ids": data.ids[data.test].tolist(),
    }
    if args.reuse is not None:
        identity_fields = ("method", "source_commit", "weight_revision", "weight_sha256", "image_sha256",
                           "resolution", "image_transform", "aggregator_precision", "head_precision", "seed",
                           "ray_head", "head_chunk", "windows", "train_rgb_frame_ids", "excluded_evaluation_frame_ids")
        reused = verify_prediction_reuse(args.reuse, metadata, identity_fields)
    plan_path = output / "windows.json"
    if plan_path.is_file() and read_json(plan_path) != metadata:
        raise ValueError("Existing DA3 plan differs from current inputs or settings")
    write_json(plan_path, metadata)
    model, verified_keys = None, None
    for window in hierarchy[:args.stop_after]:
        folder = output / window["id"]
        folder.mkdir(exist_ok=True)
        pred = folder / "prediction.npz"
        stats_path = folder / "report.json"
        if pred.is_file() and stats_path.is_file():
            if read_json(stats_path)["prediction_sha256"] != sha256(pred):
                raise ValueError(f"Existing DA3 prediction differs from recorded SHA-256: {pred}")
            with np.load(pred, allow_pickle=False) as arrays:
                verify_prediction(arrays, window["idx"], grid)
            print(f"Reusing verified {pred}", flush=True)
            continue
        if args.reuse is not None:
            reuse_prediction_file(reused / window["id"], folder, lambda arrays: verify_prediction(arrays, window["idx"], grid))
            continue
        if model is None:
            begin = time.monotonic()
            model, verified_keys = prepare_model(args.snapshot)
            print(f"Loaded {verified_keys} verified DA3 checkpoint keys in {time.monotonic()-begin:.2f}s", flush=True)
        frame_ids = np.asarray(window["idx"], np.int64)
        data.select_rows(frame_ids)
        images = images_for_window([data.paths[i] for i in frame_ids], data.size, grid)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        available, _ = torch.cuda.mem_get_info()
        start = time.monotonic()
        result = forward(model, images, args.chunk)
        seconds = time.monotonic() - start
        result["frame_ids"] = frame_ids
        verify_prediction(result, frame_ids, grid)
        temp = folder / "prediction.partial.npz"
        np.savez_compressed(temp, **result)
        temp.replace(pred)
        stats = {
            "window": window["id"], "utc": datetime.now(timezone.utc).isoformat(),
            "frames": len(frame_ids), "frame_ids": frame_ids.tolist(), "forward_seconds": seconds,
            "verified_checkpoint_keys": verified_keys, "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda, "device": "cuda",
            "prediction_sha256": sha256(pred), "prediction_bytes": pred.stat().st_size,
            "shapes": {key: list(np.shape(value)) for key, value in result.items()},
            "depth_quantiles_1_50_99": np.percentile(result["depth"], [1, 50, 99]).tolist(),
            "confidence_quantiles_1_50_99": np.percentile(result["depth_conf"], [1, 50, 99]).tolist(),
            "sky_pixels": int(result["sky"].sum()),
            "da3_learned_metric_scale": result["da3_learned_metric_scale"],
            "cuda_free_before_forward_mib": available / 2**20,
            "cuda_allocated_peak_mib": torch.cuda.max_memory_allocated() / 2**20,
            "cuda_reserved_peak_mib": torch.cuda.max_memory_reserved() / 2**20,
            "cpu_max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        }
        write_json(stats_path, stats)
        print(f"{window['id']} {len(frame_ids)} frames {grid[0]}x{grid[1]} in {seconds:.2f}s; "
              f"peak GPU allocation {stats['cuda_allocated_peak_mib']} MiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--width", type=int, default=392)
    parser.add_argument("--first", type=int, default=16)
    parser.add_argument("--new", type=int, default=12)
    parser.add_argument("--overlap", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=2)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--reuse", type=Path, help="Reuse an identical RGB-window prediction cache; recompute scale and fusion separately")
    args = parser.parse_args()
    if args.overlap < 3 or args.first < args.overlap or args.new < args.overlap or args.chunk < 1:
        parser.error("The scale solver needs three shared frames and a positive head chunk")
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("Stop-after must be a positive window count")
    infer(args)
