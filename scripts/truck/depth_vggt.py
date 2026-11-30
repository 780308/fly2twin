"""Run the public VGGT depth and camera heads on training-only Truck windows."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np

from depth_inputs import Inputs, read_json, reuse_prediction_file, sha256, verify_prediction_reuse, write_json
from recon.depth.backends import plan_windows


SOURCE_COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"
WEIGHT_SHA256 = "f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e"
METHOD = "facebook/VGGT-1B original camera and DPT depth heads"


def image_grid(size, width):
    sw, sh = size
    height = max(14, round(sh * width / sw / 14) * 14)
    if width % 14 or width < 14 or height > width:
        raise ValueError("Expected landscape Truck RGB and a width divisible by 14")
    return width, height


def images_for_window(paths, size, grid):
    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_tensor

    result = []
    for path in paths:
        with Image.open(path) as image:
            if image.size != size:
                raise ValueError(f"RGB resolution contradicts manifest: {path}")
            image = image.convert("RGB")
            result.append(to_tensor(image.resize(grid, Image.Resampling.BICUBIC)))
    return torch.stack(result)


def pilot_indices(inputs):
    """Pick adjacent training images with a strong baseline and shared viewing direction."""
    candidates = np.lib.stride_tricks.sliding_window_view(inputs.train, 4)
    trial = inputs.poses[candidates]
    centers = trial[:, :, :3, 3]
    centered = centers - centers.mean(axis=1, keepdims=True)
    extent = np.linalg.norm(centered, axis=-1).max(axis=1)
    rotations = trial[:, :, :3, :3]
    trace = np.einsum("mfab,mgab->mfg", rotations, rotations)
    angle = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
    eligible = np.sum(angle < 30, axis=2).min(axis=1) >= 2
    if not eligible.any() or extent.max() <= 0:
        raise ValueError("No four training RGBs share the frozen fusion view neighborhood")
    return candidates[np.argmax(np.where(eligible, extent, -1))]


def verify_prediction(values, ids, grid):
    n, (w, h) = len(ids), grid
    expected = {"depth": (n, h, w, 1), "depth_conf": (n, h, w),
                "extrinsic": (n, 3, 4), "intrinsic": (n, 3, 3)}
    for key, shape in expected.items():
        if values[key].shape != shape or not np.isfinite(values[key]).all():
            raise ValueError(f"Invalid VGGT {key}, expected finite array {shape}")
    rotation = values["extrinsic"][:, :, :3]
    if (np.any(values["depth"] <= 0) or np.any(values["depth_conf"] < 0)
            or not np.allclose(rotation @ rotation.transpose(0, 2, 1), np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(rotation), 1, atol=1e-4)
            or np.any(values["intrinsic"][:, [0, 1], [0, 1]] <= 0)
            or not np.array_equal(values["frame_ids"], ids)):
        raise ValueError("Invalid camera convention, positive depth, confidence or window ownership")


def prepare_model(args):
    import torch
    from safetensors import safe_open

    torch.set_num_threads(args.threads)
    source = args.source.resolve(strict=True)
    if (source / ".git").exists():
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--", "vggt"]):
            raise ValueError("VGGT package working tree differs from its official pin")
    else:
        record = read_json(source / "_source.json")
        if record["repository"] != "https://github.com/facebookresearch/vggt":
            raise ValueError("VGGT snapshot does not cite the official source repository")
        revision = record["commit"]
        files = {str(path.relative_to(source)) for path in (source / "vggt").rglob("*.py")}
        if (not files or not files.issubset(record["file_sha256"])
                or any(sha256(source / name) != digest for name, digest in record["file_sha256"].items())):
            raise ValueError("VGGT source snapshot differs from its recorded pin")
    if revision != SOURCE_COMMIT:
        raise ValueError(f"Need pinned official VGGT source {SOURCE_COMMIT}, got {revision}")
    sys.path.insert(0, str(source))
    from vggt.models.vggt import VGGT

    if sha256(args.weights) != WEIGHT_SHA256:
        raise ValueError("VGGT safetensors differs from the pinned public checkpoint")
    model = VGGT().eval()
    expected = {key: tuple(tensor.shape) for key, tensor in model.state_dict().items()}
    with safe_open(args.weights, framework="pt", device="cpu") as store:
        shapes = {key: tuple(store.get_slice(key).get_shape()) for key in store.keys()}
        if shapes != expected:
            missing, extra = set(expected) - set(shapes), set(shapes) - set(expected)
            mismatched = [key for key in set(expected) & set(shapes) if expected[key] != shapes[key]]
            raise ValueError(f"VGGT contract differs: {len(missing)} missing, {len(extra)} extra, {mismatched} shapes")
        model.load_state_dict({key: store.get_tensor(key) for key in expected}, strict=True, assign=True)
    model.point_head = None
    model.track_head = None
    model.requires_grad_(False)
    device = torch.device(args.device)
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    model.aggregator.to(dtype=dtype)
    model.aggregator.to(device)
    if not args.offload:
        model.camera_head.to(device)
        model.depth_head.to(device)
    return model, device, dtype, len(expected)


def run_model(model, images, device, dtype, head_chunk, offload):
    import torch
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    images = images[None].to(device)
    with torch.inference_mode():
        if offload:
            model.aggregator.to(device)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype == torch.bfloat16, cache_enabled=False):
            tokens, patch_start = model.aggregator(images)
        if offload:
            model.aggregator.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            model.camera_head.to(device)

        # Camera uses only the final camera token. Convert one depth chunk at a time.
        pose = model.camera_head([tokens[-1][:, :, :1].float()])[-1]
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose, images.shape[-2:])
        if offload:
            model.camera_head.to("cpu")
            model.depth_head.to(device)
        depth, conf = [], []
        for start in range(0, images.shape[1], head_chunk):
            part = slice(start, start + head_chunk)
            features = [None if x is None else x[:, part].float() for x in tokens]
            z, c = model.depth_head(features, images[:, part], patch_start, frames_chunk_size=head_chunk)
            depth.append(z[0].float().cpu().numpy())
            conf.append(c[0].float().cpu().numpy())
        if offload:
            model.depth_head.to("cpu")
        return {"depth": np.concatenate(depth), "depth_conf": np.concatenate(conf),
                "extrinsic": extrinsic[0].float().cpu().numpy(),
                "intrinsic": intrinsic[0].float().cpu().numpy()}


def infer(args):
    import torch

    data = Inputs.load(args.input)
    train = pilot_indices(data) if args.pilot_four else data.train
    ids = data.ids[train]
    hierarchy = plan_windows(ids, first=args.first, new=args.new, overlap=args.overlap)
    if not args.pilot_four and (args.overlap < 3 or args.first < args.overlap or args.new < args.overlap):
        raise ValueError("The frozen scale solver needs at least three shared frames")
    grid = image_grid(data.size, args.width)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "windows.json"
    metadata = {
        "method": METHOD, "source_commit": SOURCE_COMMIT, "weight_sha256": WEIGHT_SHA256,
        "weight_revision": "860abec7937da0a4c03c41d3c269c366e82abdf9",
        "input": str(data.path), "input_identity": data.identity,
        "image_sha256": {str(i): sha256(data.paths[i]) for i in ids},
        "resolution": list(grid), "image_transform": "PIL RGB bicubic full-frame resize; no crop or pad",
        "aggregator_precision": args.precision, "head_precision": "float32",
        "camera_axes": "OpenCV right/down/forward", "depth": "optical camera-z in local VGGT window units",
        "device": args.device, "head_chunk": args.head_chunk, "head_offload": args.offload,
        "pilot_four": args.pilot_four, "windows": hierarchy,
        "train_rgb_frame_ids": ids.tolist(), "excluded_evaluation_frame_ids": data.ids[data.test].tolist(),
    }
    if args.reuse is not None:
        identity_fields = ("method", "source_commit", "weight_revision", "weight_sha256", "image_sha256", "resolution",
                           "image_transform", "aggregator_precision", "head_precision", "device", "head_chunk", "head_offload",
                           "windows", "train_rgb_frame_ids", "excluded_evaluation_frame_ids")
        reused = verify_prediction_reuse(args.reuse, metadata, identity_fields)
    if plan_path.is_file() and read_json(plan_path) != metadata:
        raise ValueError("Existing depth plan has different input, weights or forward parameters")
    write_json(plan_path, metadata)
    limit = len(hierarchy) if args.stop_after is None else args.stop_after
    model, device, dtype, verified_keys = None, None, None, None
    for win in hierarchy[:limit]:
        folder = output / win["id"]
        folder.mkdir(exist_ok=True)
        prediction = folder / "prediction.npz"
        stats_path = folder / "report.json"
        if prediction.is_file() and stats_path.is_file():
            if read_json(stats_path)["prediction_sha256"] != sha256(prediction):
                raise ValueError(f"Existing prediction file does not match its record: {prediction}")
            with np.load(prediction, allow_pickle=False) as values:
                verify_prediction(values, win["idx"], grid)
            print(f"Reusing verified {prediction}", flush=True)
            continue
        if args.reuse is not None:
            reuse_prediction_file(reused / win["id"], folder, lambda arrays: verify_prediction(arrays, win["idx"], grid))
            continue
        if model is None:
            startup = time.monotonic()
            model, device, dtype, verified_keys = prepare_model(args)
            print(f"Loaded {verified_keys} verified official checkpoint keys in {time.monotonic()-startup:.2f}s", flush=True)
        frame_ids = np.asarray(win["idx"], np.int64)
        data.select_rows(frame_ids)
        images = images_for_window([data.paths[i] for i in frame_ids], data.size, grid)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            available, _ = torch.cuda.mem_get_info(device)
        else:
            available = None
        tick = time.monotonic()
        values = run_model(model, images, device, dtype, args.head_chunk, args.offload)
        elapsed = time.monotonic() - tick
        values["frame_ids"] = frame_ids
        verify_prediction(values, frame_ids, grid)
        temp = folder / "prediction.partial.npz"
        np.savez_compressed(temp, **values)
        temp.replace(prediction)
        report = {
            "window": win["id"], "utc": datetime.now(timezone.utc).isoformat(),
            "frames": len(frame_ids), "frame_ids": frame_ids.tolist(), "forward_seconds": elapsed,
            "verified_checkpoint_keys": verified_keys, "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda, "device": str(device),
            "prediction_sha256": sha256(prediction), "prediction_bytes": prediction.stat().st_size,
            "shapes": {key: list(value.shape) for key, value in values.items()},
            "depth_quantiles_1_50_99": np.percentile(values["depth"], [1, 50, 99]).tolist(),
            "confidence_quantiles_1_50_99": np.percentile(values["depth_conf"], [1, 50, 99]).tolist(),
            "cuda_free_before_forward_mib": None if available is None else available / 2**20,
            "cuda_allocated_peak_mib": None if available is None else torch.cuda.max_memory_allocated(device) / 2**20,
            "cuda_reserved_peak_mib": None if available is None else torch.cuda.max_memory_reserved(device) / 2**20,
            "cpu_max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        }
        write_json(stats_path, report)
        print(f"{win['id']} {len(frame_ids)} frames {grid[0]}x{grid[1]} in {elapsed:.2f}s; "
              f"peak GPU allocation {report['cuda_allocated_peak_mib']} MiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--width", type=int, default=518)
    parser.add_argument("--first", type=int, default=40)
    parser.add_argument("--new", type=int, default=30)
    parser.add_argument("--overlap", type=int, default=10)
    parser.add_argument("--head-chunk", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--offload", action="store_true")
    parser.add_argument("--pilot-four", action="store_true")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--reuse", type=Path, help="Reuse an identical RGB-window prediction cache; recompute scale and fusion separately")
    args = parser.parse_args()
    if min(args.first, args.new, args.overlap, args.head_chunk, args.threads) <= 0:
        parser.error("Window dimensions, head chunk and thread count must be positive")
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("Stop-after must be a positive window count")
    infer(args)
