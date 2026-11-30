"""Apply the frozen Omega backend to Truck training-only windows once weights are available."""

import argparse
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from depth_inputs import Inputs, read_json, sha256, write_json
from depth_vggt import pilot_indices, verify_prediction
from recon.depth.backends import plan_windows


NAME = "VGGT-Omega 1B 512 via frozen Fly2Twin backend"
REVISION = "1041e80fc0e911235d3426b0a3d9a81075111a53"
WEIGHT_SHA256 = "c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934"
REPO = Path(__file__).resolve().parents[2]


def infer(args):
    sys.path.insert(0, str(REPO / "third_party/vggt-omega"))
    import reconstruct_omega as omega
    import torch

    weight_path = args.weights.resolve(strict=True)
    inputs = Inputs.load(args.input)
    sw, sh = inputs.size
    if not 0.5 <= sh / sw <= 1:
        raise ValueError("Truck Omega cache requires landscape RGB without source cropping")
    revision = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    train_rows = pilot_indices(inputs) if args.pilot_four else inputs.train
    ids = inputs.ids[train_rows]
    windows = plan_windows(ids, first=args.first, new=args.new, overlap=args.overlap)
    w, h = args.width, round(sh / sw * args.width / 16) * 16
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    record = output / "windows.json"
    metadata = {"method": NAME, "source_commit": revision, "weight_revision": REVISION,
                "weight_sha256": WEIGHT_SHA256, "weight_path": str(weight_path),
                "input": str(inputs.path), "input_identity": inputs.identity,
                "image_sha256": {str(i): sha256(inputs.paths[i]) for i in ids},
                "resolution": [w, h], "image_transform": "Frozen Omega max_size bicubic resize",
                "camera_axes": "OpenCV right/down/forward", "depth": "optical camera-z in local Omega window units",
                "aggregator_frame_chunk": args.frame_chunk, "attention_backend": "auto", "pilot_four": args.pilot_four,
                "windows": windows, "train_rgb_frame_ids": ids.tolist(),
                "excluded_evaluation_frame_ids": inputs.ids[inputs.test].tolist()}
    if record.is_file() and read_json(record) != metadata:
        raise ValueError("Existing Omega plan differs from current inputs or settings")
    write_json(record, metadata)
    model = None
    for window in windows[:args.stop_after]:
        folder = output / window["id"]
        folder.mkdir(exist_ok=True)
        prediction_path = folder / "prediction.npz"
        stats_path = folder / "report.json"
        frame_ids = np.asarray(window["idx"], dtype=np.int64)
        inputs.select_rows(frame_ids)
        if prediction_path.is_file() and stats_path.is_file():
            if read_json(stats_path)["prediction_sha256"] != sha256(prediction_path):
                raise ValueError(f"Existing Omega prediction differs from its recorded hash: {prediction_path}")
            with np.load(prediction_path, allow_pickle=False) as arrays:
                verify_prediction(arrays, frame_ids, (w, h))
            continue
        paths = [inputs.paths[i] for i in frame_ids]
        for path in paths:
            with Image.open(path) as image:
                if image.size != inputs.size:
                    raise ValueError(f"RGB resolution contradicts manifest: {path}")
        images = omega.load_and_preprocess_images(paths, mode="max_size", image_resolution=args.width)
        if tuple(images.shape[-2:]) != (h, w):
            raise ValueError("Omega returned an unexpected grid; review Truck's pixel transform")
        if model is None:
            model = omega.load_model(str(weight_path), "cuda", expected_sha256=WEIGHT_SHA256,
                                     aggregator_frame_chunk_size=args.frame_chunk)
        torch.cuda.synchronize()
        available, _ = torch.cuda.mem_get_info()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        values = omega.run_inference(model, images, "cuda")
        elapsed = time.monotonic() - start
        values["frame_ids"] = frame_ids
        verify_prediction(values, frame_ids, (w, h))
        temp = folder / "prediction.partial.npz"
        np.savez_compressed(temp, **values)
        temp.replace(prediction_path)
        stats = {"window": window["id"], "frames": len(frame_ids), "frame_ids": frame_ids.tolist(),
                 "forward_seconds": elapsed, "cuda_free_before_forward_mib": available / 2**20,
                 "cuda_allocated_peak_mib": torch.cuda.max_memory_allocated() / 2**20,
                 "cuda_reserved_peak_mib": torch.cuda.max_memory_reserved() / 2**20,
                 "prediction_sha256": sha256(prediction_path), "prediction_bytes": prediction_path.stat().st_size,
                 "shapes": {key: list(value.shape) for key, value in values.items()},
                 "depth_quantiles_1_50_99": np.percentile(values["depth"], [1, 50, 99]).tolist(),
                 "confidence_quantiles_1_50_99": np.percentile(values["depth_conf"], [1, 50, 99]).tolist()}
        write_json(stats_path, stats)
        print(f"Omega {window['id']} {len(frame_ids)} frames {w}x{h} in {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--first", type=int, default=40)
    parser.add_argument("--new", type=int, default=30)
    parser.add_argument("--overlap", type=int, default=10)
    parser.add_argument("--frame-chunk", type=int, default=10)
    parser.add_argument("--pilot-four", action="store_true")
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    if args.overlap < 3 or args.first < args.overlap or args.new < args.overlap or not 16 <= args.width or args.width % 16:
        parser.error("Use a width divisible by 16 and at least three shared frames")
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("Stop-after must be a positive window count")
    infer(args)
