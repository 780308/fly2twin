"""Serve two in-process VR-Robo observations to a CPU simulator over private files."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .record import write_json
from .render import (camera_parameters, fingerprint, gaussian_metadata, import_upstream,
                     read_views, read_view_json, render_camera, rotation_pose, save_png)
from .sync_hook import TICKS, atomic_json, wait_for


def observe(request, known, camera_from_base):
    if request["tick"] != known["tick"] or request["t_s"] != known["timestamp_s"]:
        raise ValueError("Physical timestamp does not match the frozen time base")
    base = np.asarray(request["base_xyzw"], dtype=np.float64)
    if base.shape != (7,) or not np.isfinite(base).all():
        raise ValueError("Expected finite base xyz and quaternion xyzw")
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(base[3:]).as_matrix()
    transform[:3, 3] = base[:3]
    camera = transform @ camera_from_base
    # Use the live state regardless of how much it differs from the reference. Record the discrepancy.
    return known | {"c2w": camera.tolist(), "base_c2w": transform.tolist()}, float(np.max(np.abs(camera - known["c2w"])))


def run(args):
    started = time.perf_counter()
    runtime = import_upstream(args.vr_robo, args.rasterizer_root)
    torch = runtime.torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    camera_from_base = rotation_pose(read_view_json(args.base_from_summary)["base_from_camera"])
    views = {frame["tick"]: frame for frame in read_views(args.views, .05, 10.0)}
    model_id = fingerprint(args.ply) | gaussian_metadata(args.ply)
    manifest = args.replies / "worker_manifest.json"
    data = {"state": "RUNNING", "model": model_id, "rasterizer": fingerprint(runtime.rasterizer.__file__),
            "view_ledger": fingerprint(args.views), "base_from_summary": fingerprint(args.base_from_summary), "frames": []}
    write_json(manifest, data)
    try:
        with torch.inference_mode():
            torch.cuda.reset_peak_memory_stats()
            model = runtime.vr.GaussianModel(sh_degree=3)
            model.load_ply(str(args.ply))
            background = torch.zeros(3, device="cuda", dtype=torch.float32)
            pipeline = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False, debug=False)
            torch.cuda.synchronize()
            data["preload_s"] = time.perf_counter() - started
            atomic_json(args.replies / "ready.json", {"nonce": args.nonce, "state": "READY"})
            for tick in TICKS:
                frame_id = f"t{tick:04d}"
                raw = wait_for(args.requests / f"{frame_id}.json", args.request_timeout)
                received_ns = time.monotonic_ns()
                request = json.loads(raw)
                if request.get("nonce") != args.nonce or request.get("id") != frame_id:
                    raise ValueError(f"Mismatched request ID for expected tick {tick}")
                row, pose_delta = observe(request, views[tick], camera_from_base)
                rgb, matrices = render_camera(runtime, model, background, pipeline,
                                              camera_parameters(row, camera_from_base), .05, 10.)
                rgb_ns = time.monotonic_ns()
                image = save_png(args.replies, frame_id, rgb)
                encoded_ns = time.monotonic_ns()
                result = row | matrices | image | {"status": "PASS", "nonce": args.nonce,
                                                   "request_sha256": sha256(raw).hexdigest(),
                                                   "offline_c2w_max_abs_delta": pose_delta,
                                                   "received_monotonic_ns": received_ns,
                                                   "rgb_ready_monotonic_ns": rgb_ns,
                                                   "png_ready_monotonic_ns": encoded_ns,
                                                   "observation_ms": (rgb_ns - received_ns) * 1e-6,
                                                   "png_ms": (encoded_ns - rgb_ns) * 1e-6}
                atomic_json(args.replies / f"{frame_id}.json", result)
                data["frames"].append(result)
            data["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            data["state"] = "PASS"
    except Exception as exc:
        data.update(state="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        data["seconds"] = time.perf_counter() - started
        write_json(manifest, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("vr-robo", "rasterizer-root", "ply", "views", "base-from-summary", "requests", "replies"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--nonce", required=True)
    parser.add_argument("--request-timeout", type=float, default=30.0)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
