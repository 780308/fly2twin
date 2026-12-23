"""Render a world-aligned SH3 PLY at calibrated OpenCV c2w viewpoints."""

import argparse
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path
import json
import math
import os
import re
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
from plyfile import PlyData

from .record import write_json

UPSTREAM = "0d519b534158b5abff9246bd3f35a2747f926576"
PLY_FIELDS = (
    "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
    *(f"f_rest_{i}" for i in range(45)), "opacity",
    *(f"scale_{i}" for i in range(3)), *(f"rot_{i}" for i in range(4)),
)
REQUIRED_PLY_FIELDS = set(PLY_FIELDS) - {"nx", "ny", "nz"}


def fingerprint(path):
    path = Path(path).resolve(strict=True)
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest, "bytes": path.stat().st_size}


def gaussian_metadata(path):
    cloud = PlyData.read(path, mmap="r")
    if len(cloud.elements) != 1 or cloud.elements[0].name != "vertex":
        raise ValueError("expected a PLY containing only the vertex element")
    data = cloud["vertex"].data
    names = data.dtype.names
    if set(names) not in (REQUIRED_PLY_FIELDS, set(PLY_FIELDS)) or len(data) == 0:
        raise ValueError("expected a nonempty SH3 PLY with 59 required scalars and optional nx, ny, nz")
    for name in names:
        field = data[name]
        if field.dtype.kind != "f" or not np.isfinite(field).all():
            raise ValueError(f"invalid or nonfinite Gaussian field {name}")
    bounds = [[float(data[axis].min()) for axis in "xyz"], [float(data[axis].max()) for axis in "xyz"]]
    rotation_norm_sq = sum(np.square(data[f"rot_{i}"], dtype=np.float64) for i in range(4))
    if (rotation_norm_sq <= 1e-20).any():
        raise ValueError("Gaussian rotation quaternion has zero norm")
    scales = [data[f"scale_{i}"] for i in range(3)]
    if any(np.any((scale < -85) | (scale > 85)) for scale in scales):
        raise ValueError("Gaussian log scale is outside float32 normal range after exp")
    return {"vertices": len(data), "fields": list(names), "field_count": len(names), "sh_degree": 3, "xyz_bounds": bounds,
            "units": "m (input contract)", "gaussian_rotation_order": "wxyz",
            "log_scale_range": [float(min(s.min() for s in scales)), float(max(s.max() for s in scales))]}


def rotation_pose(value):
    pose = np.asarray(value, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("expected a finite 4x4 c2w")
    if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6, rtol=0):
        raise ValueError("invalid homogeneous c2w bottom row")
    rotation = pose[:3, :3]
    if not (np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
            and math.isclose(np.linalg.det(rotation), 1.0, abs_tol=1e-5)):
        raise ValueError("expected a proper rigid c2w rotation in SO(3)")
    return pose


def camera_parameters(row, base_from_camera=None):
    pose = rotation_pose(row["c2w"])
    width, height = row["width"], row["height"]
    if any(type(n) is not int or n <= 0 for n in (width, height)):
        raise ValueError("width and height must be positive integer pixel counts")
    intrinsics = np.asarray(row["K"], dtype=np.float64)
    if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
        raise ValueError("expected finite 3x3 K")
    (fx, skew, cx), (yx, fy, cy), last_row = intrinsics
    if fx <= 0 or fy <= 0 or abs(skew) > 1e-9 or abs(yx) > 1e-9 or not np.allclose(last_row, [0, 0, 1]):
        raise ValueError("expected positive focal lengths and zero skew in K")
    if "timestamp_s" in row:
        if type(row["timestamp_s"]) not in (float, int) or not math.isfinite(row["timestamp_s"]):
            raise ValueError("timestamp_s must be a finite number")
    if "tick" in row and (type(row["tick"]) is not int or row["tick"] < 0):
        raise ValueError("tick must be a nonnegative integer")
    parts = ("T_world_base", "T_base_camera")
    if any(key in row for key in parts):
        if not all(key in row for key in parts):
            raise ValueError("supply both T_world_base and T_base_camera")
        world_base, base_camera = (rotation_pose(row[key]) for key in parts)
        if not np.allclose(world_base @ base_camera, pose, atol=1e-6, rtol=0):
            raise ValueError("c2w disagrees with T_world_base @ T_base_camera")
    if base_from_camera is not None:
        world_base = rotation_pose(row["base_c2w"])
        if not np.allclose(world_base @ base_from_camera, pose, atol=1e-6, rtol=0):
            raise ValueError("c2w disagrees with base_c2w @ base_from_camera")
    return pose, intrinsics, width, height


def read_view_json(path):
    def reject_nonfinite(value):
        raise ValueError(f"invalid JSON number {value}")

    def finite_float(value):
        result = float(value)
        if not math.isfinite(result):
            reject_nonfinite(value)
        return result

    return json.loads(path.read_text(), parse_constant=reject_nonfinite, parse_float=finite_float)


def read_views(path, near=None, far=None):
    data = read_view_json(path)
    if (not isinstance(data, dict) or type(data.get("schema_version")) is not int
            or data["schema_version"] != 1 or data.get("convention") != "opencv_c2w"):
        raise ValueError("expected schema_version=1, convention=opencv_c2w")
    for key, value in (("near_m", near), ("far_m", far)):
        if value is not None and key in data and data[key] != value:
            raise ValueError(f"{key} in the input must equal the requested render plane")
    if data.get("pixel_centres", "integer") != "integer":
        raise ValueError("only integer pixel-centre coordinates are supported")
    frames = data.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("frames must be a nonempty list")
    used_ids = set()
    for frame in frames:
        frame_id = frame.get("id") if isinstance(frame, dict) else None
        if not isinstance(frame_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", frame_id):
            raise ValueError(f"invalid frame id {frame_id!r}")
        if frame_id in used_ids:
            raise ValueError(f"duplicate frame id {frame_id!r}")
        used_ids.add(frame_id)
    return frames


def import_upstream(source, binary):
    source, binary = source.resolve(strict=True), binary.resolve(strict=True)
    upstream = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    if upstream != UPSTREAM:
        raise ValueError(f"VR-Robo must be at {UPSTREAM}, got {upstream}")
    subprocess.run(["git", "-C", str(source), "diff", "--quiet", "HEAD", "--", "vrrobo_renderer"], check=True)
    sys.path.insert(0, str(source / "vrrobo_renderer"))
    sys.path.insert(0, str(binary))
    import torch
    import diff_plane_rasterization._C as rasterizer
    import render_server
    import gaussian_renderer
    import scene.cameras
    import scene.gaussian_model
    import utils.graphics_utils

    modules = (render_server, gaussian_renderer, scene.cameras, scene.gaussian_model, utils.graphics_utils)
    if not Path(rasterizer.__file__).resolve().is_relative_to(binary):
        raise RuntimeError(f"unexpected CUDA rasterizer {rasterizer.__file__}")
    if any(not Path(module.__file__).resolve().is_relative_to(source) for module in modules):
        raise RuntimeError("VR-Robo module path does not match the requested checkout")
    return SimpleNamespace(torch=torch, vr=render_server, rasterizer=rasterizer,
                           graphics=utils.graphics_utils, modules=modules)


def render_camera(runtime, model, background, pipeline, camera, near, far):
    pose, k, width, height = camera
    torch = runtime.torch
    w2c = np.linalg.inv(pose)
    view = torch.as_tensor(w2c.T.copy(), dtype=torch.float32, device="cuda")
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    f_to_fov = runtime.graphics.focal2fov
    # The rasterizer maps NDC to integer pixel centers via ((ndc + 1) * size - 1) / 2.
    projection = runtime.graphics.getProjectionMatrixCenterShift(near, far, cx + 0.5, cy + 0.5,
                                                                 fx, fy, width, height)
    full_projection = view @ projection.T.contiguous().to(device="cuda")
    camera = runtime.vr.MiniCam(width, height, f_to_fov(fy, height), f_to_fov(fx, width), near, far,
                               view, full_projection)
    rgb = runtime.vr.render(camera, model, pipeline, background, return_plane=False)["render"]
    if not bool(torch.isfinite(rgb).all()):
        raise ValueError("rasterizer returned nonfinite RGB")
    image = rgb.mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()
    torch.cuda.synchronize()
    return image, {"w2c": w2c.tolist(), "gpu_world_view_transform": view.cpu().tolist(),
                   "projection": projection.tolist(), "gpu_full_proj_transform": full_projection.cpu().tolist()}


def save_png(output, frame_id, rgb):
    relative = Path("frames", f"{frame_id}.png")
    path = output / relative
    partial = path.with_suffix(".png.part")
    Image.fromarray(rgb).save(partial, format="PNG")
    partial.replace(path)
    return {"image": str(relative), "sha256": fingerprint(path)["sha256"], "bytes": path.stat().st_size}


def report_cost(frames):
    values = [row["observation_ms"] for row in frames if row["status"] == "PASS"]
    result = {"first_observation_ms": values[0] if values else None, "observations": len(values),
              "warm_samples": max(0, len(values) - 1), "warm_median_ms": None, "warm_p95_ms": None}
    if len(values) > 1:
        result.update(warm_median_ms=float(np.median(values[1:])), warm_p95_ms=float(np.percentile(values[1:], 95)))
    return result


def run(args):
    started = time.perf_counter()
    frames = read_views(args.views, args.near, args.far)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "frames").mkdir()
    report = {"schema_version": 1, "backend": "VR-Robo with camera_clip.patch", "state": "RUNNING",
              "intended_frames": len(frames), "frames": [], "convention": "opencv_c2w",
              "near_m": args.near, "far_m": args.far, "pid": os.getpid(), "python": sys.executable,
              "stage_seconds": {}}
    manifest = args.output / "render_manifest.json"
    write_json(manifest, report)
    try:
        section_start = time.perf_counter()
        report["ply"] = fingerprint(args.ply) | gaussian_metadata(args.ply)
        report["views"] = fingerprint(args.views)
        base_from_camera = None
        if args.base_from_summary is not None:
            report["base_from_summary"] = fingerprint(args.base_from_summary)
            base_from_camera = rotation_pose(read_view_json(args.base_from_summary)["base_from_camera"])
            report["T_base_camera"] = base_from_camera.tolist()
        report["stage_seconds"]["audit_inputs"] = time.perf_counter() - section_start
        section_start = time.perf_counter()
        runtime = import_upstream(args.vr_robo, args.rasterizer_root)
        report["upstream_sha"] = UPSTREAM
        report["upstream_files"] = [fingerprint(module.__file__) for module in runtime.modules]
        report["rasterizer"] = fingerprint(runtime.rasterizer.__file__)
        report["adapter"] = fingerprint(__file__)
        report["rasterizer_patch"] = fingerprint(Path(__file__).with_name("camera_clip.patch"))
        torch = runtime.torch
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        report["stage_seconds"]["imports"] = time.perf_counter() - section_start
        section_start = time.perf_counter()
        with torch.inference_mode():
            torch.cuda.reset_peak_memory_stats()
            report["device"] = {"name": torch.cuda.get_device_name(), "torch": torch.__version__,
                                "cuda_runtime": torch.version.cuda}
            model = runtime.vr.GaussianModel(sh_degree=3)
            model.load_ply(str(args.ply))
            background = torch.zeros(3, device="cuda", dtype=torch.float32)
            pipeline = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False, debug=False)
            torch.cuda.synchronize()
            report["stage_seconds"]["load_gaussians_and_initialize_cuda"] = time.perf_counter() - section_start
            for row in frames:
                result = {"id": row["id"], "status": "FAIL"}
                for name in ("width", "height", "tick", "timestamp_s", "c2w", "K", "T_world_base", "T_base_camera",
                             "base_c2w", "phase", "split"):
                    if name in row:
                        result[name] = row[name]
                try:
                    camera = camera_parameters(row, base_from_camera)
                    frame_started = time.perf_counter()
                    rgb, matrices = render_camera(runtime, model, background, pipeline, camera, args.near, args.far)
                    rendered_at = time.perf_counter()
                    if "first_observation_ready_utc" not in report:
                        report["first_observation_ready_utc"] = datetime.now(timezone.utc).isoformat()
                        report["seconds_from_adapter_start_to_first_observation"] = rendered_at - started
                    result.update(matrices)
                    result.update(save_png(args.output, row["id"], rgb))
                    result.update(status="PASS", observation_ms=(rendered_at - frame_started) * 1000,
                                  png_ms=(time.perf_counter() - rendered_at) * 1000,
                                  nonblack_pixels=int(np.count_nonzero(rgb.any(axis=2))))
                except (KeyError, TypeError, ValueError, OverflowError, RuntimeError, OSError) as exc:
                    result["error"] = f"{type(exc).__name__}: {exc}"
                report["frames"].append(result)
                completed = len(report["frames"])
                if completed == 1 or completed % 30 == 0:
                    write_json(manifest, report)
            report["cuda_memory"] = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                     "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        report["state"] = "PASS" if all(row["status"] == "PASS" for row in report["frames"]) else "PARTIAL"
    except Exception as exc:
        report.update(state="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        for row in frames[len(report["frames"]):]:
            report["frames"].append({"id": row["id"], "status": "NOT_RUN", "error": report.get("error")})
        report["cost"] = report_cost(report["frames"])
        report["frame_png_bytes"] = sum(row.get("bytes", 0) for row in report["frames"])
        report["seconds"] = time.perf_counter() - started
        write_json(manifest, report)
    return 0 if report["state"] == "PASS" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vr-robo", type=Path, required=True)
    parser.add_argument("--rasterizer-root", type=Path, required=True)
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("--views", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-from-summary", type=Path,
                        help="validate each base_c2w @ base_from_camera against c2w")
    parser.add_argument("--near", type=float, default=0.05, help="near clip in metres")
    parser.add_argument("--far", type=float, default=10.0, help="far clip in metres")
    args = parser.parse_args()
    if not (0 < args.near < args.far and math.isfinite(args.far)):
        parser.error("require finite 0 < near < far")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
