"""Produce a sealed RGB-D batch or check camera geometry before acquisition."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import resource
import sys
from time import perf_counter

# OpenCV treats the EXR codec as opt-in. Leave these settings local to this worker.
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import cv2
import numpy as np
import open3d as o3d
from PIL import Image
import PIL

from .materials import FIXED_FILM_EXPOSURE
from .scene import BUILD_MIN, BUILD_MAX, CAMERA_NEAR, DEPTH_SCALE, Scene, metric_depth_png, pixel_rays


def sha(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def write(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def load_requests(path):
    spec = json.loads(path.read_text())
    width, height = spec["width"], spec["height"]
    k = np.asarray(spec["K"], dtype=float)
    if (type(width) is not int or type(height) is not int or min(width, height) <= 0
            or k.shape != (3, 3) or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0 or k[0, 1] != 0 or k[1, 0] != 0
            or not np.allclose(k[2], [0, 0, 1], atol=1e-10)):
        raise ValueError("Expected positive focal lengths, integer image dimensions and pinhole K")
    seen, poses = set(), []
    for frame in spec["frames"]:
        frame_id = str(frame["id"])
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", frame_id) or frame_id in seen:
            raise ValueError(f"Unsafe or duplicate frame ID: {frame_id}")
        pose = np.asarray(frame["c2w"], dtype=float)
        if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-10)
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-7)
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-7)):
            raise ValueError(f"Expected right-handed metric OpenCV c2w: {frame_id}")
        seen.add(frame_id)
        poses.append(pose)
    if not poses:
        raise ValueError("Empty camera batch")
    return spec, width, height, k, poses


def acquisition_rows(scene, k, width, height, spec, poses, out):
    for folder in ("rgb", "z", "depth"):
        (out / folder).mkdir()
    rays = pixel_rays(k, width, height)
    for frame, pose in zip(spec["frames"], poses, strict=True):
        t0 = perf_counter()
        rgb, z, counts = scene.render(rays, pose)
        depth = metric_depth_png(z)
        outcomes = {
            "rgb": f"rgb/{frame['id']}.png", "z": f"z/{frame['id']}.npy",
            "depth": f"depth/{frame['id']}.png",
        }
        Image.fromarray(rgb).save(out / outcomes["rgb"], compress_level=1)
        np.save(out / outcomes["z"], z, allow_pickle=False)
        Image.fromarray(depth).save(out / outcomes["depth"], compress_level=1)
        hashes = {key: sha(out / value) for key, value in outcomes.items()}
        yield frame | outcomes | {
            "sha256": hashes, "reference_valid": int((z > 0).sum()),
            "build_valid": int((depth > 0).sum()), "under_0_5_m": int(((z > 0) & (z < BUILD_MIN)).sum()),
            "over_6_m": int((z > BUILD_MAX).sum()), "visible_material_pixels": counts,
            "seconds": perf_counter() - t0,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True, help="Original read-only OBJ/MTL/lightmap directory")
    parser.add_argument("--materials", type=Path, required=True, help="Original living_room_code.tgz archive")
    parser.add_argument("--world", type=Path, required=True, help="The Phase XIII ICL world.json registration")
    parser.add_argument("--input", type=Path, required=True, help="JSON containing K, width, height and frames")
    parser.add_argument("--out", type=Path, required=True, help="A new batch directory")
    parser.add_argument("--threads", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--check-only", action="store_true", help="Only test camera geometry; write no images")
    parser.add_argument("--save-mtl", action="store_true", help="Keep the corrected OBJ MTL in a calibration batch")
    args = parser.parse_args()
    start = perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    cv2.setNumThreads(1)
    raw, package, world, request = (path.resolve(strict=True)
                                     for path in (args.scene, args.materials, args.world, args.input))
    spec, width, height, k, poses = load_requests(request)
    scene = Scene(raw, package, world, args.threads, color=not args.check_only)
    args.out.mkdir(parents=True, exist_ok=False)
    receipt = {
        "schema_version": 1, "status": "PASS", "started_utc": started, "pid": os.getpid(),
        "K": k.tolist(), "width": width, "height": height, "camera_frame": "OpenCV right/down/forward",
        "world_frame": "Phase XIII ICL registered Z up, metres", "pixel_centers": "integer",
        "input": str(request), "input_sha256": sha(request),
        "source_sha256": {"living-room.obj": sha(raw / "living-room.obj"),
                          "living-room.mtl": sha(raw / "living-room.mtl"),
                          "living_room_code.tgz": sha(package), "world.json": sha(world)},
        "source": scene.identity, "threads": args.threads,
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "open3d": o3d.__version__,
                     "opencv": cv2.__version__, "pillow": PIL.__version__},
        "entrypoint_sha256": {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))
                              if p.name in {"__main__.py", "scene.py", "materials.py"}},
    }
    if args.check_only:
        info = scene.inspect(k, width, height, poses)
        rows = [frame | r for frame, r in zip(spec["frames"], info, strict=True)]
        rejected = sum(row["status"] != "PASS" for row in rows)
        receipt.update(mode="camera_check", camera_near_m=CAMERA_NEAR,
                       minimum_camera_surface_clearance_m=CAMERA_NEAR, rejected=rejected, frames=rows)
        receipt["status"] = "REJECTED_CAMERAS" if rejected else "PASS"
    else:
        corrected = scene.materials.corrected.encode()
        if args.save_mtl:
            (args.out / "living-room.corrected.mtl").write_bytes(corrected)
        receipt.update(
            mode="rgbd", range_m=[BUILD_MIN, BUILD_MAX], depth_scale=DEPTH_SCALE,
            raw_z="float32 first positive optical z in m; zero on miss; no near/far crop",
            model="single integer-center ray; Open3D/Embree CPU first hit, opaque",
            lightmaps=scene.materials.lightmap_info, albedos=scene.materials.albedo_info,
            mtl_repairs=scene.materials.repairs, corrected_mtl_sha256=sha256(corrected).hexdigest(),
            appearance={"exposure": FIXED_FILM_EXPOSURE, "mapping": "linear diffuse × official EXR; exposure; [0,1] clamp; IEC sRGB8",
                        "approximations": "no specular, reflection, transmissive volume, wall pigment turbulence, "
                        "focal blur, or multisample antialiasing"},
            frames=list(acquisition_rows(scene, k, width, height, spec, poses, args.out)),
        )
    elapsed = perf_counter() - start
    receipt.update(seconds=elapsed, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    staging = args.out / ".manifest.pending"
    write(staging, receipt)
    staging.replace(args.out / "manifest.json")
    print(json.dumps({"status": receipt["status"], "mode": receipt["mode"], "frames": len(poses),
                      "seconds": elapsed, "manifest": str(args.out / "manifest.json")}))


if __name__ == "__main__":
    main()
