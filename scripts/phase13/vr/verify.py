"""Check calibrated input and reopen every valid rendered frame on CPU."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .record import write_json
from .render import camera_parameters, fingerprint, read_view_json, read_views, rotation_pose


def audit_views(path, base_from_summary):
    source = read_views(path)
    base_from_camera = None
    if base_from_summary is not None:
        base_from_camera = rotation_pose(read_view_json(base_from_summary)["base_from_camera"])
    errors = []
    rotations = []
    base_composition_errors = []
    for frame in source:
        try:
            pose, _, _, _ = camera_parameters(frame, base_from_camera)
        except (KeyError, ValueError, TypeError) as exc:
            errors.append({"id": frame["id"], "error": f"{type(exc).__name__}: {exc}"})
            continue
        rotations.append(np.linalg.det(pose[:3, :3]))
        if base_from_camera is not None:
            base_composition_errors.append(np.max(np.abs(np.asarray(frame["base_c2w"]) @ base_from_camera - pose)))
    return {"state": "FAIL" if errors else "PASS", "source": fingerprint(path), "frames": len(source),
            "errors": errors, "determinant_range": [float(min(rotations)), float(max(rotations))] if rotations else None,
            "max_abs_base_composition_error": float(max(base_composition_errors)) if base_composition_errors else None}


def verify_render(path, views_path):
    data = read_view_json(path / "render_manifest.json")
    source = read_views(views_path)
    rendered = data["frames"]
    if [r["id"] for r in source] != [r["id"] for r in rendered]:
        raise ValueError("render ledger frame IDs or order differ from the view input")
    if fingerprint(views_path)["sha256"] != data["views"]["sha256"]:
        raise ValueError("view input SHA differs from the render ledger")
    failures, image_count, black_frames = [], 0, []
    reprojection_errors = []
    for frame, recorded in zip(source, rendered, strict=True):
        frame_id = frame["id"]
        if recorded["status"] != "PASS":
            failures.append({"id": frame_id, "error": recorded.get("error", recorded["status"])})
            continue
        try:
            pose, calibration, width, height = camera_parameters(frame)
            for key in ("c2w", "K", "width", "height", "timestamp_s", "tick", "base_c2w"):
                if key in frame and recorded[key] != frame[key]:
                    raise ValueError(f"recorded {key} differs from requested {key}")
            relative = f"frames/{frame_id}.png"
            if recorded["image"] != relative:
                raise ValueError("unexpected RGB path")
            image_path = path / relative
            if fingerprint(image_path)["sha256"] != recorded["sha256"]:
                raise ValueError("RGB checksum changed")
            with Image.open(image_path) as rgb:
                if rgb.mode != "RGB" or rgb.size != (width, height):
                    raise ValueError("expected RGB at the requested size")
                rgb.load()
                if rgb.getbbox() is None:
                    black_frames.append(frame_id)
            camera_point = np.array([0.13, -0.17, 1.2, 1.0])
            world_point = pose @ camera_point
            full = np.asarray(recorded["gpu_full_proj_transform"])
            clip = world_point @ full
            pixel = ((clip[:2] / clip[3] + 1) * [width, height] - 1) / 2
            target = (calibration @ camera_point[:3])[:2] / camera_point[2]
            error_px = float(np.linalg.norm(pixel - target))
            if error_px > 0.005:
                raise ValueError(f"GPU transform projects {error_px:.5f} px away from requested calibration")
            reprojection_errors.append(error_px)
            image_count += 1
        except (KeyError, OSError, TypeError, ValueError) as exc:
            failures.append({"id": frame_id, "error": f"{type(exc).__name__}: {exc}"})
    actual_pngs = {p.name for p in (path / "frames").glob("*.png")}
    expected_pngs = {f"{r['id']}.png" for r in rendered if r["status"] == "PASS"}
    unexpected = sorted(actual_pngs - expected_pngs)
    state = "PASS" if not failures and not unexpected and data["state"] == "PASS" else "FAIL"
    return {"state": state, "run": str(path.resolve()), "source": fingerprint(views_path),
            "expected_images": len(source), "images_reopened": image_count,
            "failed": failures, "unexpected_pngs": unexpected, "all_black_frame_ids": black_frames,
            "largest_gpu_projection_error_px": max(reprojection_errors, default=None)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    inputs = commands.add_parser("views")
    inputs.add_argument("views", type=Path)
    inputs.add_argument("report", type=Path)
    inputs.add_argument("--base-from-summary", type=Path)
    rendered = commands.add_parser("render")
    rendered.add_argument("run", type=Path)
    rendered.add_argument("views", type=Path)
    rendered.add_argument("report", type=Path)
    args = parser.parse_args()
    if args.action == "views":
        evidence = audit_views(args.views, args.base_from_summary)
    else:
        evidence = verify_render(args.run, args.views)
    write_json(args.report, evidence)
    return 0 if evidence["state"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
