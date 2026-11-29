"""Render the Omega SH3 using the exact published A-route arrays and video checks."""

import argparse
import fcntl
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
import torch

from fit_scene import load_export
from omega_round2 import BASE, DEV_IDS, OUT, RUN, WORK, checked, identity, read_json, save_json
from presentation_video import executable
import walkthrough as movie
from walkthrough_path import build, FRAME_COUNT, FPS, SIZE

A = WORK / "progress/round2/video"
ROUTE_SHA256 = "5a3f0af23791fe8b6978c91ec124c800c6203fe7561575ba6637017db4acae2a"


def route():
    reference = read_json(A / "walkthrough_manifest.json")
    ref = checked(reference["files"]["walkthrough_cameras.npz"])
    if ref["sha256"] != ROUTE_SHA256:
        raise ValueError("The frozen A walkthrough camera file has changed")
    with np.load(ref["path"], allow_pickle=False) as z:
        timeline = dict(z)
    original, gaps, anchors, dev, _ = build(BASE, read_json(BASE / "export/scene.json"))
    if timeline.keys() != original.keys() or any(
        not np.array_equal(timeline[k], original[k]) for k in timeline
    ):
        raise ValueError("Published camera arrays differ from the native A route")
    if [v["id"] for v in anchors] != [
        v["id"] for v in read_json(OUT / "input/train.json")["training"]
    ]:
        raise ValueError("Source-route anchor IDs differ from Omega training input")
    checked_dev = read_json(OUT / "input/evaluation.json")["views"]
    if [v["id"] for v in checked_dev] != DEV_IDS:
        raise ValueError("Wrong development controls")
    if len(timeline["frame"]) != FRAME_COUNT or (reference["fps"], reference["resolution"]) != (
        FPS,
        [SIZE, SIZE],
    ):
        raise ValueError("The fixed A movie parameters changed")
    return reference, ref, timeline, gaps, anchors, dev


def model_and_cameras(root, reference):
    scene = read_json(root / "export/scene.json")
    evaluation = read_json(root / "evaluation/summary.json")
    norm = scene["world_from_normalized"]
    if norm != reference["normalization"]:
        raise ValueError("Camera normalization differs from the exact A-route frame")
    with np.load(root / "export/cameras.npz", allow_pickle=False) as z:
        by_id = {int(i): j for j, i in enumerate(z["frame_ids"])}
        views = (
            read_json(OUT / "input/train.json")["training"]
            + read_json(OUT / "input/evaluation.json")["views"]
        )
        if set(by_id) != {v["id"] for v in views}:
            raise ValueError("Exported train/development camera IDs differ from the frozen route")
        for v in views:
            j = by_id[v["id"]]
            if (
                not np.array_equal(z["c2w"][j], v["c2w"])
                or not np.array_equal(z["K"][j], v["K"])
                or int(z["timestamp_ns"][j]) != v["record_ns"]
            ):
                raise ValueError(f"Exported camera differs from route contract: {v['id']}")
    ply = identity(root / "export" / scene["preferred_model"]["path"])
    count = scene["gaussian_count"]
    if (
        not scene["preferred_model"]["full_sh"]
        or scene["preferred_model"]["sh_degree"] != 3
        or count != evaluation["model_points"]
        or evaluation["ply_sha256"] != ply["sha256"]
    ):
        raise ValueError("Full SH3 reloaded export must match its fixed-camera evaluation")
    center = np.array(norm["center"])
    scale = norm["meters_per_unit"]
    model = load_export(Path(ply["path"]), center, scale)
    if model["shN"].shape != (count, 15, 3):
        raise ValueError("Unexpected SH3 coefficient shape")
    return model, ply, evaluation, center, scale


@torch.inference_mode()
def run(control):
    reference, camera, timeline, gaps, anchors, dev = route()
    root = BASE if control else RUN
    lock = WORK / "environment/continuation/gpu.lock"
    if not control and not (RUN / "evaluation/paired.json").is_file():
        raise FileNotFoundError("Complete the fixed-camera model comparison first")
    with lock.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.free,memory.used", "--format=csv,noheader"],
            text=True,
        ).strip()
        cv2.setNumThreads(1)
        start = time.monotonic()
        model, ply, evaluation, center, scale = model_and_cameras(root, reference)
        poses = torch.from_numpy(timeline["c2w_normalized"]).cuda()
        intrinsics = torch.from_numpy(timeline["K_gsplat"]).cuda()
        if control:
            comparisons = []
            for label, frame in [("first", 0), ("last", FRAME_COUNT - 1)]:
                rgb, alpha = movie.render_frame(model, poses, intrinsics, frame)
                for suffix, arr in [
                    ("rgb", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)),
                    ("alpha", alpha),
                ]:
                    p = A / "samples" / f"{label}_{frame:04d}_{suffix}.png"
                    previous = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                    if not np.array_equal(previous, arr):
                        raise ValueError("Archived A reference frame differs")
                    comparisons.append({"frame": frame, "type": suffix, "unequal_pixels": 0})
            save_json(
                OUT / "walkthrough_interface.json",
                {
                    "camera_file": camera,
                    "matching_route_fields": len(timeline),
                    "timeline_frames": FRAME_COUNT,
                    "comparison": comparisons,
                    "render_source": "existing A full SH3 control",
                    "actual_omega_movie_rendered": False,
                    "gpu_before": gpu,
                    "gpu_wall_s": time.monotonic() - start,
                },
            )
            return
        dest = RUN / "video"
        dest.mkdir(parents=True, exist_ok=True)
        mask, mask_sources = movie.input_mask(dev, anchors, root)
        checks = movie.fixed_camera_check(
            root, dest, model, dev, center, scale, evaluation["resolution"]
        )
        pending = dest / ".walkthrough-render.mp4"
        final = dest / "walkthrough.mp4"
        ffmpeg, ffprobe = (
            executable(reference["ffmpeg_command"][0], name) for name in ("ffmpeg", "ffprobe")
        )
        rows, command = movie.encode(ffmpeg, pending, model, poses, intrinsics, mask, FRAME_COUNT)
        quality = movie.inspect_render(dest, timeline, gaps, rows, model, poses, intrinsics, mask)
        elapsed = time.monotonic() - start
    validation = movie.validate_mp4(ffmpeg, ffprobe, pending, FRAME_COUNT, dest, quality["samples"])
    validation["ffprobe"]["format"]["filename"] = str(final)
    pending.replace(final)
    save_json(dest / "walkthrough_quality.json", quality)
    save_json(dest / "walkthrough_video_check.json", validation)
    save_json(
        dest / "walkthrough_manifest.json",
        {
            "model": ply,
            "camera_file_from_A": camera,
            "same_route_fields": len(timeline),
            "frames": FRAME_COUNT,
            "resolution": [SIZE, SIZE],
            "fps": FPS,
            "duration_s": FRAME_COUNT / FPS,
            "gpu_lock": str(lock),
            "gpu_before": gpu,
            "gpu_wall_s": elapsed,
            "ffmpeg_command": command,
            "mask_sources": mask_sources,
            "fixed_checks_exact": sum(row["equal"] for row in checks),
            "sh_degree": 3,
            "video": identity(final),
            "A_video": checked(reference["files"]["walkthrough.mp4"]),
            "actual_omega_movie_rendered": True,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--control-only",
        action="store_true",
        help="Check the adapter on A without producing an Omega movie",
    )
    run(parser.parse_args().control_only)
