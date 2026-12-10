"""Kit entry point binding native images to the current patrol solve and telemetry."""
import csv
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

script = Path(__file__).resolve()
sys.path[:0] = [str(script.parent), str(script.parents[1]), str(script.parents[1] / "patrol")]

from patrol import execute
from scene_common import OUTPUT, put_json, require, run_kit_task, sha256
from viewport import Recorder


async def run():
    package = Path("/package")
    experiment = Path("/experiment.json")
    case = os.environ["PHASE7_CAPTURE_CASE"]
    views = os.environ["PHASE7_CAPTURE_VIEWS"].split(",")
    width, height = [int(os.environ[f"PHASE7_CAPTURE_{name}"]) for name in ("WIDTH", "HEIGHT")]
    fps = int(os.environ["PHASE7_CAPTURE_FPS"])
    smoke_ticks = int(os.environ["PHASE7_CAPTURE_SMOKE_TICKS"])
    require(0 < fps <= 30 and 120 % fps == 0 and width % 2 == height % 2 == 0,
            "Recording must use an integer divisor of 120 Hz and even frame dimensions")
    require(len(set(views)) == len(views) and set(views) <= {"follow", "top", "robot", "overview"}
            and set(views) != {"overview"}, "Supply at least one moving camera")
    recorder = Recorder(OUTPUT, views, width, height, fps, package / "costmap.npz")

    async def capture(frame):
        if not smoke_ticks or frame.tick <= smoke_ticks:
            await recorder(frame)
        elif recorder.windows:
            recorder.finish()

    started = time.monotonic()
    physics = OUTPUT / "physics"
    try:
        metrics = await execute(package, experiment, case, physics, capture, frame_stride=120 // fps)
    finally:
        recorder.finish()
    recorder.write_ledger()

    trajectory = physics / metrics["native_metrics"]["trajectory_file"]
    with trajectory.open(newline="") as stream:
        physics_rows = {int(row["tick"]): row for row in csv.DictReader(stream)}
    maximum_csv_delta = 0.
    for frame in recorder.rows:
        row = physics_rows[frame["tick"]]
        keys = ("t_s", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")
        maximum_csv_delta = max(maximum_csv_delta, *(abs(frame[key] - float(row[key])) for key in keys))
        require(frame["phase"] == row["phase"], f"Capture phase does not match tick {frame['tick']}")
    require(maximum_csv_delta < 1e-12, f"Divergent native state and physics ledger: {maximum_csv_delta}")
    renders = [captured for frame in recorder.rows for captured in frame["render"].values()]
    follow = [frame["render"]["follow"] for frame in recorder.rows if "follow" in frame["render"]]
    follow_audit = None
    if len(follow) > 1:
        eyes = np.asarray([row["eye_xyz_m"] for row in follow])
        directions = np.asarray([row["target_xyz_m"] for row in follow]) - eyes
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        steps = np.linalg.norm(np.diff(eyes, axis=0), axis=1)
        angles = np.degrees(np.arccos(np.clip(np.sum(directions[1:]*directions[:-1], axis=1), -1., 1.)))
        changes = sum(right["camera_offset_index"] != left["camera_offset_index"] for left, right in zip(follow, follow[1:]))
        follow_audit = {"max_adjacent_eye_displacement_m": float(steps.max()),
                        "max_adjacent_view_angle_deg": float(angles.max()), "camera_offset_changes": changes,
                        "check": "Live PhysX obstruction rays from chassis to eye and from the previous eye to the next eye"}
        if case == "narrow_measured":
            require(changes == 0 and steps.max() < .03 and angles.max() < 2.,
                    f"Narrow-passage chase camera moved abruptly: {follow_audit}")
    stride = 120 // fps
    sampled_ticks = [row["tick"] for row in recorder.rows]
    require(sampled_ticks[:-1] == list(range(0, sampled_ticks[-1], stride)), "Source frames skipped a physics sample")
    moving_views = [mode for mode in views if mode != "overview"]
    for mode in moving_views:
        samples = (recorder.rows[0], recorder.rows[len(recorder.rows)//2], recorder.rows[-1])
        for row in samples:
            path = OUTPUT / row["render"][mode]["path"]
            with Image.open(path) as image:
                require(np.asarray(image.convert("RGB")).std() > 8., f"Blank viewport capture {path}")
    hashed_evidence = {str(path.relative_to(OUTPUT)): sha256(path) for path in sorted(physics.iterdir()) if path.is_file()}
    put_json(OUTPUT / "frame_render_sources.json", recorder.rows)
    hashed_evidence.update({filename: sha256(OUTPUT / filename) for filename in ("frames.csv", "frame_render_sources.json")})
    put_json(OUTPUT / "capture_receipt.json", {
        "case": case, "classification": "smoke excerpt" if smoke_ticks else "full recorded experiment",
        "experiment_sha256": sha256(experiment), "physics_status": metrics["status"],
        "viewport": "Isaac Sim 5.0.0 native Hydra RTX viewport LdrColor",
        "physics": "120 Hz CPU PhysX, Phase VI force-based wheel driving, exact same process as RTX",
        "views": views, "render_products": recorder.render_product,
        "capture_resolution": [width, height], "capture_fps": fps,
        "regular_stride_ticks": stride, "first_tick": sampled_ticks[0], "last_tick": sampled_ticks[-1],
        "frame_count_per_motion_view": len(sampled_ticks), "elapsed_wall_time_s": time.monotonic() - started,
        "maximum_solver_to_live_usd_base_translation_delta_m": max(row["usd_base_delta_m"] for row in recorder.rows),
        "maximum_frame_to_physics_csv_numeric_delta": maximum_csv_delta,
        "maximum_frame_to_authored_view_matrix_abs_delta": max(row["hydra_authored_view_max_abs_delta"] for row in renders),
        "discarded_stale_viewport_captures": sum(row["discarded_stale_captures"] for row in renders),
        "follow_camera": follow_audit,
        "captured_frame_method": "Hold the manual physics clock after solver USD writeback through Hydra callbacks and require the captured Hydra view matrix to match the current authored camera",
        "session_overlays": "Measured floor projection, active and superseded routes, growing Phase VII solver trace, real obstacle-hit rays and the newly occupied grid cells. Phase VI routes and trace hidden; virtual Unknown guard retained.",
        "package_sha256": metrics["stage_assets_sha256"],
        "source_hashes": hashed_evidence,
    })


run_kit_task(run, "capture")
