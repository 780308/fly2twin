"""Read back the native solver and media evidence, then archive small P1 receipts."""
import argparse
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

POSE = ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")
FORMAL = ("002", "003", "004")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(file):
    return json.loads(file.read_text())


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def stream_probe(ffprobe, file):
    result = subprocess.run([str(ffprobe), "-v", "error", "-select_streams", "v:0", "-show_streams",
                             "-of", "json", str(file)], check=True, capture_output=True, text=True)
    data = json.loads(result.stdout)
    stream, = data["streams"]
    return stream


def validate_media(args):
    native, media = args.native, args.media
    capture = load(native / "capture_receipt.json")
    physics = load(native / "physics_validation.json")
    video = load(media / "video_receipt.json")
    require(physics["status"] == "PASS", "Recorded native physics did not pass")
    require(sha(native / "physics_validation.json") == capture["physics_validation_sha256"], "Native physics receipt changed")
    require(video["max_frame_to_solver_pose_delta"] == 0., "Native frame solver readback did not pass")
    require(video["max_camera_matrix_delta"] <= 1e-5, "Native Hydra view matrix threshold exceeded")
    n = int(video["frame_count"])
    duration = Fraction(n, 30)
    require(n == capture["frame_count"] and 60 <= duration <= 120, "Unexpected official capture duration")
    trajectory = native / capture["trajectory_file"]
    ledger = native / capture["frame_ledger_file"]
    recorded_sha = sha(trajectory)
    require(recorded_sha == capture["trajectory_sha256"] == sha(media / "trajectory.csv"),
            "Delivered and recorded trajectory streams disagree")
    require(sha(ledger) == capture["frame_ledger_sha256"], "Native frame ledger changed")
    require(sha(media / "physics_validation.json") == capture["physics_validation_sha256"],
            "Delivered and recorded physics receipts disagree")
    formal = {}
    for number in FORMAL:
        folder = native.parent / f"nav_castle_physx_formal_{number}"
        report = load(folder / "physics_validation.json")
        metrics = report["native_metrics"]
        require(report["status"] == "PASS" and metrics["trajectory_sha256"] == recorded_sha
                and sha(folder / metrics["trajectory_file"]) == recorded_sha,
                f"Formal repeat {number} diverges from the recorded source")
        formal[folder.name] = sha(folder / "physics_validation.json")

    with trajectory.open() as stream:
        rows = list(csv.DictReader(stream))
    with ledger.open() as stream:
        frames = [json.loads(line) for line in stream]
    pairs = video["frame_mapping"]
    require(len(frames) == len(pairs) == n, "Video and original ledger lengths differ")
    occluded, outside, stale = [], [], 0
    for i, (frame, pair) in enumerate(zip(frames, pairs)):
        tick = i * 4
        state = rows[tick]
        require(frame["index"] == pair["frame"] == pair["native_frame_index"] == i, f"Frame index mismatch at {i}")
        require(frame["tick"] == pair["physx_tick"] == int(state["tick"]) == tick, f"Solver tick mismatch at {i}")
        require(abs(frame["t_s"] - i / 30) < 1e-12 and frame["phase"] == pair["phase"] == state["phase"]
                and all(frame[key] == float(state[key]) for key in POSE), f"Pose, phase or time mismatch at {i}")
        render = frame["render"]
        require(render["view_matrix_max_abs_delta"] <= 1e-5 and
                render["file"] == pair["native_file"] and render["sha256"] == pair["native_sha256"],
                f"Render identity mismatch at {i}")
        if render["room_mesh_hits_before_robot_center_m"]:
            occluded.append(i)
        if max(abs(coordinate) for coordinate in render["robot_center_ndc"]) > 1.:
            outside.append(i)
        stale += render["discarded_stale_captures"]
    for name, data in video["videos"].items():
        file = media / name
        require(data["full_decode_with_xerror"] == "PASS" and sha(file) == data["sha256"],
                f"Failed full decode or digest mismatch: {name}")
        info = stream_probe(args.ffprobe, file)
        time_base = Fraction(info["time_base"])
        require(info["codec_name"] == "h264" and (info["width"], info["height"]) == (1920, 1080)
                and info["avg_frame_rate"] == info["r_frame_rate"] == "30/1"
                and int(info["nb_frames"]) == n == data["decoded_frames"],
                f"Unexpected video stream metadata: {name}")
        require(all(pair["mp4_presentation_timestamps"][name] * time_base == Fraction(i, 30)
                    for i, pair in enumerate(pairs)), f"Presentation timestamp map diverges: {name}")
    require(occluded == video["room_occludes_robot_center_indices"] and outside == video["robot_center_outside_screen_indices"],
            "Visible geometry audit diverges from the source receipt")
    return {
        "status": "PASS", "scene": video["scene"], "recorder": video["recorded_native_renderer"],
        "capture_resolution": [1920, 1080], "capture_fps": 30, "solver_hz": 120, "duration_s": float(duration),
        "native_frame_count": n, "solver_tick_range": [0, pairs[-1]["physx_tick"]], "solver_state_count": len(rows),
        "capture_receipt_sha256": sha(native / "capture_receipt.json"), "video_receipt_sha256": sha(media / "video_receipt.json"),
        "source_trajectory_sha256": recorded_sha, "native_frame_ledger_sha256": capture["frame_ledger_sha256"],
        "capture_run": str(native), "media_run": str(media), "videos": video["videos"],
        "formal_receipts_with_identical_trajectory": formal,
        "camera_matrix_max_abs_delta": video["max_camera_matrix_delta"], "solver_pose_max_abs_delta": 0.,
        "stale_capture_attempts_discarded": stale,
        "frames_with_robot_center_occluded_n": len(occluded), "frames_with_robot_center_outside_n": len(outside),
        "first_and_last_frame_to_solver": [pairs[0], pairs[-1]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "media", "archive"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--ffprobe", type=Path, required=True)
    args = parser.parse_args()
    result = validate_media(args)
    args.archive.mkdir(exist_ok=True)
    summary = args.archive / "video_receipt.json"
    if summary.exists():
        require(load(summary) == result, "Destination has an archive for another run")
    with TemporaryDirectory(prefix=".archive_media_", dir=args.archive) as staging:
        manifest = Path(staging)
        copied = {
            "capture_receipt.json": args.native / "capture_receipt.json",
            "kings_hall_physx_record_005.json": args.native / "physics_validation.json",
            "kings_hall_video_readback.webp": args.media / "main_review.webp",
        }
        for name, source in copied.items():
            shutil.copyfile(source, manifest / name)
        (manifest / summary.name).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        for name in (*copied, summary.name):
            (manifest / name).replace(args.archive / name)


if __name__ == "__main__":
    main()
