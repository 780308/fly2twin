"""Decode the complete Phase VIII film and trace each output frame to a solver tick."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from source import require, sha


POSE = ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")
WHEELS = ("LeftWheel", "RightWheel")


def load_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def camera_motion(frames, indices):
    eye = np.array([frames[index]["render"]["eye_xyz_m"] for index in indices])
    aim = np.array([frames[index]["render"]["target_xyz_m"] for index in indices]) - eye
    aim /= np.linalg.norm(aim, axis=1, keepdims=True)
    shift = np.linalg.norm(np.diff(eye, axis=0), axis=1)
    dot = (aim[:-1] * aim[1:]).sum(axis=1)
    angle = np.degrees(np.arccos(np.clip(dot, -1., 1.)))
    return {"maximum_translation_per_native_frame_m": float(shift.max(initial=0.)),
            "maximum_view_rotation_per_native_frame_deg": float(angle.max(initial=0.)),
            "first_native_frame": indices[0], "last_native_frame": indices[-1]}


def verify_ledger(record, receipt):
    capture = json.loads((record / "capture_receipt.json").read_text())
    motion = json.loads((record / "physics_validation.json").read_text())
    native_path = record / capture["frame_ledger_file"]
    trajectory_path = record / capture["trajectory_file"]
    rigid_path = record / motion["raw_rigid_link_poses_file"]
    for path, expected in ((native_path, capture["frame_ledger_sha256"]),
                           (trajectory_path, capture["trajectory_sha256"]),
                           (rigid_path, motion["raw_rigid_link_poses_sha256"])):
        require(sha(path) == expected, f"Changed original source {path.name}")
    with trajectory_path.open(newline="") as stream:
        trajectory = list(csv.DictReader(stream))
    rigid = load_jsonl(rigid_path)
    native = load_jsonl(native_path)
    require(len(rigid) == len(trajectory) and len(native) == capture["frame_count"], "Incomplete raw state log")
    require(all(row["tick"] == n == int(csv_row["tick"]) for n, (row, csv_row) in enumerate(zip(rigid, trajectory))),
            "Missing solver tick")
    stride = capture["frame_tick_stride"]
    physics_hz = motion["trajectory_rate_hz"]
    native_fps = capture["native_capture_fps"]
    require(Fraction(physics_hz, stride) == native_fps, "Native cadence does not match the solver")
    require([frame["tick"] for frame in native] == list(range(0, len(trajectory), stride)), "Missing native solver sample")
    shot_indices = defaultdict(list)
    blocked = defaultdict(list)
    max_pos_error, max_rotation_error, max_spin_error = 0., 0., 0.
    prior_hydra = -1
    files = set((record / "frames").glob("*.png"))
    for index, frame in enumerate(native):
        tick = frame["tick"]
        state = trajectory[tick]
        render = frame["render"]
        path = record / render["file"]
        require(path in files and path.name == f"{index:06}.png" and sha(path) == render["sha256"],
                f"Raw image missing or changed at native frame {index}")
        files.remove(path)
        require(frame["index"] == index and abs(frame["t_s"] - tick / physics_hz) < 1e-12
                and all(frame[key] == float(state[key]) for key in POSE)
                and frame["phase"] == state["phase"]
                and frame["rigid_physx_xyzw"] == rigid[tick]["links_xyzw"], f"Solver state mismatch at tick {tick}")
        for side, wheel in zip(("left", "right"), WHEELS):
            col = 0 if side == "left" else 1
            dof = float(state[f"{side}_wheel_position_rad"])
            require(frame["wheel_angle_rad"][col] == dof
                    and frame["wheel_velocity_rad_s"][col] == float(state[f"{side}_wheel_rad_s"]),
                    f"Wheel telemetry mismatch at tick {tick}")
            live = frame["wheel_angles_from_relative_link_rotation_rad"][wheel]
            max_spin_error = max(max_spin_error, abs((live - dof + np.pi) % (2 * np.pi) - np.pi))
        for link, live in frame["rigid_live_usd_xyzw"].items():
            solve = np.array(rigid[tick]["links_xyzw"][link])
            max_pos_error = max(max_pos_error, np.linalg.norm(solve[:3] - live[:3]))
            q = solve[3:] / np.linalg.norm(solve[3:])
            p = np.array(live[3:]) / np.linalg.norm(live[3:])
            delta = min(np.linalg.norm(q - p), np.linalg.norm(q + p))
            max_rotation_error = max(max_rotation_error, 4 * np.arcsin(np.clip(delta / 2, 0., 1.)))
        require(render["hydra_frame_number"] > prior_hydra, f"Hydra readback stalled at tick {tick}")
        prior_hydra = render["hydra_frame_number"]
        shot = render["shot"]
        shot_indices[shot].append(index)
        if render["room_mesh_hits_before_robot_center_m"]:
            blocked[shot].append(index)
    require(not files, "Unindexed native renders exist in the film input")
    require(max_pos_error < 3e-5 and max_rotation_error < .001 and max_spin_error < .001,
            "Native frame USD readback diverges from solver body state")
    mapping = receipt["frame_mapping"]
    expected = len(native) * Fraction(30, native_fps)
    require(len(mapping) == expected, "Output mapping count is inconsistent with the native cadence")
    for index, row in enumerate(mapping):
        source_index = (index * native_fps) // 30
        frame = native[source_index]
        render = frame["render"]
        require(row["frame"] == index and row["physx_tick"] == frame["tick"]
                and Fraction(row["pts"]) == Fraction(index, 30) and row["native_frame_index"] == source_index
                and row["native_file"] == render["file"] and row["native_sha256"] == render["sha256"]
                and row["hydra_frame_number"] == render["hydra_frame_number"], f"Incorrect output mapping at {index}")
    ledger = {"native_frames": len(native), "native_fps": native_fps, "solver_hz": physics_hz,
              "frame_mismatch_n": 0, "native_sha256_checked": len(native),
              "frames_with_environment_between_camera_and_robot": dict(blocked),
              "maximum_body_usd_translation_error_m": float(max_pos_error),
              "maximum_body_usd_rotation_error_rad": float(max_rotation_error),
              "maximum_wheel_visual_rotation_error_rad": float(max_spin_error),
              "maximum_camera_view_matrix_error": max(row["render"]["view_matrix_max_abs_delta"] for row in native),
              "unique_png_sha256": len({frame["render"]["sha256"] for frame in native}),
              "shots": {shot: {"native_video_duration_s": len(rows) / native_fps,
                               **camera_motion(native, rows)}
                        for shot, rows in shot_indices.items()}}
    return ledger, native, trajectory, mapping


def verify_timestamps(video, ffprobe, expected):
    text = subprocess.check_output([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_frames",
                                    "-show_entries", "stream=codec_name,width,height,time_base,avg_frame_rate,r_frame_rate,"
                                    "duration,sample_aspect_ratio,display_aspect_ratio:frame=best_effort_timestamp",
                                    "-of", "json", str(video)], text=True)
    parsed = json.loads(text)
    stream, = parsed["streams"]
    sar = Fraction(stream.get("sample_aspect_ratio", "1:1").replace(":", "/"))
    require(stream["codec_name"] == "h264" and (stream["width"], stream["height"]) == (1920, 1080)
            and stream["r_frame_rate"] == "30/1" and stream["avg_frame_rate"] == "30/1"
            and sar * Fraction(stream["width"], stream["height"]) == Fraction(16, 9), "MP4 codec/size/frame rate/aspect mismatch")
    timebase = Fraction(stream["time_base"])
    require(len(parsed["frames"]) == expected and all(int(frame["best_effort_timestamp"]) * timebase == Fraction(i, 30)
                for i, frame in enumerate(parsed["frames"])), "Missing frames or unexpected presentation timestamps")
    seconds = Fraction(expected, 30)
    require(45 <= seconds <= 90 and abs(float(stream["duration"]) - float(seconds)) < 1e-5,
            "MP4 duration outside requirements")
    return {**stream, "frames_with_exact_expected_presentation_time": expected, "duration_s_from_pts": float(seconds)}


def decode_and_compare(record, video, mapping, ffmpeg):
    # Downsample the top 900 rows so the complete comparison stays inexpensive.
    # The RGB tolerance absorbs H.264 color shifts and the small authored caption.
    dims = (160, 75)
    read_size = dims[0] * dims[1] * 3
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-xerror", "-threads", "4", "-i", str(video), "-map", "0:v:0",
           "-filter_threads", "2", "-vf", "crop=1920:900:0:0,scale=160:75:flags=area", "-c:v", "rawvideo",
           "-pix_fmt", "rgb24", "-threads", "1", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    errors = []
    current = None
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            for row in mapping:
                index = row["frame"]
                image = proc.stdout.read(read_size)
                require(len(image) == read_size, f"Complete decode failed at MP4 frame {index}")
                decoded = np.frombuffer(image, dtype=np.uint8).reshape(dims[1], dims[0], 3).astype(np.int16)
                if current != row["native_file"]:
                    current = row["native_file"]
                    with Image.open(record / current) as native:
                        require(native.size == (1920, 1080) and native.format == "PNG", f"Invalid native capture {current}")
                        reference = np.asarray(native.convert("RGB").crop((0, 0, 1920, 900)).resize(dims, Image.Resampling.BOX),
                                               dtype=np.int16)
                    require(reference.std() > 8., f"Blank native frame {current}")
                errors.append(float(abs(decoded - reference).mean()))
            require(not proc.stdout.read(1), "Extra frames in MP4 stream")
            require(proc.wait() == 0, "FFmpeg full decode failed")
        finally:
            if proc.poll() is None:
                proc.kill()
    worst = int(np.argmax(errors))
    require(errors[worst] < 8, f"Frame {worst} differs from the native recording: {errors[worst]:.3f} RGB8 MAE")
    return {"fully_decoded_frames_checked_against_native": len(errors), "max_rgb8_mae": errors[worst],
            "median_rgb8_mae": float(np.median(errors)), "worst_frame": worst}


def extract_samples(video, output, native, trajectory, mapping, ledger, decode, ffmpeg):
    fps = ledger["native_fps"]
    indices = {0, len(mapping) - 1, decode["worst_frame"]}
    for shot in ledger["shots"].values():
        lo, hi = shot["first_native_frame"], shot["last_native_frame"]
        indices.update(round((lo + fraction * (hi - lo)) * 30 / fps) for fraction in (.15, .5, .85))
    peak_drive = max(trajectory, key=lambda row: float(row["forward_m_s"]))
    peak_turn = max(trajectory, key=lambda row: abs(float(row["wz_rad_s"])))
    first_drive = next(row for row in trajectory if row["phase"] == "drive")
    first_stop = next(row for row in trajectory if row["phase"] == "brake")
    for state in (peak_drive, peak_turn, first_drive, first_stop):
        indices.add(round(30 * float(state["t_s"])))
    for occluded in ledger["frames_with_environment_between_camera_and_robot"].values():
        indices.add(round(occluded[len(occluded) // 2] * 30 / fps))
    indices = sorted(i for i in indices if 0 <= i < len(mapping))
    select = "+".join(f"eq(n\\,{index})" for index in indices)
    subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-threads", "4", "-i", str(video), "-vf",
                    f"select={select}", "-fps_mode", "passthrough", "-start_number", "0", str(output / "sample_%02d.png")],
                   check=True)
    sheet = Image.new("RGB", (1440, ((len(indices) + 2) // 3) * 293), "#12181c")
    rows = []
    surface = ImageDraw.Draw(sheet)
    for pos, index in enumerate(indices):
        row = mapping[index]
        frame = native[row["native_frame_index"]]
        image = output / f"sample_{pos:02d}.png"
        x, y = pos % 3 * 480, pos // 3 * 293
        with Image.open(image) as png:
            sheet.paste(png.convert("RGB").resize((480, 270)), (x, y))
        surface.text((x + 6, y + 273), f"{index / 30:06.2f}s  {row['shot']}  {frame['phase']}  tick {frame['tick']}",
                     fill="white")
        rows.append({"decoded_file": image.name, "frame_no": index, "output_pts": row["pts"],
                     "native_file": row["native_file"], "physx_tick": frame["tick"], "phase": frame["phase"],
                     "shot": row["shot"], "decoded_sha256": sha(image)})
    sheet.save(output / "contact_sheet.webp", quality=94)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("delivery", type=Path)
    parser.add_argument("new_audit", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()
    receipt_file = args.delivery / "video_receipt.json"
    receipt = json.loads(receipt_file.read_text())
    video = args.delivery / "robot_patrol_real_scene_final.mp4"
    fingerprint = sha(video)
    require(fingerprint == receipt["video_sha256"], "Video has changed since encoding")
    args.new_audit.mkdir()
    ledger, native, trajectory, mapping = verify_ledger(args.record, receipt)
    stream = verify_timestamps(video, args.ffprobe, len(mapping))
    decode = decode_and_compare(args.record, video, mapping, args.ffmpeg)
    samples = extract_samples(video, args.new_audit, native, trajectory, mapping, ledger, decode, args.ffmpeg)
    report = {"video_sha256": fingerprint, "producer_receipt_sha256": sha(receipt_file), "media_stream": stream,
              "ledger_readback": ledger, "complete_decode": decode, "samples_for_visual_review": samples}
    with (args.new_audit / "independent_media.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
