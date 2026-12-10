"""Encode, fully decode and index every final MP4 frame against its live PhysX tick."""
import argparse
import csv
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

from PIL import Image, ImageChops, ImageDraw, ImageStat

VIDEO = "robot_patrol_real_scene_final.mp4"
POSE = ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")
SHOTS = {
    "room": "TUM Freiburg1 Room   RGB-D 室内重建",
    "departure": "TurtleBot3 Burger   轮关节驱动",
    "follow": "局部巡航   Isaac Sim 5.0 / PhysX 120 Hz",
    "turn": "沿实测可行驶区域转弯",
    "park": "返回起点   平稳停车",
}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def ass_time(frame, fps):
    cs = round(frame * 100 / fps)
    return f"{cs // 360000}:{cs // 6000 % 60:02}:{cs // 100 % 60:02}.{cs % 100:02}"


def captions(frames, fps, output, width, height):
    target = output / "captions.ass"
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,Noto Sans CJK SC,38,&H00FFFFFF,&H00FFFFFF,&H30202624,&H80202624,0,0,0,0,100,100,0,0,1,3,1,7,60,65,50,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    cues = []
    for i, frame in enumerate(frames):
        if frame["render"]["shot_cut"]:
            cue = SHOTS.get(frame["render"]["shot"])
            stop = min(len(frames), i + int(3.6 * fps))
            if cue and stop - i >= fps:
                cues.append(f"Dialogue: 0,{ass_time(i, fps)},{ass_time(stop, fps)},Caption,,0,0,0,,{cue}\n")
    target.write_text(header + "".join(cues))
    return target


def audit_rows(record, capture, metrics):
    with (record / capture["frame_ledger_file"]).open() as stream:
        native = [json.loads(line) for line in stream]
    with (record / metrics["native_metrics"]["trajectory_file"]).open(newline="") as stream:
        trajectory = list(csv.DictReader(stream))
    with (record / metrics["raw_rigid_link_poses_file"]).open() as stream:
        links = [json.loads(line) for line in stream]
    require(len(trajectory) == len(links) == metrics["native_metrics"]["samples_n"], "Solver evidence missing samples")
    require(all(int(row["tick"]) == pos == rigid["tick"] for pos, (row, rigid) in enumerate(zip(trajectory, links))),
            "Solver pose ticks are not consecutive")
    require(len(native) == capture["frame_count"] == len(list((record / "frames").glob("*.png"))),
            "Native ledger, recorded file count or capture receipt disagree")
    require(capture["native_capture_fps"] == 30 and capture["capture_resolution"] == [1920, 1080],
            "This delivery expects actual 1920x1080 native frames at 30 Hz")
    require(metrics["status"] == "PASS", "PhysX run has not passed")
    mapped = []
    for index, frame in enumerate(native):
        tick = frame["tick"]
        solved, rigid = trajectory[tick], links[tick]
        render = frame["render"]
        image = record / render["file"]
        require(frame["index"] == index and tick == index * 4 and
                math.isclose(frame["t_s"], index / 30, rel_tol=0., abs_tol=1e-12),
                f"Cadence did not preserve the live state of frame {index}")
        require(image.name == f"{index:06}.png" and render["sha256"] == digest(image),
                f"Native image is missing or changed: {image}")
        require(frame["phase"] == solved["phase"] and
                all(frame[key] == float(solved[key]) for key in POSE) and
                frame["rigid_physx_xyzw"] == rigid["links_xyzw"],
                f"Frame {index} diverged from solver pose")
        require(frame["wheel_angle_rad"] == [float(solved[f"{side}_wheel_position_rad"]) for side in ("left", "right")] and
                frame["wheel_velocity_rad_s"] == [float(solved[f"{side}_wheel_rad_s"]) for side in ("left", "right")],
                f"Frame {index} diverged from solver wheel state")
        mapped.append({"frame": index, "pts": f"{index}/30", "t_s": index / 30, "physx_tick": tick, "phase": frame["phase"],
                       "shot": render["shot"], "native_frame_index": index, "native_file": render["file"],
                       "native_sha256": render["sha256"], "hydra_frame_number": render["hydra_frame_number"]})
    return native, mapped


def run(cmd, cwd=None):
    return subprocess.check_output(cmd, cwd=cwd, text=True)


def media_readback(ffmpeg, ffprobe, path, frames_n):
    result = json.loads(run([ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
                             "-show_streams", "-show_format", "-of", "json", str(path)]))
    stream, = result["streams"]
    require(stream["codec_name"] == "h264" and stream["pix_fmt"] == "yuv420p" and
            [stream["width"], stream["height"]] == [1920, 1080] and
            stream["r_frame_rate"] == stream["avg_frame_rate"] == "30/1" and
            int(stream["nb_read_frames"]) == frames_n, f"MP4 stream diverged from source: {stream}")
    require(abs(float(stream["duration"]) - frames_n / 30) < 1e-5, "Output duration diverged from timeline")
    timestamps = json.loads(run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_frames",
                                 "-show_entries", "frame=best_effort_timestamp", "-of", "json", str(path)]))
    timebase = Fraction(stream["time_base"])
    actual_pts = [int(frame["best_effort_timestamp"]) for frame in timestamps["frames"]]
    require(len(actual_pts) == frames_n and all(pts * timebase == Fraction(index, 30)
            for index, pts in enumerate(actual_pts)), "Decoded presentation timestamps are not consecutive at 30 fps")
    subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-xerror", "-i", str(path),
                    "-map", "0:v:0", "-f", "null", "-"], check=True)
    return stream, actual_pts


def samples(ffmpeg, video, raw, native, output):
    indices = {0, len(native) - 1}
    shot_starts = [frame["index"] for frame in native if frame["render"]["shot_cut"]]
    for first, end in zip(shot_starts, [*shot_starts[1:], len(native)]):
        indices.add((first + end) // 2)
    indices = sorted(indices)
    review = output / "review"
    review.mkdir()
    select = "+".join(f"eq(n\\,{i})" for i in indices)
    subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-i", str(video),
                    "-vf", f"select={select}", "-fps_mode", "passthrough", "-start_number", "0",
                    str(review / "decoded_%02d.png")], check=True)
    sheet = Image.new("RGB", (960, ((len(indices) + 1) // 2) * 292), "#11191c")
    label = ImageDraw.Draw(sheet)
    results = []
    for pos, index in enumerate(indices):
        entry = native[index]
        path = review / f"decoded_{pos:02d}.png"
        with Image.open(path) as decoded, Image.open(raw / entry["render"]["file"]) as source:
            rgb = decoded.convert("RGB")
            a = rgb.crop((0, 130, 1920, 1080))
            b = source.convert("RGB").crop((0, 130, 1920, 1080))
            difference = sum(ImageStat.Stat(ImageChops.difference(a, b)).mean) / 3
            require(difference < 8., f"Decoded frame {index} diverges from native source: RGB MAE {difference}")
            x, y = 480 * (pos % 2), 292 * (pos // 2)
            sheet.paste(rgb.resize((480, 270), Image.Resampling.LANCZOS), (x, y))
            label.text((x + 8, y + 274), f"{index / 30:.2f}s | {entry['render']['shot']} | PhysX tick {entry['tick']}", "#e1ebed")
        results.append({"frame": index, "file": str(path.relative_to(output)), "sha256": digest(path),
                        "rgb_mean_abs_error_below_captions": difference})
    sheet.save(output / "main_review.webp", lossless=True)
    return results


def encode(record, output, ffmpeg, ffprobe):
    record, output = record.resolve(), output.resolve()
    capture, metrics = load(record / "capture_receipt.json"), load(record / "physics_validation.json")
    require(digest(record / capture["frame_ledger_file"]) == capture["frame_ledger_sha256"] and
            digest(record / "physics_validation.json") == capture["physics_validation_sha256"] and
            digest(record / capture["trajectory_file"]) == capture["trajectory_sha256"] and
            digest(record / metrics["raw_rigid_link_poses_file"]) == metrics["raw_rigid_link_poses_sha256"],
            "Source receipts and files changed")
    native, frame_mapping = audit_rows(record, capture, metrics)
    require(45 <= len(native) / 30 <= 90, f"Duration outside 45–90 s: {len(native) / 30:.3f} seconds")
    require(capture["room_mesh_blocks_robot_center_frames"] == 0,
            f"Room geometry occludes the robot center in {capture['room_mesh_blocks_robot_center_frames']} source frames")
    output.mkdir()
    caption = captions(native, 30, output, 1920, 1080)
    video = output / VIDEO
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "warning", "-framerate", "30", "-start_number", "0",
           "-i", str(record / "frames" / "%06d.png"), "-vf",
           f"ass={caption.name},scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
           "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-threads", "8", str(video)]
    subprocess.run(cmd, cwd=output, check=True)
    stream, actual_pts = media_readback(ffmpeg, ffprobe, video, len(native))
    for row, actual in zip(frame_mapping, actual_pts):
        row["mp4_presentation_timestamp"] = actual
    visuals = samples(ffmpeg, video, record, native, output)
    write(output / "video_receipt.json", {
        "video": VIDEO, "video_sha256": digest(video),
        "codec": stream["codec_name"], "pixel_format": stream["pix_fmt"], "resolution": [1920, 1080],
        "output_fps": 30, "native_capture_fps": 30, "solver_hz": 120, "duration_s": len(native) / 30,
        "decoded_frames": int(stream["nb_read_frames"]), "mp4_stream_time_base": stream["time_base"],
        "full_decode_with_xerror": "PASS",
        "renderer": capture["renderer"], "output_frame_method": "One native frame per output frame, synchronized to every fourth solver tick",
        "caption_file": caption.name, "caption_sha256": digest(caption),
        "capture_directory_relative": os.path.relpath(record, output),
        "source_receipts_sha256": {name: digest(record / name) for name in ("capture_receipt.json", "physics_validation.json",
                                                                           capture["frame_ledger_file"], capture["trajectory_file"])},
        "decoded_visual_samples": visuals, "frame_mapping": frame_mapping,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()
    encode(args.record, args.output, args.ffmpeg, args.ffprobe)
