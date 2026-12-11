"""Encode and verify three deliveries from one native PhysX capture ledger."""
import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/phase8/film"))
from encode import audit_rows, captions, digest, load, media_readback, require, samples, write
import encode as phase8

MAIN = "kings_hall_long_range_robot_patrol.mp4"
TOP = "top_down_long_route.mp4"
TECHNICAL = "technical_route_overlay.mp4"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

phase8.SHOTS = {"overview": "King's Hall ｜ 12.50 m 规划路线",
                "follow": "TurtleBot3 Burger ｜ Isaac Sim / CPU PhysX",
                "follow_wide": "轮关节驱动 ｜ 沿保守通行区巡航",
                "arrival": "完成巡航 ｜ 绿色为实时求解轨迹"}


def encoder_args(ffmpeg):
    return [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]


def delivery_args():
    return ["-c:v", "libx264", "-preset", "fast", "-crf", "17",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-colorspace", "bt709", "-threads", "6"]


def labeled_square(canvas, xy, fill, label, font):
    x, y = xy
    canvas.rectangle((x, y + 4, x + 12, y + 16), fill=fill)
    canvas.text((x + 20, y), label, font=font, fill="#e6f0f1")


class PatrolMap:
    def __init__(self, market, points):
        self.width, self.height = 1920, 1080
        self.font = ImageFont.truetype(FONT, 28)
        self.small = ImageFont.truetype(FONT, 20)
        self.large = ImageFont.truetype(FONT, 39)
        self.layout = Image.new("RGB", (self.width, self.height), "#142327")
        box = ImageDraw.Draw(self.layout)
        box.text((70, 46), "King's Hall / actual PhysX route", font=self.large, fill="#f3f6ef")
        with np.load(market) as grid:
            state = grid["state_2d"].T[::-1]
            origin = grid["grid_origin_m"][:2]
            cell = float(grid["resolution_m"])
            center = grid["center_allowed"].T[::-1]
        scale = min(1100 / state.shape[1], 875 / state.shape[0])
        ncols, nrows = round(state.shape[1] * scale), round(state.shape[0] * scale)
        rgb = np.asarray([[104, 110, 117], [222, 232, 222], [66, 56, 54]], dtype="u1")[state + 1]
        rgb[center] = [137, 178, 165]
        self.offset = np.array([70, 134])
        self.factor = scale / cell
        self.origin = origin
        self.top = origin[1] + cell * state.shape[0]
        self.layout.paste(Image.fromarray(rgb).resize((ncols, nrows), Image.Resampling.NEAREST), tuple(self.offset))
        colors = [("#687075", "Unknown"), ("#dedede", "Observed free"),
                  ("#423836", "Occupied"), ("#89b2a5", "Safe robot centers"),
                  ("#ec9d55", "Planned route"), ("#147c52", "Actual route")]
        x = 1200
        box.text((x, 122), "Map legend", font=self.font, fill="#f3f6ef")
        for index, (color, label) in enumerate(colors):
            labeled_square(box, (x, 171 + 39 * index), color, label, self.small)
        path = self.pixels(points)
        box.line([tuple(p) for p in path], fill="#ec9d55", width=6)
        for px, py in path:
            box.ellipse((px - 2, py - 2, px + 2, py + 2), fill="#99551d")
        box.text((x, 445), "120 Hz CPU PhysX • 30 fps delivery", font=self.small, fill="#dfe9e4")
        box.text((x, 480), "Continuous run / all path points in measured meters", font=self.small, fill="#dfe9e4")
        x0, y0 = 100, 1033
        x1 = x0 + self.factor * 2
        box.line(((x0, y0), (x1, y0)), fill="#dfe9e4", width=3)
        box.text((round(x1) + 12, y0 - 12), "2 m", font=self.small, fill="#dfe9e4")

    def pixels(self, xy):
        return np.column_stack((xy[:, 0] - self.origin[0], self.top - xy[:, 1])) * self.factor + self.offset

    def frame(self, points, valid_path, solver, progress):
        canvas = self.layout.copy()
        draw = ImageDraw.Draw(canvas)
        line = [tuple(p) for p in points]
        if len(line) >= 2:
            draw.line(line, fill="#147c52", width=6)
        px, py = line[-1]
        draw.ellipse((px - 8, py - 8, px + 8, py + 8), fill="#007a56", outline="#ffffff", width=2)
        yaw = float(solver["yaw_rad"])
        draw.line([(px, py), (px + 20 * np.cos(yaw), py - 20 * np.sin(yaw))], fill="#ffffff", width=3)
        x = 1200
        stats = (f"Time    {float(solver['t_s']):6.2f} s", f"PhysX tick    {solver['tick']}",
                 f"Distance    {progress:5.2f} m", f"Speed    {float(solver['speed_m_s']):.3f} m/s",
                 f"Swept clearance    {float(solver['map_swept_clearance_m']):.3f} m",
                 f"Ground normal force    {float(solver['floor_force_N']):.2f} N",
                 f"Positive collisions    {valid_path}", f"Phase    {solver['phase']}")
        for row, item in enumerate(stats):
            draw.text((x, 550 + row * 48), item, font=self.font, fill="#f3f6ef")
        return canvas


def encode_top(ffmpeg, output, map_file, points, rows, native):
    plot = PatrolMap(map_file, points)
    out = output / TOP
    xy = np.array([[float(row["x_m"]), float(row["y_m"])] for row in rows])
    pix = plot.pixels(xy)
    path = np.r_[0., np.linalg.norm(np.diff(xy, axis=0), axis=1).cumsum()]
    collisions = np.cumsum([bool(row["collision_paths"]) for row in rows])
    cmd = [*encoder_args(ffmpeg), "-f", "rawvideo", "-pix_fmt", "rgb24", "-video_size", "1920x1080",
           "-framerate", "30", "-i", "pipe:0",
           "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
           *delivery_args(), str(out)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for frame in native:
            tick = frame["tick"]
            # Decimate only the line display. Every frame tracks the exact
            # sampled solver position, including the newest point.
            polyline = np.vstack((pix[:tick:8], pix[tick]))
            image = plot.frame(polyline, collisions[tick], rows[tick], path[tick])
            proc.stdin.write(image.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Top-down video encoding failed")
    return out


def compose(ffmpeg, output, record, top):
    out = output / TECHNICAL
    native_seq = record / "frames" / "%06d.png"
    filtergraph = ("[0:v]scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p[real];"
                   "[1:v]scale=720:406[map];[real][map]overlay=W-w-36:H-h-35:shortest=1")
    subprocess.run([*encoder_args(ffmpeg), "-framerate", "30", "-i", str(native_seq),
                    "-i", str(top), "-filter_complex", filtergraph, *delivery_args(), str(out)], check=True)
    return out


def encode(args):
    record, output = args.record.resolve(), args.output.resolve()
    ffmpeg, ffprobe = str(args.ffmpeg.resolve()), str(args.ffprobe.resolve())
    capture = load(record / "capture_receipt.json")
    metrics = load(record / "physics_validation.json")
    identities = {capture["frame_ledger_file"]: capture["frame_ledger_sha256"],
                  "physics_validation.json": capture["physics_validation_sha256"],
                  capture["trajectory_file"]: capture["trajectory_sha256"],
                  metrics["raw_rigid_link_poses_file"]: metrics["raw_rigid_link_poses_sha256"]}
    require(all(digest(record / name) == expected for name, expected in identities.items()),
            "Source evidence SHA changed")
    native, mapping = audit_rows(record, capture, metrics)
    require(60 <= len(native) / 30 <= 120, "Native film is outside the requested 60–120 second window")
    if args.repeat:
        prior = load(args.repeat / "physics_validation.json")
        require(prior["native_metrics"]["trajectory_sha256"] == capture["trajectory_sha256"],
                "Formal repeat and native recording disagree on the trajectory")
    with (record / capture["trajectory_file"]).open() as handle:
        rows = list(csv.DictReader(handle))
    output.mkdir()
    cap = captions(native, 30, output, 1920, 1080)
    video = output / MAIN
    filt = f"ass={cap.name},scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p"
    subprocess.run([*encoder_args(ffmpeg), "-framerate", "30", "-i", str(record / "frames" / "%06d.png"),
                    "-vf", filt, *delivery_args(), str(video)], cwd=output, check=True)
    top = encode_top(ffmpeg, output, args.map, np.asarray(metrics["planned_waypoints_xy_m"]), rows, native)
    technical = compose(ffmpeg, output, record, top)
    videos = {}
    for path, method in ((video, "Native Hydra RGB from the live simulation"),
                         (top, "Map and actual trajectory read directly from solver CSV"),
                         (technical, "Native RGB with a map and solver-telemetry inset")):
        stream, pts = media_readback(ffmpeg, ffprobe, path, len(native))
        videos[path.name] = {"sha256": digest(path), "fps": 30, "codec": stream["codec_name"],
                             "resolution_px": [1920, 1080], "decoded_frames": len(pts),
                             "full_decode_with_xerror": "PASS", "time_base": stream["time_base"],
                             "method": method}
        for row, value in zip(mapping, pts):
            row.setdefault("mp4_presentation_timestamps", {})[path.name] = value
    previews = samples(ffmpeg, video, record, native, output)
    blocked = [frame["index"] for frame in native if frame["render"]["room_mesh_hits_before_robot_center_m"]]
    outside = [frame["index"] for frame in native if max(abs(x) for x in frame["render"]["robot_center_ndc"]) > 1.]
    shutil.copyfile(record / capture["trajectory_file"], output / "trajectory.csv")
    shutil.copyfile(record / "physics_validation.json", output / "physics_validation.json")
    write(output / "video_receipt.json", {
        "scene": "King's Hall, Skokloster Castle", "recorded_native_renderer": capture["renderer"],
        "native_fps": 30, "solver_hz": 120, "duration_s": len(native) / 30, "frame_count": len(native),
        "frame_method": "Each MP4 frame corresponds to one native Hydra viewport image and the associated 120 Hz solver state.",
        "native_recording_path": str(record), "source_sha256": identities, "videos": videos,
        "room_occludes_robot_center_indices": blocked, "robot_center_outside_screen_indices": outside,
        "max_camera_matrix_delta": capture["max_camera_matrix_delta"],
        "max_frame_to_solver_pose_delta": capture["max_frame_to_solver_pose_delta"],
        "review_samples": previews, "frame_mapping": mapping})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("record", "map", "output"):
        p.add_argument(name, type=Path)
    for name in ("ffmpeg", "ffprobe"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--repeat", type=Path)
    encode(p.parse_args())
