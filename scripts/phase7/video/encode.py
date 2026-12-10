#!/usr/bin/env python3
"""Encode the live viewport frames and preserve the exact editorial-to-physics mapping."""
import argparse
from bisect import bisect_right
import csv
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


FPS = 30
WIDTH, HEIGHT = 1920, 1080
LABELS = {
    "closed_loop": "A · 正常闭环巡航",
    "narrow_measured": "B · 实测双侧通道与转弯",
    "dynamic_obstacle": "C · 障碍检测、制动与重规划",
    "control_no_obstacle": "C 对照 · 同路线无障碍",
}
VIEW_LABELS = {"follow": "第三人称", "top": "俯视", "robot": "车载前视", "overview": "全局"}
EVENT_NAMES = {
    "obstacle_activated": ("障碍在运行中出现", "橙色箱体于此时加入物理场景"),
    "first_detection": ("射线检测 → 制动", "目标轮速即刻设为零"),
    "stopped_replan": ("确认停车 → 地图更新、重规划", "箱体周围的格边标记新占据；青绿色线为更新路线"),
    "resumed_forward_drive": ("沿新路线恢复前进", "延续同一次仿真运行"),
    "final_stop": ("到达目标停车", "轨迹来自当次 PhysX 状态回读"),
}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(path.read_text())


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


class Source:
    def __init__(self, directory, case):
        self.directory = directory.resolve()
        self.receipt_file = self.directory / "capture_receipt.json"
        self.ledger_file = self.directory / "frame_render_sources.json"
        self.receipt = load(self.receipt_file)
        if (self.receipt["case"], self.receipt["classification"], self.receipt["physics_status"]) != (
            case, "full recorded experiment", "PASS"
        ):
            raise ValueError(f"Expected a full, passing {case} recording at {directory}")
        if self.receipt.get("maximum_frame_to_authored_view_matrix_abs_delta", float("inf")) > 1e-5:
            raise ValueError(f"Missing per-frame Hydra camera verification at {directory}")
        if case == "narrow_measured" and self.receipt.get("follow_camera", {}).get("camera_offset_changes") != 0:
            raise ValueError(f"Expected the fixed-offset narrow-passage camera at {directory}")
        self.case = case
        self.frames = load(self.ledger_file)
        self.ticks = [row["tick"] for row in self.frames]
        self.end = self.ticks[-1] + self.receipt["regular_stride_ticks"]
        if not self.frames or self.ticks != sorted(set(self.ticks)):
            raise ValueError(f"Bad frame timeline in {self.ledger_file}")
        for name, digest in self.receipt["source_hashes"].items():
            if sha(self.directory / name) != digest:
                raise ValueError(f"Capture evidence changed: {self.directory / name}")
        self.metrics = load(self.directory / "physics" / "metrics.json")
        self.events = {event["event"]: event for event in load(self.directory / "physics" / "events.json")["events"]}

    def at(self, tick):
        return self.frames[max(0, bisect_right(self.ticks, tick) - 1)]


@dataclass(frozen=True)
class Clip:
    source: Source
    view: str
    start_tick: int = 0
    end_tick: int | None = None
    playback_speed: Fraction = Fraction(1)
    hold_seconds: int = 0
    recap: bool = False

    @property
    def stop(self):
        return self.source.end if self.end_tick is None else self.end_tick

    @property
    def duration_frames(self):
        if self.hold_seconds:
            return self.hold_seconds * FPS
        duration = Fraction((self.stop - self.start_tick) * FPS, 120) / self.playback_speed
        return round(duration)

    def frame_at(self, index):
        tick = self.start_tick if self.hold_seconds else self.start_tick + index * 4 * self.playback_speed
        return self.source.at(tick)


def ass_time(frame):
    # ASS supports centiseconds. Put the boundary at or before the intended
    # output PTS, and strictly after the preceding 30 fps frame.
    centis = frame * 100 // FPS
    return f"{centis // 360000}:{centis // 6000 % 60:02}:{centis // 100 % 60:02}.{centis % 100:02}"


ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Title,Noto Sans CJK SC,72,&H00FFFFFF,&H00FFFFFF,&H16222A31,&H10222A31,-1,0,0,0,100,100,0,0,3,15,0,7,64,50,58,1
Style: Lead,Noto Sans CJK SC,36,&H00FFFFFF,&H00FFFFFF,&H15222A31,&H10222A31,0,0,0,0,100,100,0,0,3,10,0,7,64,50,58,1
Style: Header,Noto Sans CJK SC,39,&H00FFFFFF,&H00FFFFFF,&H2420272C,&H1020272C,-1,0,0,0,100,100,0,0,3,10,0,7,51,44,43,1
Style: Note,Noto Sans CJK SC,28,&H00FFFFFF,&H00FFFFFF,&H2420272C,&H1020272C,0,0,0,0,100,100,0,0,3,8,0,7,51,44,43,1
Style: Clock,Noto Sans CJK SC,28,&H00FFFFFF,&H00FFFFFF,&H2420272C,&H1020272C,0,0,0,0,100,100,0,0,3,9,0,9,52,50,43,1
Style: Event,Noto Sans CJK SC,39,&H00FFFFFF,&H00FFFFFF,&H2420272C,&H1020272C,-1,0,0,0,100,100,0,0,3,10,0,1,51,44,43,1
Style: Legend,Noto Sans CJK SC,26,&H00FFFFFF,&H00FFFFFF,&H2420272C,&H1020272C,0,0,0,0,100,100,0,0,3,7,0,3,50,47,32,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def dialogue(start, end, style, body, pos=None):
    if pos:
        body = r"{\pos(" + ",".join(map(str, pos)) + ")}" + body
    return f"Dialogue: 0,{ass_time(start)},{ass_time(end)},{style},,0,0,0,,{body}\n"


def speed_text(speed):
    return f"{float(speed):g}×"


def captions(clip, start, stop):
    if clip.view == "overview":
        return [
            dialogue(start, stop, "Title", "S20 九楼 · 三维场景巡航", (63, 657)),
            dialogue(start, stop, "Lead", "Livox LiDAR + FAST-LIO · Isaac Sim 5.0.0", (65, 774)),
            dialogue(start, stop, "Lead", "120 Hz CPU PhysX · 差速轮驱动 · 仿真真值定位", (65, 841)),
            dialogue(start, stop, "Note", "场景全貌定格 · 各段播放倍率见右上角", (65, 945)),
        ]

    who = clip.source.case
    title = LABELS[who]
    view = ("同步俯视复盘" if clip.recap else VIEW_LABELS[clip.view])
    static = [dialogue(start, stop, "Header", title),
              dialogue(start, stop, "Note", f"{view} · Isaac Sim · 仿真真值定位", (51, 102))]
    if clip.view != "robot":
        legend = (
            r"{\c&HEEFF42&}青绿：当前规划{\rLegend}    "
            r"{\c&HAF64FF&}粉：本次 PhysX 实际轨迹{\rLegend}    "
            r"{\c&H4BACFF&}橙：虚拟 Unknown 边界{\rLegend}"
        )
        if who == "dynamic_obstacle":
            legend += r"    {\c&HAEA7A1&}灰虚线：原路线{\rLegend}"
        static.append(dialogue(start, stop, "Legend", legend))
    else:
        static.append(dialogue(start, stop, "Legend", r"{\c&H4BACFF&}橙：虚拟 Unknown 边界{\rLegend}"))
    if who == "narrow_measured":
        metric = clip.source.metrics["native_metrics"]["min_map_swept_clearance_m"] * 100
        static.append(dialogue(start, stop, "Note", f"机身与轮组包络最小地图扫掠净距下界 {metric:.1f} cm", (51, 150)))
    return static


def dynamic_caption(clip, row):
    if clip.source.case != "dynamic_obstacle":
        return None
    # The callback can precede an event processed later on the same physics tick.
    # Use the exact events already present at the moment of this viewport capture.
    ordered = [event for event in row["events"] if event["event"] in EVENT_NAMES]
    if not ordered:
        return ("初始规划", "地图中尚无测试箱体")
    event = max(ordered, key=lambda item: item["tick"])
    name = event["event"]
    title, body = EVENT_NAMES[name]
    if name == "first_detection":
        body = f"检测距离 {event['range_m']:.2f} m · 目标轮速设为零"
    if name == "stopped_replan":
        body = f"已确认低速静止 · 更新 {len(event['added_cells'])} 个占据格 · 青绿色线为新路径"
    return title, body


def caption_timing(clip, clip_start, clip_rows):
    last_caption = None
    event_start = clip_start
    lines = []
    for offset, row in enumerate(clip_rows):
        frame = clip_start + offset
        state = dynamic_caption(clip, row)
        if state != last_caption:
            if last_caption is not None:
                lines.extend(event_subtitle(last_caption, event_start, frame))
            event_start = frame
            last_caption = state
        if offset == 0 or row["tick"] != clip_rows[offset - 1]["tick"]:
            next_change = offset + 1
            while next_change < len(clip_rows) and clip_rows[next_change]["tick"] == row["tick"]:
                next_change += 1
            label = f"仿真 {row['t_s']:05.2f} s   {row['speed_m_s']:.2f} m/s   播放 {speed_text(clip.playback_speed)}"
            lines.append(dialogue(frame, clip_start + next_change, "Clock", label))
    if last_caption is not None:
        lines.extend(event_subtitle(last_caption, event_start, clip_start + len(clip_rows)))
    return lines


def event_subtitle(caption, start, stop):
    title, body = caption
    return [dialogue(start, stop, "Event", title, (52, 881)),
            dialogue(start, stop, "Note", body, (52, 900))]


def cross_reference_events(source, media, output):
    names = ("obstacle_activated", "first_detection", "brake_requested", "stopped_replan", "map_updated",
             "replan_ready", "resumed_forward_drive", "final_stop")
    file_name = "dynamic_event_video_cross_reference.csv"
    first_captures = {}
    for name in names:
        truth = source.events[name]
        first_captures[name] = next(
            frame for frame in source.frames
            if any(event["event"] == name and event["tick"] == truth["tick"] for event in frame["events"])
        )
    with (output / file_name).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["event", "event_physx_tick", "event_simulation_s", "video", "viewport",
                         "first_video_frame_containing_event", "video_pts_s", "source_isaac_frame",
                         "source_physx_tick", "first_capture_physx_tick", "event_to_shown_frame_simulation_delay_s"])
        for video in media:
            with (output / video["frame_map"]).open(newline="") as ledger:
                frames = [row for row in csv.DictReader(ledger) if row["capture_case"] == source.case]
            if not frames:
                continue
            for name in names:
                event = source.events[name]
                first_capture = first_captures[name]
                view = next((row for row in frames if int(row["capture_frame"]) >= first_capture["index"]), None)
                if view is None:
                    raise ValueError(f"{video['file']} did not capture {name}")
                writer.writerow([name, event["tick"], f"{event['t_s']:.9f}", video["file"], view["viewport"],
                                 view["video_frame"], view["video_pts_s"], view["capture_frame"], view["physics_tick"],
                                 first_capture["tick"],
                                 f"{(int(view['physics_tick']) - event['tick']) / 120:.9f}"])
    return file_name


def encode(name, clips, output, ffmpeg, ffprobe, bare=False):
    ledger = output / f"{name}.frames.csv"
    captions_file = output / f"{name}.ass"
    movie = output / f"{name}.mp4"
    lines = [ASS_HEADER]
    ranges = []
    verified = set()
    frame_index = 0
    with tempfile.TemporaryDirectory(prefix="ffmpeg_frames_", dir=output) as scratch, ledger.open("w", newline="") as log:
        scratch = Path(scratch)
        writer = csv.writer(log)
        writer.writerow(["video_frame", "video_pts_s", "clip", "capture_case", "capture_run_dir", "viewport",
                         "capture_frame", "physics_tick", "simulation_s", "source_image", "source_image_sha256"])
        for index, clip in enumerate(clips, 1):
            clip_start = frame_index
            clip_rows = []
            for number in range(clip.duration_frames):
                row = clip.frame_at(number)
                render = row["render"][clip.view]
                path = clip.source.directory / render["path"]
                if path not in verified:
                    if sha(path) != render["sha256"]:
                        raise ValueError(f"Native source frame changed: {path}")
                    verified.add(path)
                (scratch / f"{frame_index:06}.png").symlink_to(path)
                writer.writerow([frame_index, f"{frame_index / FPS:.9f}", index, clip.source.case,
                                 str(clip.source.directory), clip.view, row["index"], row["tick"],
                                 f"{row['t_s']:.9f}", render["path"], render["sha256"]])
                clip_rows.append(row)
                frame_index += 1
            if not bare:
                lines.extend(captions(clip, clip_start, frame_index))
                if not clip.hold_seconds:
                    lines.extend(caption_timing(clip, clip_start, clip_rows))
                elif clip.view != "overview":
                    row = clip_rows[0]
                    label = f"仿真 {row['t_s']:.2f} s · 停车时刻定格"
                    lines.append(dialogue(clip_start, frame_index, "Clock", label))
                    if status := dynamic_caption(clip, row):
                        lines.extend(event_subtitle(status, clip_start, frame_index))
            ranges.append({"clip": index, "capture_case": clip.source.case, "viewport": clip.view,
                           "capture_run": str(clip.source.directory), "video_frames_half_open": [clip_start, frame_index],
                           "video_seconds_half_open": [clip_start / FPS, frame_index / FPS],
                           "mapped_physics_tick_first_last": [clip_rows[0]["tick"], clip_rows[-1]["tick"]],
                           "capture_rate_fps": clip.source.receipt["capture_fps"],
                           "playback_speed": float(clip.playback_speed) if not clip.hold_seconds else 0,
                           "capture_receipt_sha256": sha(clip.source.receipt_file)})
        filter_graph = f"scale={WIDTH}:{HEIGHT}:flags=lanczos,setsar=1"
        if not bare:
            captions_file.write_text("".join(lines))
            filter_graph += f",ass={captions_file.name}"
        cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "warning", "-framerate", str(FPS),
               "-filter_threads", "3", "-threads", "4", "-i", str(scratch / "%06d.png"), "-vf", filter_graph,
               "-an", "-vcodec", "libx264", "-threads", "6", "-preset", "veryfast", "-crf", "18",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)]
        subprocess.run(cmd, cwd=output, check=True)
    evidence = subprocess.check_output([ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
                                        "-show_streams", "-show_format", "-of", "json", str(movie)], text=True)
    stream = json.loads(evidence)["streams"][0]
    if (int(stream["nb_read_frames"]), stream["width"], stream["height"], stream["avg_frame_rate"]) != (
        frame_index, WIDTH, HEIGHT, f"{FPS}/1"
    ):
        raise RuntimeError(f"Media probe did not match {movie}: {stream}")
    return {"file": movie.name, "sha256": sha(movie), "video_codec": stream["codec_name"],
            "width": WIDTH, "height": HEIGHT, "encoded_fps": FPS, "encoded_frames": frame_index,
            "duration_s": frame_index / FPS, "frame_map": ledger.name, "frame_map_sha256": sha(ledger),
            "ass_subtitles": None if bare else captions_file.name, "clips": ranges}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("closed_loop", type=Path)
    parser.add_argument("narrow_measured", type=Path)
    parser.add_argument("dynamic_obstacle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()
    a = Source(args.closed_loop, "closed_loop")
    b = Source(args.narrow_measured, "narrow_measured")
    c = Source(args.dynamic_obstacle, "dynamic_obstacle")
    sources = [a, b, c]
    if args.control:
        sources.append(Source(args.control, "control_no_obstacle"))
    if len({source.receipt["experiment_sha256"] for source in sources}) != 1:
        raise ValueError("The recordings were captured from different experiment definitions")
    fps = c.receipt["capture_fps"]
    stride = 120 // fps
    c_slow_start = max(0, (c.events["obstacle_activated"]["tick"] // stride) * stride - 3 * stride)
    c_slow_end = min(c.end, (c.events["replan_ready"]["tick"] // stride) * stride + fps * stride)
    primary = [Clip(a, "overview", hold_seconds=8),
               Clip(a, "follow", playback_speed=Fraction(5, 4)),
               Clip(b, "follow"),
               Clip(c, "follow", end_tick=c_slow_start),
               Clip(c, "follow", start_tick=c_slow_start, end_tick=c_slow_end, playback_speed=Fraction(1, 4)),
               Clip(c, "follow", start_tick=c_slow_end),
               Clip(c, "top", start_tick=max(0, c.end - 720), recap=True),
               Clip(c, "top", start_tick=c.ticks[-1], hold_seconds=3, recap=True)]
    output = args.output.resolve()
    output.mkdir()
    programs = [
        ("s20_isaacsim_patrol_demo", primary, False),
        ("normal_patrol", [Clip(a, "follow")], False),
        ("dynamic_obstacle_replan", [Clip(c, "follow")], False),
        ("top_down_route", [Clip(c, "top")], False),
        ("robot_view", [Clip(a, "robot")], False),
        ("narrow_passage_raw", [Clip(b, "follow")], True),
    ]
    if args.control:
        programs.append(("no_obstacle_control", [Clip(sources[-1], "follow")], False))
    media = []
    for name, clips, bare in programs:
        print(f"Encoding {name}", flush=True)
        media.append(encode(name, clips, output, args.ffmpeg, args.ffprobe, bare))
    if not 60 <= media[0]["duration_s"] <= 90:
        raise RuntimeError("Main video length was outside the requested 60–90 second range")
    event_map = cross_reference_events(c, media, output)
    dump(output / "video_receipt.json", {
        "encoder": subprocess.check_output([args.ffmpeg, "-version"], text=True).splitlines()[0],
        "presentation": "Native Isaac Sim viewport frames with Chinese annotations and explicitly marked playback speed.",
        "temporal_resampling": "Hold each genuine source image until its next presentation timestamp. No motion interpolation.",
        "spatial_resampling": "Lanczos resizing to the delivery resolution. Source dimensions are recorded in the capture receipts.",
        "dynamic_event_cross_reference": {"file": event_map, "sha256": sha(output / event_map)},
        "media": media,
    })
    files = sorted(path for path in output.iterdir() if path.is_file())
    (output / "artifacts.sha256").write_text("".join(f"{sha(path)}  {path.name}\n" for path in files))


if __name__ == "__main__":
    main()
