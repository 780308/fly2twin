"""Reopen the delivered movies and native camera ledgers. Write a local viewing index."""
import argparse
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import subprocess

import numpy as np


TITLES = {
    "s20_isaacsim_patrol_demo": "S20 九楼三维巡航",
    "normal_patrol": "A　正常闭环",
    "narrow_passage_raw": "B　双侧有实测截面的转弯",
    "dynamic_obstacle_replan": "C　动态障碍与重规划",
    "no_obstacle_control": "C　相同起终点的无障碍对照",
    "top_down_route": "俯视　规划与实走轨迹",
    "robot_view": "车载前视",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit_source(folder, physics):
    frames = read(folder / "frame_render_sources.json")
    capture = read(folder / "capture_receipt.json")
    case = capture["case"]
    check(capture["classification"] == "full recorded experiment", f"Incomplete {case}")
    for prefix in ("contacts", "trajectory"):
        name = f"{prefix}_{case}.csv"
        check(digest(folder / "physics" / name) == digest(physics / case / name), f"{case}: {name}")
    max_eye_error = 0.
    max_direction_error = 0.
    max_camera_step = 0.
    max_follow_turn_deg = 0.
    offset_changes = 0
    last_eye = last_direction = last_offset = None
    images = 0
    for frame in frames:
        for view, render in frame["render"].items():
            check(digest(folder / render["path"]) == render["sha256"], render["path"])
            images += 1
            if view == "overview":
                continue
            camera = np.linalg.inv(np.asarray(render["hydra_view_matrix"]).reshape(4, 4))
            eye = np.asarray(render["eye_xyz_m"])
            direction = render["target_xyz_m"] - eye
            norm_direction = direction / np.linalg.norm(direction)
            max_eye_error = max(max_eye_error, float(np.linalg.norm(camera[3,:3] - eye)))
            max_direction_error = max(max_direction_error, float(np.linalg.norm(-camera[2,:3] - norm_direction)))
            if view == "follow":
                if last_eye is not None:
                    max_camera_step = max(max_camera_step, math.dist(eye, last_eye))
                    turn = math.acos(np.clip(np.dot(norm_direction, last_direction), -1., 1.))
                    max_follow_turn_deg = max(max_follow_turn_deg, math.degrees(turn))
                    offset_changes += int(last_offset != render["camera_offset_index"])
                last_eye, last_direction, last_offset = eye, norm_direction, render["camera_offset_index"]
    check(max_eye_error < 5e-5 and max_direction_error < 5e-5, f"{case}: native camera lag")
    return frames, {"case": case, "images_rehashed": images, "source_states": len(frames),
                    "max_eye_error_m": max_eye_error, "max_unit_direction_error": max_direction_error,
                    "max_follow_camera_step_m": max_camera_step, "max_follow_turn_deg": max_follow_turn_deg,
                    "follow_offset_switches": offset_changes,
                    "first_last_ticks": [frames[0]["tick"], frames[-1]["tick"]],
                    "native_fps": capture["capture_fps"], "native_resolution": capture["capture_resolution"]}


def audit(delivery, physics, ffmpeg, ffprobe):
    report = read(delivery / "video_receipt.json")
    sources, captures, movies, cards = {}, {}, {}, []
    for item in report["media"]:
        movie = delivery / item["file"]
        check(digest(movie) == item["sha256"], str(movie))
        probe = subprocess.check_output([ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
                                         "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames",
                                         "-of", "json", str(movie)])
        stream = json.loads(probe)["streams"][0]
        count = int(stream["nb_read_frames"])
        check((stream["width"], stream["height"], stream["avg_frame_rate"], count) ==
              (item["width"], item["height"], "30/1", item["encoded_frames"]), movie.name)
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-threads", "4",
                        "-i", str(movie), "-f", "null", "-"], check=True)
        ledger = delivery / item["frame_map"]
        check(digest(ledger) == item["frame_map_sha256"], str(ledger))
        with ledger.open() as f:
            rows = list(csv.DictReader(f))
        check(len(rows) == count, f"{movie}: frame count")
        for i, row in enumerate(rows):
            folder = Path(row["capture_run_dir"])
            if folder not in sources:
                sources[folder], captures[folder.name] = audit_source(folder, physics)
            source = sources[folder][int(row["capture_frame"])]
            view = source["render"][row["viewport"]]
            check(int(row["video_frame"]) == i and abs(float(row["video_pts_s"])-i/30) < 1e-8 and
                  int(row["physics_tick"]) == source["tick"] and row["source_image_sha256"] == view["sha256"]
                  and row["source_image"] == view["path"], f"{movie}: editorial source {i}")
        title = TITLES.get(movie.stem, movie.stem)
        movies[movie.name] = {"decoded_frames": count, "duration_s": count / 30, "source_map_verified": True}
        cards.append(f'<section><h2>{html.escape(title)}</h2><video controls preload="metadata" '
                     f'src="{html.escape(movie.name)}"></video><p>{count/30:.2f} 秒　'
                     f'<a href="{html.escape(movie.name)}">打开 MP4</a></p></section>')
    summary = {"native_captures": captures, "decoded_movies": movies}
    document = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>S20 九楼 · Isaac Sim 三维巡航</title><style>body{font:16px system-ui,sans-serif;background:#172126;color:#eee;max-width:1000px;margin:auto;padding:2rem}h1,h2{font-weight:600}video{width:100%;background:#111}section{margin:2.5rem 0}a{color:#7ee6da}</style>
<main><h1>S20 九楼 · Isaac Sim 三维巡航</h1><p>青绿色为当前规划，粉色为本次运行的机身轨迹。橙黄色轮廓标出未知边界。动态障碍组可对照查看测试块出现、制动后的占据更新和绕行。</p>"""
    with (delivery / "review.html").open("x") as f:
        f.write(document + "\n".join(cards) + "</main></html>\n")
    with (delivery / "media_readback.json").open("x") as f:
        f.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("delivery", type=Path)
    parser.add_argument("physics", type=Path)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    audit(args.delivery, args.physics, args.ffmpeg, args.ffprobe)
