"""Encode and fully decode the native capture, technical telemetry, and same-tick comparison."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.phase9.visual.input_data import digest
from scripts.phase10.film.geometry import camera_from_hydra

STYLE = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
SIZE = (1920, 1080)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def source_data(source):
    receipt = read(source/"capture_receipt.json")
    capture = [json.loads(l) for l in (source/receipt["frame_ledger_file"]).open()]
    traj = rows(source/receipt["trajectory_file"])
    return receipt, capture, traj


def codec():
    return ["-vf", "scale=w=iw:h=ih:out_color_matrix=bt709,format=yuv420p",
            "-c:v", "libx264", "-crf", "17", "-preset", "fast", "-threads", "3",
            "-colorspace", "bt709", "-color_trc", "iec61966-2-1", "-color_primaries", "bt709",
            "-color_range", "tv", "-movflags", "+faststart"]


def decode(movie, ffmpeg, ffprobe, ticks):
    subprocess.run([str(ffmpeg), "-v", "error", "-xerror", "-i", str(movie), "-map", "0:v:0", "-f", "null", "-"],
                   check=True)
    check = json.loads(subprocess.check_output([str(ffprobe), "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=pts:stream=time_base,width,height,codec_name,pix_fmt,avg_frame_rate,duration",
        "-of", "json", str(movie)]))
    stream = check["streams"][0]
    base = Fraction(stream["time_base"])
    if ([int(row["pts"])*base for row in check["frames"]] != [Fraction(tick,120) for tick in ticks]
            or [stream[k] for k in ("width", "height")] != list(SIZE) or Fraction(stream["avg_frame_rate"]) != 30):
        raise ValueError(f"Decoded media is misaligned to the 120 Hz live PhysX schedule: {movie}")
    return {"file": movie.name, "sha256": digest(movie), "decoded_frames": len(ticks),
            "full_decode": "PASS", "pts_equal_solver_ticks_divided_by_120": True, **stream}


def native_image(root, frame):
    with Image.open(root/frame["render"]["file"]) as im:
        return im.convert("RGB")


def encoder(movie, ffmpeg):
    return subprocess.Popen([str(ffmpeg), "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", "1920x1080", "-framerate", "30", "-i", "-", *codec(), str(movie)],
                            stdin=subprocess.PIPE)


def technical_frame(img, row, cover, arc, arm, index):
    layer = Image.new("RGBA", SIZE)
    draw = ImageDraw.Draw(layer)
    small = ImageFont.truetype(STYLE, 25)
    medium = ImageFont.truetype(STYLE, 34)
    accent = (115, 233, 219, 255)
    white = (244, 248, 247, 255)
    draw.rounded_rectangle((28, 28, 1250, 223), 12, fill=(9, 24, 33, 230))
    draw.text((48, 41), "TUM 室内巡检", font=medium, fill=white)
    draw.text((49, 95), f"{arm}   Isaac Sim 5 · 1080p30 · PhysX 120 Hz", font=small, fill=accent)
    phase = {"settle":"落地静置", "drive":"低速行驶", "turn":"原地转向",
             "terminal_turn":"末端转向", "brake":"制动停稳"}.get(row["phase"], row["phase"])
    line = (f"{float(row['t_s']):05.2f} s   帧 {index:03d}   Tick {int(row['tick']):04d}   {phase}   "
            f"速度 {float(row['speed_m_s']):.3f} m/s   路程 {arc:.3f} m   支持面 {100*float(cover['supported_screen_fraction']):.1f}%")
    draw.text((49, 152), line, font=small, fill=white)
    draw.rectangle((49, 200, 1227, 204), fill=(57, 78, 88, 255))
    draw.rectangle((49, 200, 49+round(min(1.,arc/1.5171121611580691)*1178), 204), fill=accent)
    return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")


def lighting_board(source, audit_summary, coverage, output):
    records = [c for c in audit_summary["controls"] if "lighting_control" in c]
    if not records:
        return None
    font = ImageFont.truetype(STYLE, 22)
    page = Image.new("RGB", (752, 70+214*len(records)), "#0a1720")
    draw = ImageDraw.Draw(page)
    for x, name in ((22,"原有灯光"),(386,"巡检区域补光")):
        draw.text((x, 18), name, font=font, fill="#f3ffff")
    frame_lookup = {int(row["tick"]): row for row in coverage}

    for i, row in enumerate(records):
        tick = row["tick"]
        bounds = frame_lookup[tick]["cad_visible_bbox_xyxy"]
        x0,y0,x1,y1 = json.loads(bounds)
        image_box = (max(0,x0-28), max(0,y0-28), min(1920,x1+28), min(1080,y1+28))
        item = row["lighting_control"]
        for j, (ref, percentile) in enumerate((("historical", "historical_cad_p10_p50_p90_luma_8bit"),
                                               ("route", "route_cad_p10_p50_p90_luma_8bit"))):
            y = 68+214*i
            with Image.open(source/item[ref]) as full:
                image = full.convert("RGB").crop(image_box)
            image.thumbnail((354,172), Image.Resampling.LANCZOS)
            x = 22+j*364
            page.paste(image, (x+(354-image.width)//2,y))
            median = item[percentile][1]
            draw.text((x,y+175), f"Tick {tick:04d} · CAD 亮度中位数 {median:.1f}", font=font, fill="#bddae7")
    path = output/"native_lighting_ab.webp"
    page.save(path, quality=93)
    return {"file": path.name, "sha256": digest(path), "source_scene": str(source.resolve()),
            "same_tick_camera_rgb_controls": [r["tick"] for r in records]}


def framing_board(source, audit_summary, output):
    record = next((c for c in audit_summary["controls"] if "wide_diagnostic" in c), None)
    if record is None:
        return None
    witness = record["wide_diagnostic"]
    font = ImageFont.truetype(STYLE, 23)
    page = Image.new("RGB", (1624, 526), "#0a1720")
    draw = ImageDraw.Draw(page)
    for i, (key, name) in enumerate((("wide", "试拍广角"), ("presentation", "正式镜头"))):
        x = 8+i*808
        with Image.open(source/witness[f"{key}_file"]) as native:
            page.paste(native.convert("RGB").resize((800, 450), Image.Resampling.LANCZOS), (x, 64))
        fraction = witness[f"{key}_supported_screen_fraction"]
        draw.text((x+12, 18), f"{name} · Tick {record['tick']:04d} · 观测支持面 {fraction:.1%}",
                  font=font, fill="#e6f5f9")
    path = output/"native_framing_ab.webp"
    page.save(path, quality=92)
    return {"file": path.name, "sha256": digest(path), "tick": record["tick"], **witness}


def encode_take(source, audit, output, ffmpeg, ffprobe, technical):
    audit_summary = read(audit/"take_audit.json")
    if audit_summary["status"] != "PASS":
        raise ValueError("Native capture audit did not pass")
    output.mkdir()
    capture, frames, trace = source_data(source)
    take = output/"native_clean.mp4"
    subprocess.run([str(ffmpeg), "-v", "error", "-framerate", "30", "-i", str(source/"frames/%06d.png"),
                    "-frames:v", str(len(frames)), *codec(), str(take)], check=True)
    ticks = [f["tick"] for f in frames]
    outcome = {"arm": capture["arm"], "renderer": capture["renderer"], "native_clean": decode(take,ffmpeg,ffprobe,ticks),
               "capture_receipt_sha256": digest(source/"capture_receipt.json"), "audit_sha256": digest(audit/"take_audit.json"),
               "motion_m": audit_summary["path_length_m"], "source_images": str((source/"frames").resolve()),
               "frame_manifest": str((source/capture["frame_ledger_file"]).resolve())}
    coverage = rows(audit/"frame_visibility.csv")
    board = lighting_board(source, audit_summary, coverage, output)
    if board:
        outcome["lighting_ab"] = board
    framing = framing_board(source, audit_summary, output)
    if framing:
        outcome["framing_ab"] = framing
    if technical:
        out = output/"native_technical.mp4"
        xy = np.array([[float(row["x_m"]),float(row["y_m"])] for row in trace])
        distance = np.r_[0., np.linalg.norm(np.diff(xy,axis=0),axis=1).cumsum()]
        with encoder(out, ffmpeg) as enc:
            for i, frame in enumerate(frames):
                tick = frame["tick"]
                pic = technical_frame(native_image(source,frame), trace[tick], coverage[i], distance[tick], capture["arm"], i)
                enc.stdin.write(pic.tobytes())
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError("Could not encode the technical film")
        outcome["technical"] = decode(out,ffmpeg,ffprobe,ticks)
    for label, idx in (("start", 0), ("travel", len(frames)//2), ("finish", len(frames)-1)):
        native_image(source, frames[idx]).save(output/f"{label}.webp", quality=90)
    (output/"media_receipt.json").write_text(json.dumps(outcome, indent=2)+"\n")


def diagnostic_marks(frame, dev_frames, tile_size):
    label = frame["render"]["shot"].replace("survey_", "train_", 1)
    ref = dev_frames.get(label)
    if ref is None:
        return []
    optics, native_k = camera_from_hydra(frame["render"]["hydra_view_matrix"],
                                        frame["render"]["hydra_projection_matrix"], *SIZE)
    if not np.allclose(optics, ref["pose_camera_to_world_optical"], atol=1e-5, rtol=0):
        return []
    source_k = np.array(ref["intrinsic"])
    film_pixels = native_k @ np.linalg.inv(source_k)
    scale = np.array(tile_size) / SIZE
    # Select one fixed, preregistered room detail per original anchor camera.
    region = ref["diagnostic_roi"][1 if label == "train_275" else 0]
    x0,y0,x1,y1 = (v*2 for v in region["xyxy"])
    marks = np.array([[x0-.5,y0-.5,1.],[x1-.5,y1-.5,1.]]) @ film_pixels.T
    box = np.clip((marks[:, :2] + .5) * scale, [0, 0], np.asarray(tile_size)-1)
    if (box[1] <= box[0]).any():
        return []
    return [(region["label"], box.ravel().tolist())]


def encode_pair(old, new, output, ffmpeg, ffprobe, label, dev_plan, old_label="旧版 · M-GS-old"):
    old_receipt, a, _ = source_data(old)
    new_receipt, b, _ = source_data(new)
    ticks = [r["tick"] for r in a]
    if ticks != [r["tick"] for r in b]:
        raise ValueError("Matched comparison has different solver ticks")
    output.mkdir()
    movie = output/"native_old_new.mp4"
    font = ImageFont.truetype(STYLE, 34)
    small = ImageFont.truetype(STYLE, 24)
    dev_plan = dev_plan or old.parent.parent/"dev_plan.json"
    dev_frames = {f["label"]: f for f in read(dev_plan)["frames"]} if dev_plan.is_file() else {}
    mark_frames = 0
    tile = (944,531)
    showcase = {0: "start", len(ticks)//2: "same_view_detail", len(ticks)-1: "finish"}
    plan = read(old/"film_config.json")["camera_plan"]
    preflight = plan.get("full_resolution_cpu_preflight")
    if preflight:
        showcase[ticks.index(preflight["lowest_support_frames"][0]["tick"])] = "transition_detail"
    with encoder(movie, ffmpeg) as enc:
        for index, (left, right) in enumerate(zip(a,b)):
            if (left["rigid_physx_xyzw"] != right["rigid_physx_xyzw"] or
                left["render"]["hydra_view_matrix"] != right["render"]["hydra_view_matrix"] or
                left["render"]["hydra_projection_matrix"] != right["render"]["hydra_projection_matrix"]):
                raise ValueError(f"Comparison camera or pose diverged on solver tick {left['tick']}")
            viewport = Image.new("RGB", SIZE, "#0a1720")
            draw = ImageDraw.Draw(viewport)
            draw.text((32, 122), "Freiburg1 Room · 同机位原生巡检对照", font=font, fill="#e9f6f8")
            draw.text((32, 200), old_label, font=font, fill="#b8cce1")
            draw.text((988, 200), label, font=font, fill="#78e6d5")
            origins = (8, 968)
            for (root,row), x in zip(((old,left),(new,right)), origins):
                image = native_image(root,row).resize(tile, Image.Resampling.LANCZOS)
                viewport.paste(image, (x,269))
            markers = diagnostic_marks(left, dev_frames, tile)
            mark_frames += bool(markers)
            for name, (l,t,r,bot) in markers:
                for x in origins:
                    draw.rectangle((x+l,269+t,x+r,269+bot), outline="#6ee9ff", width=2)
                draw.text((32, 938), f"标记区 · {name}", font=small, fill="#6ee9ff")
            draw.text((32, 838), f"仿真时间 {left['t_s']:05.2f} s · Solver Tick {left['tick']:04d} · 原生源画面 1920×1080 / 30 Hz", font=small, fill="#c9e3ec")
            draw.text((32, 890), "同一 TurtleBot3 Burger、实测碰撞面、布光与相机。两路画面并排缩小以便对照。", font=small, fill="#c9e3ec")
            if index in showcase:
                viewport.save(output/f"{showcase[index]}.webp", quality=92)
            enc.stdin.write(viewport.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("Could not encode the matched comparison")
    receipt = {"old_arm": old_receipt["arm"], "new_arm": new_receipt["arm"], "old_source": str(old.resolve()),
               "new_source": str(new.resolve()), "native_source_size": list(SIZE),
               "comparison_tile_size": list(tile), "marked_anchor_frames": mark_frames,
               "roi_protocol_sha256": digest(dev_plan) if dev_frames else None,
               "video": decode(movie, ffmpeg, ffprobe, ticks)}
    (output/"media_receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("take")
    for name in ("source", "audit", "output", "ffmpeg", "ffprobe"):
        a.add_argument(name, type=Path)
    a.add_argument("--technical", action="store_true")
    b = sub.add_parser("pair")
    for name in ("old", "new", "output", "ffmpeg", "ffprobe"):
        b.add_argument(name, type=Path)
    b.add_argument("--label", default="新版 · M-GS-new")
    b.add_argument("--old-label", default="旧版 · M-GS-old")
    b.add_argument("--dev-plan", type=Path)
    args = vars(p.parse_args())
    mode = args.pop("mode")
    {"take": encode_take, "pair": encode_pair}[mode](**args)
