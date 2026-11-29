"""Encode Fly2Twin evidence reels on CPU using real input and evaluation assets."""
import base64
from functools import lru_cache
import json
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


SIZE = (1280, 720)
FPS = 12
BG = "#101613"
PANEL = "#17201b"
EDGE = "#33433a"
TEXT = "#f1f5e9"
MUTED = "#aab8ad"
GREEN = "#bcea86"
WARM = "#f0bd79"
FONT_ROOT = Path("/usr/share/fonts/opentype/noto")
FALLBACK_BIN = (Path(__file__).resolve().parents[3] /
                "s20_work/vidmap_s20_pilot/environment/vidmap-py310/bin")


def executable(ffmpeg, name="ffmpeg"):
    if ffmpeg:
        return str(Path(ffmpeg).with_name(name))
    return shutil.which(name) or str(FALLBACK_BIN / name)


@lru_cache
def font(size, bold=False):
    variant = "Bold" if bold else "Regular"
    return ImageFont.truetype(str(FONT_ROOT / f"NotoSansCJK-{variant}.ttc"), size=size, index=2)


@lru_cache(maxsize=24)
def photo(path, width, height, crop=False):
    with Image.open(path) as source:
        image = source.convert("RGB")
        method = ImageOps.fit if crop else ImageOps.contain
        return method(image, (width, height), Image.Resampling.LANCZOS)


def paste(image, root, uri, box, crop=False):
    from urllib.parse import unquote
    if not uri:
        return
    x, y, width, height = box
    asset = photo(root / unquote(uri), width, height, crop)
    image.paste(asset, (x + (width - asset.width) // 2, y + (height - asset.height) // 2))


def header(scene, chapter, subtitle):
    image = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(image)
    draw.line((48, 54, 1232, 54), fill=EDGE, width=2)
    draw.text((48, 20), f"Fly2Twin / {scene['name']}", font=font(19, True), fill=GREEN)
    draw.text((1232, 21), scene["run"], anchor="ra", font=font(16), fill=MUTED)
    draw.text((48, 76), chapter, font=font(39, True), fill=TEXT)
    draw.text((48, 134), subtitle, font=font(19), fill=MUTED)
    return image


def panel(image, box, label):
    x, y, w, h = box
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((x, y, x + w, y + h), radius=8, fill=PANEL, outline=EDGE, width=2)
    draw.text((x + 12, y + h - 30), label, font=font(17), fill=MUTED)
    return x + 2, y + 2, w - 4, h - 44


def callout(image, text):
    ImageDraw.Draw(image).text((48, 660), text, font=font(19), fill=GREEN)


def compare_image(data, root, frame, run_number):
    image = header(data, "照片与相机深度", (frame.get("name") or frame["id"]) + "  ·  " + (data.get("depth_source") or "深度待产物"))
    paste(image, root, frame["image"], panel(image, (48, 181, 580, 448), "输入照片"))
    paste(image, root, frame["depth"], panel(image, (652, 181, 580, 448), "相机深度  ·  近处暖色 / 远处冷色"))
    callout(image, f"固定内参  {frame['width']}×{frame['height']}    /    样例 {run_number}")
    return image


def unpack(cloud):
    return np.frombuffer(base64.b64decode(cloud["payload"]), dtype="<f4").reshape(-1, 6)


def orbit(points, trajectory, width, height, yaw, pitch):
    rgb = np.zeros((height, width, 3), dtype="u1")
    rgb[:] = [16, 24, 19]
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    scale = min(height, width) * .48

    def project(xyz):
        x, y, z = xyz.T
        horizontal = cy*x + sy*z
        other = -sy*x + cy*z
        return (np.rint(width*.5 + scale*horizontal).astype(int),
                np.rint(height*.5 - scale*(cp*y - sp*other)).astype(int),
                sp*y + cp*other)

    points = points[np.isfinite(points).all(axis=1)]
    x, y, z = project(points[:, :3])
    visible = (x >= 0) & (x < width - 1) & (y >= 0) & (y < height - 1)
    order = np.flatnonzero(visible)
    order = order[np.argsort(z[order])]
    color = points[order, 3:].astype("u1")
    xx, yy = x[order], y[order]
    for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
        rgb[yy + i, xx + j] = color
    image = Image.fromarray(rgb)
    if len(trajectory):
        x, y, _ = project(trajectory)
        ImageDraw.Draw(image).line(list(zip(x.tolist(), y.tolist())), fill=GREEN, width=2)
    return image


def window_images(data, geometry, frames):
    rows = data.get("growth") or []
    usable = [row for row in rows if "cloud" in row]
    if not usable:
        return []
    images = []
    for row in usable:
        image = header(data, "融合点云随窗口增长", row["label"])
        mode, count = next(iter(row["points"].items()))
        x, y, width, height = panel(image, (48, 180, 1184, 447), f"{mode.upper()} 累计 {count:,} 点")
        image.paste(orbit(unpack(row["cloud"]), frames, width, height, .45, -.30), (x, y))
        callout(image, "本轮累计窗口采样  ·  固定观察角度  ·  场景单位")
        images.append(image)
    return images


def paired_geometry(data, yard, normalized_route, t):
    image = header(data, "同一相机轨迹下的回访消融", "共享投影角度 · 同一冻结的相机位姿")
    for i, (key, label) in enumerate((("off", "关闭回访约束"), ("on", "开启回访约束"))):
        if key not in yard:
            continue
        total, points = yard[key]
        x, y, w, h = panel(image, (48 + i * 604, 181, 580, 448), f"{label}  ·  {total:,} 点")
        image.paste(orbit(points, normalized_route, w, h, .1 + .95 * t, -.24), (x, y))
    callout(image, "绿色折线为训练相机轨迹，点云以等预算随机采样显示。")
    return image


def evaluation_image(data, root, frame, label):
    item = frame["scores"]
    summary = " / ".join(f"{key.upper()} {value:.{2 if key == 'psnr' else 3}f}"
                         for key, value in item.items())
    image = header(data, "固定相机高斯渲染", f"{label}  ·  {frame['name']}  ·  {summary}")
    paste(image, root, frame["pair"], panel(image, (48, 179, 1184, 448), "原图 / 本轮高斯 PLY 渲染 / 像素误差"))
    averages = data["evaluation"]["averages"]
    if "psnr" in averages and "ssim" in averages:
        callout(image, f"{data['evaluation']['count']} 个固定视角均值  ·  PSNR {averages['psnr']:.2f} dB  ·  SSIM {averages['ssim']:.3f}")
    return image


def input_card(data, root):
    image = header(data, "输入与固定相机", "本轮场景工作区")
    paste(image, root, (data["reviews"].get("input") or data["poster"]),
          panel(image, (48, 180, 1184, 448), "采集场景与相机审查"))
    counts = "    ".join(f"{ {'train': '训练', 'eval': '固定评价', 'test': '固定评价'}.get(key, key)} {value} 帧"
                       for key, value in data["counts"].items())
    callout(image, counts)
    return image


def output_card(data, root):
    image = header(data, "重建产物与固定评价", "原生查看器可重开完整场景")
    pose = data["export"]
    text = ImageDraw.Draw(image)
    train = data.get("training")
    values = [f"{data['evaluation']['count']}　固定评价视角",
              f"{train[-1]['step']:,}　训练步" if train else "训练记录待产物",
              f"{train[-1]['count']:,}　本轮高斯" if train else "高斯待产物",
              f"SH{pose['sh_degree']}　完整高斯 PLY + 点云" if pose else "场景导出待产物"]
    for index, value in enumerate(values):
        text.text((48, 215 + index * 78), value, font=font(29, True), fill=TEXT)
    paste(image, root, data["poster"], panel(image, (650, 180, 582, 445), "本轮场景输入"))
    callout(image, "在审查页切换视角，用原生查看器检查高斯与点云。")
    return image


def encode(args, duration, frames):
    with subprocess.Popen(args, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        try:
            for frame in frames:
                process.stdin.write(frame.tobytes())
        except BrokenPipeError:
            pass
        finally:
            process.stdin.close()
        detail = process.stderr.read().decode(errors="replace")
        if process.wait():
            raise RuntimeError(detail)
    return duration


def video(data, destination, ffmpeg=None):
    out = destination / "progress.mp4"
    tmp = out.with_name(".progress.mp4")
    usable = [frame for frame in data["frames"] if frame["image"]]
    if not usable:
        return
    rgb_depth = [frame for frame in usable if frame["depth"]] or usable
    pairs = sorted((frame for frame in data["frames"] if frame["pair"] and "psnr" in frame["scores"]),
                   key=lambda frame: frame["scores"]["psnr"])
    geometry = data["geometry"]
    normalized_route = []
    physical_geometry = {}
    if geometry:
        normalized_route = np.array([(np.asarray(frame["c2w"])[:3, 3] - geometry["center"]) / geometry["radius"]
                                     for frame in usable if frame["split"] == "train" and frame["c2w"]])
        physical_geometry = {mode: (record["total"], unpack(record))
                             for mode, record in geometry["variants"].items()}
    growth = window_images(data, geometry, normalized_route)
    samples = [
        (3, input_card(data, destination)),
        (4, compare_image(data, destination, rgb_depth[len(rgb_depth) // 4], "A")),
        (4, compare_image(data, destination, rgb_depth[-max(1, len(rgb_depth) // 4)], "B")),
    ]
    if growth:
        samples.append((6, growth))
    elif geometry:
        samples.append((6, paired_geometry(data, physical_geometry, normalized_route, .25)))
    if geometry:
        samples.append((7, lambda t: paired_geometry(data, physical_geometry, normalized_route, t)))
    if pairs:
        samples.extend([(5, evaluation_image(data, destination, pairs[len(pairs)//2], "中位 PSNR 视角")),
                        (5, evaluation_image(data, destination, pairs[0], "最低 PSNR 视角"))])
    samples.append((5, output_card(data, destination)))

    def frames():
        for seconds, sample in samples:
            count = seconds * FPS
            for index in range(count):
                if isinstance(sample, list):
                    yield sample[min(len(sample) - 1, index * len(sample) // count)]
                elif callable(sample):
                    yield sample(index / max(1, count - 1))
                else:
                    yield sample

    duration = sum(seconds for seconds, _ in samples)
    args = [executable(ffmpeg), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "pipe:0",
            "-an", "-vf", "format=yuv420p", "-c:v", "libx264", "-threads", "3",
            "-preset", "veryfast", "-crf", "19", "-movflags", "+faststart", str(tmp)]
    encode(args, duration, frames())
    tmp.replace(out)
    return verify(out, ffmpeg)


def verify(path, ffmpeg=None):
    args = [executable(ffmpeg, "ffprobe"), "-v", "error", "-show_entries",
            "format=duration,size:stream=codec_name,width,height,r_frame_rate", "-of", "json", str(path)]
    return json.loads(subprocess.check_output(args))


def concatenate(inputs, output, ffmpeg=None):
    listing = output.with_name(".concat.txt")
    temporary = output.with_name(".fly2twin-progress.mp4")
    listing.write_text("".join("file '" + str(path.resolve()).replace("'", "'\\''") + "'\n"
                               for path in inputs), encoding="utf-8")
    try:
        subprocess.run([executable(ffmpeg), "-hide_banner", "-loglevel", "error", "-y",
                        "-f", "concat", "-safe", "0", "-i", str(listing),
                        "-c", "copy", "-movflags", "+faststart", str(temporary)], check=True)
        temporary.replace(output)
    finally:
        listing.unlink(missing_ok=True)
    return verify(output, ffmpeg)
