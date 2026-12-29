"""Assemble six labelled, stationary evidence cards into a silent local review MP4."""

import json
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

from scripts.phase12.runtime import sha, write


def font(name, size):
    path = subprocess.check_output(["fc-match", "-f", "%{file}", name], text=True)
    return ImageFont.truetype(path, size, index=2 if path.endswith(".ttc") else 0)


def grade(result):
    if not result:
        return "无返回"
    if result["severe"]:
        return "严重错解"
    if result["strict"]:
        return "严格正确"
    return "常规正确" if result["correct"] else "错解"


def callout(plan):
    if plan["reason"] == "NOT_TRIGGERED":
        return "多解未触发"
    if plan["reason"] == "INSUFFICIENT_EVIDENCE":
        return "证据不足 · 保留原解"
    if plan["rejected"]:
        return "主动拒绝"
    if not plan["rank"]:
        return "无返回"
    truth = plan["truth"]
    return f"#{plan['rank']}  {truth['t'] * 100:.2f} cm / {truth['r']:.2f}°  {grade(truth)}"


def compose(pack, slides, doc):
    ink = (23, 42, 56)
    soft = (74, 96, 114)
    white = (247, 250, 251)
    f = {z: font("Noto Sans CJK SC", z) for z in (17, 20, 25, 35, 46)}
    results = []
    for i, (batch, tag, query, label) in enumerate(doc["presets"], start=1):
        frame = doc["batches"][batch]["tags"][tag][query]
        b, h, reject = [frame["plans"][name] for name in ("B0", "V-held", "B/V-held")]
        rank = b["rank"] or 1
        p = frame["candidates"][rank - 1]
        page = Image.new("RGB", (1280, 720), (234, 241, 244))
        draw = ImageDraw.Draw(page)
        draw.rectangle((0, 0, 1280, 184), fill=(24, 45, 62))
        draw.rectangle((0, 180, 1280, 184), fill=(72, 179, 166))
        draw.text(
            (30, 22), "Fly2Twin · Phase 17 · 图证核查", font=f[20], fill=(181, 205, 215)
        )
        draw.text((28, 54), label, font=f[46], fill=white)
        draw.text(
            (30, 133),
            f"{doc['batches'][batch]['label']}   /   {query}   /   {tag}",
            font=f[25],
            fill=white,
        )
        for j, (text, val) in enumerate(
            [("B0", callout(b)), ("V-held", callout(h)), ("单解拒绝", callout(reject))]
        ):
            x = 30 + 410 * j
            draw.rounded_rectangle((x, 207, x + 386, 282), radius=7, fill="white")
            draw.text((x + 11, 213), text, font=f[20], fill=(28, 95, 88))
            draw.text((x + 11, 241), val, font=f[20], fill=ink)
        images = [
            ("原始查询 RGB", frame["image"]),
            (f"A 完整首交 · #{rank}", p.get("rgb")),
            ("共同窗与拟合排除", frame["mask"]),
            ("V-held 保留窗误差", p.get("heat")),
        ]
        for j, (title, file) in enumerate(images):
            x = 30 + 308 * j
            draw.text((x, 313), title, font=f[20], fill=ink)
            rect = (x, 349, x + 290, 566)
            draw.rectangle(rect, fill=(26, 42, 55))
            if file:
                with Image.open(pack / file) as image:
                    page.paste(
                        image.resize((290, 217), Image.Resampling.LANCZOS), (x, 349)
                    )
            else:
                draw.text((x + 58, 440), "无解时无该图层", font=f[20], fill=white)
        guide = "青绿为保留窗    橙色为拟合支持排除窗    误差越亮，描述子距离越大"
        if not p.get("rgb"):
            guide = "五个候选都未形成位姿，保留查询和真值位姿覆盖"
        aw = frame["aw"]
        summary = (
            f"W 命中 {aw['w_valid']:,}   /   A 命中 {aw['a_valid']:,}   /   "
            f"Q20 {100 * aw['q20_good'] / aw['w_valid']:.2f}%"
        )
        draw.text((30, 591), guide, font=f[20], fill=soft)
        draw.text((30, 639), summary, font=f[25], fill=ink)
        name = slides / f"card_{i:02d}.png"
        page.save(name)
        results.append(
            {
                "file": name.name,
                "sha256": sha(name),
                "batch": batch,
                "query": query,
                "tag": tag,
                "duration": 4,
                "images": [file for _, file in images if file],
            }
        )
    return results


def main(pack, checks, ffmpeg, ffprobe):
    data = (pack / "data.js").read_text().strip()
    doc = json.loads(data.removeprefix("window.PHASE17 = ").removesuffix(";"))
    slides = checks / "video_cards"
    slides.mkdir(exist_ok=True)
    source = compose(pack, slides, doc)
    manifest = slides / "playlist.txt"
    manifest.write_text(
        "".join(f"file {row['file']}\nduration {row['duration']}\n" for row in source)
        + f"file {source[-1]['file']}\n"
    )
    out = pack / "review.mp4"
    cmd = [
        str(ffmpeg),
        "-hide_banner",
        "-v",
        "warning",
        "-threads",
        "1",
        "-safe",
        "0",
        "-f",
        "concat",
        "-i",
        str(manifest),
        "-an",
        "-r",
        "24",
        "-t",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        "-y",
        str(out),
    ]
    subprocess.run(cmd, check=True)
    result = json.loads(
        subprocess.check_output(
            [
                str(ffprobe),
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(out),
            ],
            text=True,
        )
    )
    (video,) = result["streams"]
    assert (
        video["codec_type"],
        video["width"],
        video["height"],
        video["codec_name"],
    ) == ("video", 1280, 720, "h264")
    duration = float(result["format"]["duration"])
    frames = int(video["nb_frames"])
    assert abs(duration - 24) <= 0.05 and abs(frames - 576) <= 1
    decode = [
        str(ffmpeg),
        "-v",
        "error",
        "-xerror",
        "-threads",
        "1",
        "-i",
        str(out),
        "-f",
        "null",
        "-",
    ]
    subprocess.run(decode, check=True)
    write(
        checks / "video.json",
        {
            "status": "PASS",
            "sha256": sha(out),
            "duration_seconds": duration,
            "frames": frames,
            "video": video,
            "audio_tracks": 0,
            "full_decode_status": 0,
            "encoding_command": cmd,
            "decode_command": decode,
            "cards": source,
        },
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
