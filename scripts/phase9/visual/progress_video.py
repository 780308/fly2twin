"""Encode the fixed-camera comparison as a short, standalone visual progress video."""

import argparse
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

from recon.io.common import dump
from scripts.phase9.visual.input_data import digest


SHOT_PLAN = [(47, "rgb", "桌面及显示设备"),
             (47, "roi", "桌面中心及细线"),
             (112, "depth", "深度断面与重影"),
             (247, "roi", "支架和窗框的细边"),
             (327, "rgb", "T2 最低 PSNR 留出帧"),
             (327, "depth", "近处桌面与远处边界")]


def run(gallery, output, ffmpeg, ffprobe, font):
    output.mkdir(parents=True)
    title = ImageFont.truetype(str(font), 43)
    subtitle = ImageFont.truetype(str(font), 25)
    small = ImageFont.truetype(str(font), 19)
    sequence = []
    for index, (frame, layer, label) in enumerate(SHOT_PLAN):
        view = gallery / "frames" / f"{frame:03d}_{layer}.webp"
        panel = Image.new("RGB", (1280, 720), "#13171b")
        draw = ImageDraw.Draw(panel)
        draw.text((32, 68), "TUM Freiburg1 Room · 固定机位比较", font=title, fill="#f0f2f4")
        draw.text((32, 138), f"留出帧 {frame:03d} · {label}", font=subtitle, fill="#b7e9f3")
        rows = Image.open(view).convert("RGB")
        panel.paste(rows, (0, (720-rows.height)//2))
        legend = "从左到右为原图、彩色 TSDF、RGB 3DGS、RGB-D 3DGS"
        if layer == "depth":
            legend = "光轴深度 0.5–6 米 · 黑色表示缺少深度支持"
        draw.text((32, 565), legend, font=subtitle, fill="#e3e8eb")
        draw.text((32, 638), "留出相机保持动捕原位姿 · TUM RGB-D Benchmark · CC BY 3.0", font=small, fill="#b4bfc5")
        panel.save(output / f"{index:02d}.png")
        sequence.append(dict(start_seconds=index*4, duration_seconds=4, survey_frame=frame, mode=layer,
                             source_sha256=digest(view)))
    video = output / "tum_3dgs_progress.mp4"
    command = [str(ffmpeg), "-v", "error", "-framerate", "1/4", "-i", str(output / "%02d.png"),
               "-vf", "fps=24", "-c:v", "libx264", "-threads", "3",
               "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    subprocess.run(command, check=True)
    probe = json.loads(subprocess.check_output([str(ffprobe), "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=codec_name,width,height,nb_read_frames,r_frame_rate:format=duration", "-of", "json", str(video)]))
    stream = probe["streams"][0]
    if int(stream["nb_read_frames"]) != len(sequence)*4*24 or (stream["width"], stream["height"]) != (1280, 720):
        raise ValueError("Video did not fully decode with the planned geometry and duration")
    dump(output / "progress_video_receipt.json", {
        "video": video.name, "sha256": digest(video), "decoded": probe, "shots": sequence, "encode_argv": command,
        "kind": "Edited fixed-camera RGB and depth comparison, using saved sensor and render witnesses"
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gallery", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("ffmpeg", type=Path)
    parser.add_argument("ffprobe", type=Path)
    parser.add_argument("font", type=Path)
    args = parser.parse_args()
    run(args.gallery, args.output, args.ffmpeg, args.ffprobe, args.font)
