"""Create offline comparisons, replay assets and progress video for T3."""

import argparse
import csv
from html import escape
import json
from pathlib import Path
import shutil
from string import Template
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from recon.io.common import dump
from recon.io.ply import point_vertices, read_ply, write_ply
from scripts.phase9.t3.render_holdouts import read_json
from scripts.phase9.t3.score_holdouts import GEOMETRY_STRIDE
from scripts.phase9.visual.input_data import backproject, digest


TABLE = ("psnr_db", "ssim", "lpips_alex", "depth_common_p50_m", "depth_common_p90_m", "depth_own_coverage", "normal_common_p50_deg")
FORMATS = (".2f", ".3f", ".3f", ".2f", ".2f", ".2%", ".2f")
LAYERS = ("rgb", "roi", "depth", "error")
VIEWER_URL = "viewer/?manifest=/T2/scene.json,/T3/scene.json&guided=1&quality=high"
VISIBLE_URL = "viewer/?manifest=/T2/visible_scene.json,/T3/visible_scene.json&guided=1&quality=high"


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def ordered_witnesses(evaluation, config, rows, split):
    ids = evaluation["new_holdout_ids"] if split == "extra" else evaluation["legacy_holdout_ids"]
    result = {ids[n]: "固定见证" for n in config["witness_holdout_ordinals"]}
    for row in rows:
        for key, label in (("worst_psnr_frame", "最低 PSNR"), ("worst_depth_p90_frame", "最高深度 P90")):
            index = int(row[key])
            result[index] = "、".join(filter(None, (result.get(index), f"{row['arm']} {label}")))
    if split == "extra":
        index = evaluation["worst_relative_psnr_extra_frame"]
        result[index] = "、".join(filter(None, (result.get(index), "T3 相对 T2 最大 PSNR 下降")))
    return result


def write_gallery(output, score, evaluation, config, portable):
    template = Template(Path(__file__).with_name("gallery.html").read_text())
    per_frame = {(r["split"], int(r["frame_id"]), r["arm"]): r for r in read_rows(score / "per_frame.csv")}
    summary = read_rows(score / "metrics.csv")
    options = {}
    for split, ids in (("extra", evaluation["new_holdout_ids"]), ("legacy", evaluation["legacy_holdout_ids"])):
        rows = [r for r in summary if r["split"] == split]
        witnesses = ordered_witnesses(evaluation, config, rows, split)
        frames = {}
        gallery = output / "frames" / split
        if portable:
            gallery.mkdir(parents=True)
        for index in sorted(witnesses if portable else ids):
            a = per_frame[split, index, "T2"]
            b = per_frame[split, index, "T3"]
            frames[f"{index:03d}"] = dict(label=witnesses.get(index, f"RGB {a['rgb_s']} s"),
                                           psnr=f"{float(a['psnr_db']):.2f} / {float(b['psnr_db']):.2f}",
                                           support=f"{int(a['depth_common_n']):,}")
            if portable:
                for layer in LAYERS:
                    name = f"{index:03d}_{layer}.webp"
                    shutil.copy2(score / "frames" / split / name, gallery / name)
        table = []
        for row in rows:
            values = [format(float(row[key]) * (100 if key.endswith("_m") else 1), spec)
                      for key, spec in zip(TABLE, FORMATS, strict=True)]
            table.append("<tr><th scope=\"row\">" + escape(row["arm"]) + "</th>" +
                         "".join(f"<td>{value}</td>" for value in values) + "</tr>")
        common, valid = int(rows[0]["depth_common_n"]), int(rows[0]["depth_measured_pixels"])
        options[split] = dict(frames=frames, initial=f"{ids[config['witness_holdout_ordinals'][0]]:03d}",
                              table="".join(table),
                              support=f"320 × 240 · 共同深度支持 {common:,} / {valid:,} 个 Kinect 有效像素。")
    viewer = (f'<h2>三维重开</h2><p class="links"><a href="{VIEWER_URL}">完整 SH3 与初始化点云</a>'
              f'<a href="{VISIBLE_URL}">完整 SH3 与本轮可见深度点云</a></p>'
              '<p>经本地 HTTP 打开三维入口。切换 T2 和 T3，按 W 移动，按 V 切到点云。</p>')
    if portable:
        viewer = "<p>完整 182 个机位和三维重开方式见同目录的复现记录。</p>"
    outcomes = evaluation["primary_gates"].values()
    passes = sum(gate["pass_gate"] for gate in outcomes)
    content = template.substitute(initial=options["extra"]["initial"], viewer=viewer,
                                  decision=f"新增留出冻结门通过 {passes} / {len(outcomes)} 项。高斯运动候选为 {evaluation['gaussian_motion_candidate']}。",
                                  data=json.dumps(options, ensure_ascii=False).replace("<", "\\u003c"))
    (output / "index.html").write_text(content, encoding="utf-8")
    for name in ("metrics.csv", "time_blocks.csv", "per_frame.csv", "paired_deltas.csv", "paired_per_frame.csv", "evaluation.json"):
        shutil.copy2(score / name, output / name)


def export_visible_cloud(path, renders, frozen, report):
    width, height = report["plate_resolution"]
    stride = np.s_[::GEOMETRY_STRIDE, ::GEOMETRY_STRIDE]
    rays = backproject(width, height, np.array(report["intrinsics"]))[stride]
    with np.load(frozen / "survey.npz", allow_pickle=False) as data:
        poses = data["rgb_c2w"]
    points, colors = [], []
    low, high = report["measured_depth_range_m"]
    ids = report["new_holdout_ids"]
    for index in ids:
        with np.load(renders / "extra" / f"{index:03d}.npz", allow_pickle=False) as data:
            depth, alpha, rgb = (data[key][stride] for key in ("depth", "alpha", "rgb"))
        good = (depth >= low) & (depth <= high) & (alpha >= report["prediction_alpha_min"])
        view = rays[good] * depth[good, None]
        pose = poses[index]
        points.append(view @ pose[:3, :3].T + pose[:3, 3])
        colors.append(rgb[good])
    xyz, rgb = np.concatenate(points), np.concatenate(colors)
    voxel_m = .025
    _, inverse = np.unique(np.floor(xyz / voxel_m).astype(np.int32), axis=0, return_inverse=True)
    count = np.bincount(inverse)
    xyz_avg = np.stack([np.bincount(inverse, weights=axis)/count for axis in xyz.T], axis=1)
    rgb_avg = np.stack([np.bincount(inverse, weights=axis)/count for axis in rgb.T], axis=1)
    vertices = point_vertices(xyz_avg, rgb_avg)
    write_ply(path, vertices)
    if not np.array_equal(read_ply(path), vertices):
        raise ValueError("Visible depth point cloud failed PLY readback")
    return dict(render_cameras=len(ids), projected_points=len(xyz), voxel_points=len(vertices), voxel_m=voxel_m,
                sampling_stride_px=GEOMETRY_STRIDE, alpha_min=report["prediction_alpha_min"], z_range_m=[low, high],
                metric_world=True, source="Model expected optical z and rendered RGB, unfiltered by Kinect measurements",
                sha256=digest(path))


def encode_video(output, score, evaluation, config, ffmpeg, ffprobe, font):
    shots = output / "video_shots"
    shots.mkdir()
    ids = evaluation["new_holdout_ids"]
    witness = [ids[n] for n in config["witness_holdout_ordinals"]]
    t3 = next(row for row in read_rows(score / "metrics.csv") if row["split"] == "extra" and row["arm"] == "T3")
    worst_rgb = int(t3["worst_psnr_frame"])
    worst_geo = int(t3["worst_depth_p90_frame"])
    plan = [(witness[0], "rgb", "RGB 同机位对照"),
            (witness[1], "roi", "中心区域放大"), (witness[2], "depth", "Kinect 与预测光轴深度"),
            (witness[3], "error", "相同像素上的光轴深度误差"), (witness[4], "rgb", "采集末段固定机位"),
            (worst_rgb, "rgb", "T3 最低 PSNR"), (worst_geo, "error", "T3 最高共同深度 P90")]
    title = ImageFont.truetype(str(font), 41)
    sub = ImageFont.truetype(str(font), 25)
    small = ImageFont.truetype(str(font), 19)
    notes = {"rgb": "全图比较", "roi": "固定中心区域，2 倍显示", "depth": "光轴深度 0.5–6 m，黑色表示缺少支持",
             "error": "共同掩码的绝对误差 0–30 cm，超过 30 cm 颜色饱和"}
    witnesses = []
    for n, (frame, layer, label) in enumerate(plan):
        path = score / "frames" / "extra" / f"{frame:03d}_{layer}.webp"
        panel = Image.new("RGB", (1280, 720), "#132923")
        draw = ImageDraw.Draw(panel)
        draw.text((32, 68), "TUM Freiburg1 Room · T0 / T2 / T3", font=title, fill="#f1f5f2")
        draw.text((32, 140), f"新增留出 {frame:03d} · {label}", font=sub, fill="#b3e8cc")
        with Image.open(path) as image:
            panel.paste(image.convert("RGB"), (0, (720-image.height)//2))
        draw.text((32, 550), notes[layer], font=sub, fill="#e4f0e8")
        draw.text((32, 608), "TUM RGB-D Benchmark Freiburg1 Room · CC BY 3.0", font=small, fill="#b3e8cc")
        panel.save(shots / f"{n:02d}.png")
        witnesses.append(dict(start_s=n*4, duration_s=4, frame=frame, layer=layer, plate_sha256=digest(path)))
    video = output / "t3_progress.mp4"
    command = [str(ffmpeg), "-v", "error", "-framerate", "1/4", "-i", str(shots / "%02d.png"),
               "-vf", "fps=24", "-c:v", "libx264", "-threads", "3", "-crf", "19", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(video)]
    subprocess.run(command, check=True)
    probe = json.loads(subprocess.check_output([str(ffprobe), "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=codec_name,width,height,nb_read_frames,r_frame_rate:format=duration", "-of", "json", str(video)]))
    stream = probe["streams"][0]
    if int(stream["nb_read_frames"]) != len(plan)*4*24 or [stream["width"], stream["height"]] != [1280, 720]:
        raise ValueError("Progress video frame count or dimensions do not match the plan")
    dump(output / "progress_video_receipt.json", dict(video=video.name, sha256=digest(video), decoded=probe,
                                                        shots=witnesses, encode_argv=command))


def run(score, output, portable, base, frozen, models, renders, ffmpeg, ffprobe, font):
    evaluation, config = read_json(score / "evaluation.json"), read_json(base)
    output.mkdir(parents=True)
    portable.mkdir()
    (output / "frames").symlink_to((score / "frames").resolve(), target_is_directory=True)
    (output / "viewer").symlink_to(Path("viewer").resolve(), target_is_directory=True)
    receipt = {}
    for arm, model, render in zip(("T2", "T3"), models, renders, strict=True):
        folder = output / arm
        folder.mkdir()
        scene = read_json(model / "scene.json")
        for name in ("scene.json", scene["preferred_model"]["path"], scene["cloud"], scene["cameras"]):
            (folder / name).symlink_to((model / name).resolve())
        receipt[arm] = export_visible_cloud(folder / "visible_depth.ply", render, frozen, evaluation)
        scene["cloud"] = "visible_depth.ply"
        dump(folder / "visible_scene.json", scene)
        receipt[arm]["visible_scene_sha256"] = digest(folder / "visible_scene.json")
    dump(output / "viewer_receipt.json", dict(full_sh=VIEWER_URL, visible_depth=VISIBLE_URL, model_clouds=receipt))
    write_gallery(output, score, evaluation, config, False)
    write_gallery(portable, score, evaluation, config, True)
    encode_video(output, score, evaluation, config, ffmpeg, ffprobe, font)
    shutil.copy2(output / "t3_progress.mp4", portable / "t3_progress.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("score", "output", "portable", "base", "frozen", "ffmpeg", "ffprobe", "font"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--models", nargs=2, type=Path, required=True)
    parser.add_argument("--renders", nargs=2, type=Path, required=True)
    args = parser.parse_args()
    run(args.score, args.output, args.portable, args.base, args.frozen, args.models, args.renders,
        args.ffmpeg, args.ffprobe, args.font)
