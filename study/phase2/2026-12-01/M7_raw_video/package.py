#!/usr/bin/env python3
"""Reopen the exported Windsor assets, verify frame lineage, and build a local review."""

import argparse
import csv
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import open3d as o3d
from scipy.ndimage import convolve1d

from recon.io.common import digest, dump
from recon.io.ply import read_ply


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]


def load(path):
    return json.loads(path.read_text())


def table(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def three_dimensional(records):
    return np.stack([records[axis] for axis in ("x", "y", "z")], axis=1)


def png_scores(image, target):
    x, y = image.astype(np.float64) / 255, target.astype(np.float64) / 255
    weights = np.exp(-.5 * np.square(np.arange(-5, 6) / 1.5))
    weights /= weights.sum()

    def window(array):
        filtered = convolve1d(convolve1d(array, weights, axis=0), weights, axis=1)
        return filtered[5:-5, 5:-5]

    u, v = window(x), window(y)
    var_x, var_y, covariance = window(x * x) - u * u, window(y * y) - v * v, window(x * y) - u * v
    ssim = ((2 * u * v + .01 ** 2) * (2 * covariance + .03 ** 2)
            / ((u * u + v * v + .01 ** 2) * (var_x + var_y + .03 ** 2)))
    return float(-10 * np.log10(np.mean(np.square(x - y)))), float(ssim.mean())


def verify(root):
    asset, camera = root / "asset", root / "prepared"
    export = asset / "export"
    source = load(root / "source_manifest.json")
    if source["sha256"] != digest(Path(source["source_file"])):
        raise ValueError("Source bytes differ at final readback")
    split = load(camera / "selection.json")
    training, holdout = set(split["train_frame_ids"]), set(split["holdout_frame_ids"])
    train_identity = load(asset / "train/identity.json")
    fusion = load(root / "fusion/report.json")
    windows = load(Path(fusion["depth_source"]) / "windows.json")
    if (training != set(windows["train_rgb_frame_ids"]) or holdout != set(windows["excluded_evaluation_frame_ids"])
            or training & holdout or set(train_identity["train_ids"]) != training or set(train_identity["dev_ids"]) != holdout
            or fusion["training_depth_slots"] != len(training) or fusion["evaluation_rgb_in_depth"] != 0):
        raise ValueError("Frozen split differs in model, depth, or Gaussian training")
    train_stats = load(asset / "train/train_stats.json")
    with np.load(asset / "train/train_visits.npz", allow_pickle=False) as visits:
        actual_ids = set(visits["frame_ids"].tolist())
        updates = int(visits["visits"].sum())
    if (train_identity["schedule"]["steps"] != 2000 or train_stats["completed_steps"] != 2000
            or updates != 2000 or actual_ids != training or train_stats["train_frames"] != len(training)):
        raise ValueError("Training data receipt differs from the planned 2,000 updates")
    owners = {fid: row["id"] for row in windows["windows"] for fid in row["new"]}
    if set(owners) != training or sum(len(row["new"]) for row in windows["windows"]) != len(owners):
        raise ValueError("Windsor training frames need one and only one depth owner")
    with np.load(camera / "cameras.npz", allow_pickle=False) as prepared, np.load(export / "cameras.npz", allow_pickle=False) as exported:
        for key in ("timestamp_ns", "frame_ids", "c2w", "K", "resolution"):
            if not np.array_equal(prepared[key], exported[key]):
                raise ValueError(f"Exported camera field {key} differs from the frozen input")
        frame_ids = prepared["frame_ids"].tolist()
    cache = root / "fusion/cache"
    with np.load(cache / "frames.npz", allow_pickle=False) as data:
        if data["frame_ids"].tolist() != frame_ids:
            raise ValueError("Fusion slot identity or ordering changed")
    held = [i for i, f in enumerate(frame_ids) if f in holdout]
    good = np.load(cache / "good.npy", mmap_mode="r")
    d = np.load(cache / "depth_m.npy", mmap_mode="r")
    if np.any(good[held]) or np.any(d[held]):
        raise ValueError("Held-out frame contains a fusion depth prior")
    independent = {int(r["frame_id"]): r for r in table(asset / "evaluation/ply/views.csv")}
    before = {int(r["frame_id"]): r for r in table(asset / "evaluation/final/views.csv")}
    if set(independent) != holdout or set(before) != holdout:
        raise ValueError("Fixed-view evaluation and PLY reread missed a holdout")
    lineage = table(root / "frame_manifest.csv")
    psnr_error, ssim_error, checked = [], [], []
    cv2.setNumThreads(1)
    for row in lineage:
        fid = int(row["frame_id"])
        if digest(Path(row["sfm_rgb"])) != row["sfm_rgb_sha256"]:
            raise ValueError("Source JPEG digest changed")
        if row["registered"] == "True" and digest(Path(row["prepared_rgb"])) != row["prepared_rgb_sha256"]:
            raise ValueError("Prepared JPEG digest changed")
        row.update(vggt_depth_window=owners.get(fid), evaluation_psnr=None, evaluation_ssim=None,
                   independent_png_psnr=None, independent_png_ssim=None)
        if fid in holdout:
            png = cv2.imread(str(asset / f"evaluation/ply/{fid}.png"))
            raw = cv2.imread(row["prepared_rgb"])
            if png is None or raw is None:
                raise FileNotFoundError(f"Cannot reread evaluation PNG or RGB for {fid}")
            height, width = png.shape[:2]
            gt = cv2.resize(raw, (width, height), interpolation=cv2.INTER_AREA)
            psnr, ssim = png_scores(png, gt)
            view = independent[fid]
            if int(view["valid_pixels"]) != width * height or int(view["ssim_centers"]) != (width - 10) * (height - 10):
                raise ValueError("Full-raster score domain changed")
            psnr_error.append(abs(psnr - float(view["psnr"])))
            ssim_error.append(abs(ssim - float(view["ssim"])))
            checked.append(fid)
            row.update(evaluation_psnr=float(view["psnr"]), evaluation_ssim=float(view["ssim"]),
                       independent_png_psnr=psnr, independent_png_ssim=ssim)
    if set(checked) != holdout or max(psnr_error) >= .03 or max(ssim_error) >= .003:
        raise ValueError("Independent quantized PNG scores exceed the expected agreement with float scoring")
    lineage_path = root / "frame_lineage.csv"
    with lineage_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(lineage[0]))
        writer.writeheader()
        writer.writerows(lineage)
    scene = load(export / "scene.json")
    if scene["name"] != "Windsor silo" or scene["units"] != "arbitrary" or scene["preferred_model"]["sh_degree"] != 3:
        raise ValueError("Scene title, geometry units, or SH declaration is incorrect")
    splats = read_ply(export / "gaussians.ply")
    cloud = three_dimensional(read_ply(export / "cloud.ply"))
    fuse = three_dimensional(read_ply(root / "fusion/fused.ply"))
    if (not np.array_equal(cloud, fuse) or len(cloud) != fusion["points"] or len(splats) != scene["gaussian_count"]
            or any(f"f_rest_{n}" not in splats.dtype.names for n in range(45))
            or any(not np.isfinite(splats[field]).all() for field in splats.dtype.names)):
        raise ValueError("Exported cloud or full Gaussian property count differs")
    for name in ("surface.ply", "collision.obj"):
        mesh = o3d.io.read_triangle_mesh(str(asset / "surface" / name))
        if not len(mesh.triangles) or not np.isfinite(np.asarray(mesh.vertices)).all():
            raise ValueError(f"Independent reloaded mesh {name} invalid")
        if len(mesh.triangles) != load(asset / "surface/asset.json")["reloaded_collision"]["triangles"]:
            raise ValueError("Independent reloaded mesh triangle count differs from receipt")
    reload = load(asset / "evaluation/ply/reload.json")
    if reload["source_sha256"] != digest(export / "gaussians.ply"):
        raise ValueError("Fixed evaluation did not use the reopened final PLY")
    web = load(export / "web-assets.json")
    if web["high"]["gaussians"] != len(splats) or web["high"]["sha256"] != digest(export / "high.spz"):
        raise ValueError("High web tier is not the complete final Gaussian population")
    paths = [export / name for name in ("cameras.npz", "gaussians.ply", "cloud.ply", "scene-web.json", "high.spz")]
    paths += [asset / "surface" / name for name in ("surface.ply", "collision.obj")]
    paths += [asset / "video/walkthrough.mp4", lineage_path]
    result = {"scene": "Windsor silo", "pointcloud_vertices": len(cloud), "gaussian_vertices": len(splats),
              "collision_triangles": len(mesh.triangles), "registered": len(frame_ids), "selected": len(lineage),
              "train": len(training), "holdout": len(holdout), "fixed_view_ids": sorted(holdout), "training_updates": updates,
              "independent_png_float_psnr_max_disagreement_db": max(psnr_error),
              "independent_png_float_ssim_max_disagreement": max(ssim_error), "reloaded_ply_vs_checkpoint": reload,
              "frozen_holdout_empty_depth_slots": len(held), "evaluation_depth_rgb_count": 0,
              "web_high_count": web["high"]["gaussians"], "files": {str(p.relative_to(root)): digest(p) for p in paths}}
    dump(root / "independent_readback.json", result)
    return result


def build_site(root, readback):
    showcase = root / "showcase"
    showcase.mkdir()
    asset = root / "asset"
    for name in ("export", "surface", "video"):
        (showcase / name).symlink_to(Path("..") / "asset" / name, target_is_directory=True)
    (showcase / "review").symlink_to("../asset/evaluation/ply", target_is_directory=True)
    (showcase / "source_views.jpg").symlink_to("../extract/first_middle_last.jpg")
    (showcase / "depth-fusion.png").symlink_to("../fusion/depth-fusion.png")
    shutil.copytree(REPO / "viewer", showcase / "viewer", ignore=shutil.ignore_patterns("__pycache__", "node_modules"))
    view = load(asset / "evaluation/ply/summary.json")
    videos = load(asset / "video/report.json")
    pairs = "".join(f'<figure><img src="review/{entry["frame_id"]}-pair.jpg" alt="{label}留出帧的原图、重开渲染与误差">'
                    f'<figcaption>{label} · 原始帧 {entry["frame_id"]} · {entry["psnr"]:.2f} dB</figcaption></figure>'
                    for label, entry in (("最低 PSNR", view["worst"]), ("中位 PSNR", view["middle"])))
    markup = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Windsor silo 三维重建</title>
<style>
:root{{color-scheme:light;background:#f5f4ee;color:#1f2c25;font:16px/1.65 system-ui,sans-serif}}
main{{max-width:1024px;margin:auto;padding:3rem 1.4rem}} h1{{font-size:clamp(2.7rem,9vw,6rem);line-height:1.05;margin:.3em 0}}
h2{{margin-top:2.1rem}} .actions{{display:flex;flex-wrap:wrap;gap:0.75rem;margin:1.2rem 0 2rem}}
a{{color:#165c4a}} .viewer{{padding:.5rem 1rem;color:white;background:#205d49;border-radius:5px;text-decoration:none}}
img,video{{display:block;width:100%;background:#213028;border-radius:7px}} figure{{margin:1rem 0}} figcaption{{font-size:.91rem}}
</style><main>
<h1>Windsor silo</h1><p>从原始无人机视频重建。{readback['registered']} / {readback['selected']} 张选帧完成相机注册，训练 {readback['train']} 张，固定留出 {readback['holdout']} 张。</p>
<div class="actions"><a class="viewer" href="viewer/index.html?manifest=/export/scene-web.json&amp;quality=high&amp;capture=1">打开交互模型</a>
<a href="viewer/index.html?manifest=/export/scene-web.json&amp;quality=medium&amp;capture=1&amp;allowSoftware=1">软件渲染预览</a>
<a href="export/gaussians.ply">完整 Gaussian PLY</a><a href="export/cloud.ply">点云 PLY</a>
<a href="surface/surface.ply">表面 PLY</a><a href="surface/collision.obj">碰撞 OBJ</a></div>
<figure><img src="source_views.jpg" alt="开头、中间和末尾的三个真实选帧"><figcaption>原始视频的三个 PTS 分箱与实际入选帧</figcaption></figure>
<h2>重开模型漫游</h2><video controls preload="metadata" src="video/walkthrough.mp4"></video>
<p>共 {videos['seconds']:.0f} 秒。末段是相对重建轨迹的侧移探索。场景使用任意工作单位。</p>
<h2>固定留出图</h2><p>重开导出 PLY 后的平均 PSNR 为 {view['metrics']['psnr']['mean']:.2f} dB。图中从左至右为固定相机原图、重开渲染与颜色误差。</p>{pairs}
<h2>深度与表面</h2><figure><img src="depth-fusion.png" alt="深度置信和融合过滤对照"></figure>
<figure><img src="surface/raycast.jpg" alt="从固定相机向重开 OBJ 射线检测的表面覆盖"><figcaption>原图与重开网格首个射线交点</figcaption></figure>
</main></html>'''
    (showcase / "index.html").write_text(markup, encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    root = a.root.resolve(strict=True)
    summary = verify(root)
    build_site(root, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
