"""Publish paired fixed-camera renderings from completed OFF/ON experiments."""
import argparse
import csv
import html
import json
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np

from recon.io.common import digest, dump, load_json


EXPERIMENTS = (
    ("counter", "20261128_v1", "20261128_revisit_on", "Counter"),
    ("s20", "20261128_v1", "20261128_revisit_on", "S20 首轮"),
    ("s20", "20261128_coverage", "20261128_coverage_on", "S20 补覆盖"),
)


def load_arm(run, arm):
    identity = load_json(run / "train/run_identity.json")
    summary = load_json(run / "evaluation/summary.json")
    config = load_json(run / "train/config.json")
    model = run / "export/gaussians.ply"
    if (identity["arm"] != arm or summary["ply_sha256"] != digest(model)
            or identity["input_sha256"] != digest(run / "input/views.json")
            or identity["geometry_sha256"] != digest(run / "geometry" / arm / "initial.npz")):
        raise ValueError(f"Input or model identity mismatch in {run}")
    with (run / "evaluation/per_view.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    by_id = {int(row["id"]): row for row in rows}
    if len(by_id) != len(rows) or len(rows) != summary["views"]:
        raise ValueError(f"Evaluation frame count mismatch in {run}")
    return identity, summary, config, by_id


def compare(off, on, directory):
    oi, os, oc, old = load_arm(off, "off")
    ni, ns, nc, new = load_arm(on, "on")
    for key in ("input_sha256", "steps", "seed_cap", "actual_seeds", "resolution", "normalization_scope"):
        if oi[key] != ni[key]:
            raise ValueError(f"Unmatched {key} in {on}")
    if oc != nc or set(old) != set(new):
        raise ValueError(f"Different training settings or evaluation set in {on}")
    views = load_json(off / "input/views.json")
    test = {int(row["id"]): row for row in views if row["split"] == "test"}
    if set(test) != set(old):
        raise ValueError("Evaluation does not match frozen cameras")
    directory.mkdir(parents=True, exist_ok=True)
    pairs = []
    for fid, row in old.items():
        other = new[fid]
        for key in ("name", "valid_pixels", "ssim_centers", "eval_pixels"):
            if row[key] != other[key]:
                raise ValueError(f"Different valid domain {off} frame {fid}")
        a, b = (cv2.imread(str(folder / "evaluation/render" / f"{fid}.png")) for folder in (off, on))
        source = cv2.imread(test[fid]["image"])
        if source is None or a is None or b is None or a.shape != b.shape:
            raise ValueError(f"Missing or incompatible image for {fid}")
        source = cv2.resize(source, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
        filename = f"{fid}.jpg"
        if not cv2.imwrite(str(directory / filename), np.hstack((source, a, b))):
            raise OSError(directory / filename)
        result = dict(id=fid, name=row["name"], image=directory.name + "/" + filename,
                      valid_pixels=int(row["valid_pixels"]))
        for metric in ("psnr", "ssim"):
            before, after = float(row[metric]), float(other[metric])
            result.update({f"off_{metric}": before, f"on_{metric}": after, f"delta_{metric}": after-before})
        pairs.append(result)
    stats = {}
    for metric in ("psnr", "ssim"):
        diffs = [r[f"delta_{metric}"] for r in pairs]
        stats[metric] = dict(off=os[f"mean_{metric}"], on=ns[f"mean_{metric}"],
                             mean_delta=mean(diffs), median_delta=median(diffs),
                             improved=sum(d > 0 for d in diffs), views=len(diffs))
    with (directory / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    return dict(pairs=pairs, stats=stats, off_model=os["ply_sha256"], on_model=ns["ply_sha256"],
                off_gaussians=os["model_points"], on_gaussians=ns["model_points"],
                input_sha256=oi["input_sha256"])


def publish(workspace):
    output = workspace / "progress/revisit"
    reports = {}
    sections = []
    for scene, off, on, label in EXPERIMENTS:
        key = f"{scene}-{off}"
        report = compare(workspace / scene / off, workspace / scene / on, output / key)
        reports[key] = report
        psnr, ssim = report["stats"]["psnr"], report["stats"]["ssim"]
        rows = sorted(report["pairs"], key=lambda r: r["off_psnr"])
        options = "".join(f'<option value="{r["id"]}">{html.escape(r["name"])} · '
                          f'{r["off_psnr"]:.2f} → {r["on_psnr"]:.2f} dB</option>' for r in rows)
        sections.append(f"""<section><h2>{label}</h2>
<p>平均 PSNR {psnr['off']:.2f} → {psnr['on']:.2f} dB，平均 SSIM {ssim['off']:.4f} → {ssim['on']:.4f}。
{psnr['improved']}/{psnr['views']} 个视角的 PSNR 上升，配对差值中位数为 {psnr['median_delta']:+.3f} dB。</p>
<label>固定相机 <select data-dir="{key}">{options}</select></label>
<figure><img src="{rows[0]['image']}" alt="{label} 固定相机原图与关闭、开启回访的渲染">
<figcaption><span>原图</span><span>关闭回访</span><span>开启回访</span></figcaption></figure>
<a href="{key}/paired.csv">下载 {len(rows)} 帧逐项指标</a></section>""")
    dump(output / "summary.json", reports)
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>回访校正对照 · Fly2Twin</title><style>
body{max-width:1050px;margin:0 auto;padding:28px 18px;background:#101714;color:#ebf3ea;font:16px/1.65 system-ui,sans-serif}
a{color:#bde19d}section{padding:1em 0 2em;border-top:1px solid #576658}h1,h2{line-height:1.25}
figure{margin:1em 0}img{display:block;width:100%}figcaption{display:grid;grid-template-columns:repeat(3,1fr);text-align:center}
select{background:#202f27;color:white;padding:6px;border:1px solid #657569;border-radius:4px;max-width:100%}</style>
<a href="../index.html">返回两场总览</a><h1>跨窗口回访校正的固定视角对照</h1>
<p>每一组共享相机、深度、训练图、评价图与参数，仅切换融合时的回访校正。两侧各抽取 40,000 个种子，训练 2,000 步，从完整 SH3 高斯重新渲染。按关闭侧的 PSNR 从低到高选帧，对照遮挡边缘、远处物体和路面。</p>
<p>每侧各训练一次。两个点云的点集不同，固定随机种子也会选到不同空间位置的点。表中变化包含单次训练的波动。</p>"""
    page += "".join(sections) + """<script>for(const s of document.querySelectorAll('select'))s.addEventListener('change',()=>{
s.closest('section').querySelector('img').src=s.dataset.dir+'/'+s.value+'.jpg';});</script></html>"""
    (output / "index.html").write_text(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    publish(parser.parse_args().workspace.resolve())
