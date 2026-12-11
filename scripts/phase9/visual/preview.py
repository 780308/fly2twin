"""Build a local fixed-camera gallery and stage the existing WebGL Gaussian viewer."""

import argparse
import csv
from html import escape
import json
from pathlib import Path
import shutil

from recon.io.common import dump


def page(score, output):
    report = json.loads((score / "evaluation.json").read_text())
    with (score / "metrics.csv").open(newline="") as stream:
        scores = list(csv.DictReader(stream))
    pixels = f'{int(scores[0]["depth_common_n"]):,} / {int(scores[0]["depth_measured_pixels"]):,}'
    cards = []
    for frame, note in report["frames_for_preview"].items():
        label = f"{int(frame):03d} · {note.replace('持出', '留出')}"
        cards.append(f'<option value="{int(frame):03d}">{escape(label)}</option>')
    body = []
    for row in scores:
        body.append("<tr>" + "".join(f"<td>{value}</td>" for value in (
            row["arm"], f'{float(row["psnr_db_mean"]):.2f}', f'{float(row["ssim_mean"]):.3f}',
            f'{float(row["lpips_alex_mean"]):.3f}', f'{float(row["depth_common_p50_m"])*100:.2f}',
            f'{float(row["normal_common_p50_deg"]):.2f}')) + "</tr>")
    (output / "index.html").write_text(f"""<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TUM Freiburg1 Room · 固定视角对照</title><link rel="icon" href="data:,">
<style>
:root{{color-scheme:dark;font-family:system-ui,sans-serif;background:#13171b;color:#f0f2f4}}
main{{max-width:1280px;margin:auto;padding:clamp(16px,4vw,48px)}}
h1{{font-weight:620;line-height:1.15;letter-spacing:-.03em;margin-top:0}}
a{{color:#b7e9f3}} p,caption{{line-height:1.65;color:#c4cdd4}} label{{margin-right:1rem;display:inline-block}}
select{{background:#202830;color:inherit;border:1px solid #59636e;font:inherit;padding:.35rem .6rem;margin-left:.4rem}}
img{{width:100%;display:block;margin-top:1rem}} table{{border-collapse:collapse;margin:1.3rem 0;width:100%;text-align:right}}
caption{{text-align:left;margin-bottom:.5rem}} td,th{{padding:.5rem;border-bottom:1px solid #404850}}
td:first-child,th:first-child{{text-align:left}} .scroll{{overflow:auto}}
@media(max-width:650px){{label{{margin-bottom:.5rem}}img{{min-width:640px}}}}
</style></head>
<body><main>
<h1>TUM Freiburg1 Room</h1>
<p>同一动捕机位查看 RGB、中心细节和光轴深度。T0 为彩色 TSDF，T1 为 RGB 高斯，T2 为 RGB-D 高斯。</p>
<label>相机<select id="frame">{''.join(cards)}</select></label>
<label>比较<select id="display"><option value="rgb">RGB</option><option value="roi">中心区域 · 2 倍</option><option value="depth">深度 · 0.5–6 米</option></select></label>
<div class="scroll"><img id="panel" src="frames/047_rgb.webp" alt="原图、T0、T1 和 T2 四列对照"></div>
<p id="detail">从左到右为原图、T0、T1 和 T2。深度图黑色表示该像素缺少支持。</p>
<div class="scroll"><table><caption>91 张留出相机 · 320 × 240 · 共同深度支持 {pixels} 像素</caption>
<thead><tr><th>模型</th><th>PSNR (dB)</th><th>SSIM</th><th>LPIPS</th><th>深度误差 P50 (cm)</th><th>法线角差 P50 (°)</th></tr></thead>
<tbody>{''.join(body)}</tbody></table></div>
<p><a href="metrics.csv" download>下载汇总指标</a> · <a href="heldout_per_frame.csv" download>下载逐帧指标</a></p>
<p>场景使用 TUM RGB-D Benchmark Freiburg1 Room，由 J. Sturm 等人采集，按 CC BY 3.0 分发。 <a href="https://cvg.cit.tum.de/data/datasets/rgbd-dataset">数据集</a></p>
</main>
<script>
const frame = document.querySelector('#frame');
const display = document.querySelector('#display');
const panel = document.querySelector('#panel');
function show() {{ panel.src = 'frames/' + frame.value + '_' + display.value + '.webp'; }}
frame.addEventListener('change', show); display.addEventListener('change', show);
</script>
</body></html>
""", encoding="utf-8")


def run(score, output, t1, t2):
    output.mkdir(parents=True)
    shutil.copytree(score / "frames", output / "frames")
    for name in ("metrics.csv", "heldout_per_frame.csv", "evaluation.json"):
        shutil.copy2(score / name, output / name)
    page(score, output)
    viewer = Path("viewer").resolve()
    for name, target in (("viewer", viewer), ("T1", t1.resolve()), ("T2", t2.resolve())):
        (output / name).symlink_to(target, target_is_directory=True)
    dump(output / "viewer_routes.json", {
        "fixed_view_gallery": "/index.html",
        "interactive_full_sh": "/viewer/?manifest=/T1/scene.json,/T2/scene.json&guided=1&quality=high",
        "geometry_source": "T1/T2 point sets are initialization clouds. Use the scored Phase VIII TSDF for surfaces."
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("t1_export", type=Path)
    parser.add_argument("t2_export", type=Path)
    args = parser.parse_args()
    run(args.score, args.output, args.t1_export, args.t2_export)
