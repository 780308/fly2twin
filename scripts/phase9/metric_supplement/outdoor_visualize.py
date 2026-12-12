"""Build the offline Outdoor1 evidence viewer, readback plots and review video."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BRIDGE = range(941,963)
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
LABELS = {
    "single_sim3": "单一 Sim(3) · 重三角化",
    "segmented_sim3": "分段 Sim(3) · 重三角化",
    "vendor_trajectory": "厂商轨迹 · 初始光轴",
    "vendor_axis_calibrated": "厂商轨迹 · 训练锚点校轴",
    "trajectory_guided_pnp": "轨迹辅助 PnP",
    "historical_map_single": "单一 Sim(3) · 完整历史地图",
    "historical_map_segmented": "分段 Sim(3) · 完整历史地图",
}
STATUS = {
    "scored":"独立回波已读回", "guard_metadata_only":"历史 guard，仅核对元数据",
    "no_registered_visual_frame":"视觉位姿缺失", "no_independent_camera_pose":"缺少独立位姿",
    "no_raw_scans":"缺少原始扫描",
}


def csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def parse_xyz(value):
    return json.loads(value) if value else [np.nan] * 3


def as_float(value):
    return float(value) if value else np.nan


def plot_tracks(run, tracks, pairs):
    fig, axs = plt.subplots(2, 1, figsize=(12, 8), layout="constrained")
    ax = axs[0]
    for name, title, color in [
        ("FAST_LIO_camera_xyz_m", "FAST-LIO camera", "#1a506b"),
        ("single_sim3", "Single Sim(3)", "#b26e1c"),
        ("segmented_sim3", "Segmented Sim(3)", "#289174"),
        ("vendor_axis_calibrated", "Vendor trajectory", "#a665a0"),
    ]:
        values = np.array([parse_xyz(v[name]) for v in tracks.values()])
        ax.plot(values[:,0],values[:,1],lw=1.55,label=title,color=color,alpha=.84)
    a = tracks[941]; b = tracks[962]
    for row, label in [(a, "941"),(b,"962")]:
        lio = parse_xyz(row["FAST_LIO_camera_xyz_m"])
        visual = parse_xyz(row["segmented_sim3"])
        ax.annotate(label, lio[:2], xytext=(-3,11), textcoords="offset points")
        ax.scatter([lio[0],visual[0]], [lio[1],visual[1]], color="#2b3339", s=13)
    ax.axis("equal")
    ax.set(xlabel="FAST-LIO X (m)",ylabel="FAST-LIO Y (m)",title="Original frame sequence 900 to 1080")
    ax.legend(loc="best", ncols=2)
    ax = axs[1]
    ordered = [p for p in pairs if p["pair_group"]=="bridge_all" and p["source_a"]=="left_000941"]
    numbers = np.array([941]+[int(row["source_b"][-6:]) for row in ordered])
    for key,title,color in [
        ("FAST_LIO_cam_translation_m","FAST-LIO camera","#1a506b"),
        ("fixed_RTK_antenna_translation_m","Fixed RTK antenna","#57905b"),
        ("vendor_cam_translation_m","Vendor camera","#a665a0"),
        ("history_scaled_using_late_fit_m","Historical visual (including score-only poses)","#b26e1c"),
    ]:
        y = [0]+[as_float(v[key]) for v in ordered]
        ax.plot(numbers,y,"o-",color=color,label=title,lw=1.5,ms=3.4)
    ax.axvspan(950,953,facecolor="#d77e43",alpha=.16)
    ax.set(xlabel="Original left frame index", ylabel="Displacement from 941 (m)",
           title="Continuous sensor motion across the visual bridge",xticks=[941,945,950,953,957,962])
    ax.legend(ncols=2)
    for ax in axs:
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(alpha=.15)
    fig.savefig(run/"trajectory_bridge.png",dpi=150)
    plt.close(fig)


def overlay(run, frame, center):
    name = f"{frame:04d}"
    base = Image.open(run/"frames"/f"pinhole_{name}.webp").convert("RGB").resize((640,640))
    points = Image.new("RGBA",base.size)
    pd = ImageDraw.Draw(points)
    with np.load(run/f"echo_{name}.npz") as f:
        xy = f["pixel_uv"]*.625
        radius = np.linalg.norm(f["xyz"]-center,axis=1)
    colors = np.array([[122,215,121,130],[102,228,216,140],[122,179,255,132],[255,166,100,96]])
    for (x,y),color in zip(xy, colors[np.digitize(radius,[3,8,20])]):
        pd.point((float(x),float(y)),tuple(color))
    aux = Image.alpha_composite(base.convert("RGBA"),points).convert("RGB")
    aux.save(run/"frames"/f"echo_{name}.webp",quality=87)
    for arm in ("segmented_sim3","historical_map_segmented"):
        with np.load(run/f"surface_{arm}_{name}.npz") as f:
            e = f["surface_residual_m"]
            visible = np.isfinite(e); xy=f["uv"][visible] * .625; e = e[visible]
        img = base.copy()
        d = ImageDraw.Draw(img)
        colors = np.array([[111,238,161],[255,214,113],[255,108,77]])
        for (x,y),color in zip(xy,colors[np.digitize(e,[.10,.30])]):
            d.ellipse((x-2,y-2,x+2,y+2),fill=tuple(color))
        img.save(run/"frames"/f"residual_{arm}_{name}.webp",quality=87)


def dashboard(run, clocks, pairs, support, surfaces, centers, result):
    rows = {}
    for f in support:
        i = f["frame"]
        row = clocks[i]
        rows[str(i)] = {
            "clock":row, "status":STATUS[f["status"]], "measure":f,
            "surfaces":[s for s in surfaces if int(s["frame"])==i],
            "centres":[s for s in centers if int(s["frame"])==i],
            "group":{"early":"早段","bridge":"桥段","late":"晚段"}[f["group"]],
            "image":row["left_recomputed_pinhole"],
            "echo":f"frames/echo_{i:04d}.webp" if f["status"]=="scored" else "",
        }
    bridge = {}
    for i in BRIDGE:
        candidates = [r for r in pairs if r["pair_group"]=="bridge_all" and
                      r["source_a"]=="left_000941" and r["source_b"]==f"left_{i:06d}"]
        adjacent = [r for r in pairs if r["pair_group"]=="adjacent" and r["source_b"]==f"left_{i:06d}"]
        bridge[str(i)] = {"clock":clocks[i],"from_941":candidates[0] if candidates else {},
                          "prev":adjacent[0] if adjacent else {}}
    data = json.dumps({"holdout":rows,"bridge":bridge,"labels":LABELS},ensure_ascii=False).replace("</","<\\/")
    metrics = result["independent_check_summary"]["segmented_sim3"]["all_12"]
    path = run/"index.html"
    path.write_text("""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Outdoor1 桥接与米制几何</title>
<style>
:root{color-scheme:light;--ink:#14232f;--soft:#e6eceb;--bg:#f4f7f5;--orange:#925019;--dim:#3d5667}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:system-ui,"Noto Sans CJK SC",sans-serif;line-height:1.6}
main{max-width:1180px;margin:auto;padding:40px 22px 56px}h1,h2{line-height:1.18;margin-top:0}h1{font-size:clamp(28px,4vw,44px);margin-bottom:14px}h2{font-size:24px}h3{font-size:16px;color:var(--dim)}
a{color:#005b73}nav{display:flex;gap:18px;flex-wrap:wrap;font-size:14px;margin:18px 0 30px}
section{background:#fff;border:1px solid #dbe5e3;border-radius:9px;padding:22px;margin:24px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(205px,1fr));gap:10px}
.metric{background:#eef4f4;border-left:3px solid #2b7c7f;padding:9px 13px;font-size:14px}.metric strong{display:block;font-size:20px}
section img,video{max-width:100%;height:auto;border-radius:4px;display:block}
table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:6px;text-align:left;border-bottom:1px solid #e3ece9}
label{font-weight:bold;margin-right:12px}select,button,input{font:inherit}select,button{color:var(--ink);padding:6px 10px;border:1px solid #9cafb1;border-radius:5px;background:#fff}
button{cursor:pointer}input[type=range]{width:min(350px,94%);display:block}figure{margin:0}figcaption{font-size:14px;color:var(--dim);margin-bottom:4px}
.hint{color:#3d4c56;font-size:14px}.missing{height:140px;display:grid;place-items:center;background:#eff2f3;color:#334b5c;border-radius:5px}
.exports{display:flex;gap:16px;flex-wrap:wrap}.spread{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
</style></head><body><main>
<h1>Outdoor1 桥接与米制几何</h1>
<p>941 到 962 的原始图像消息连续。视觉主桥缩短，分段恢复了局部轨迹尺度，远处结构仍未通过独立表面检验。</p>
<div class="grid"><div class="metric">941→962 视觉 / FAST-LIO 位移<strong>0.440 / 8.405 m</strong></div><div class="metric">分段中心 P95，FAST-LIO，11/12<strong>""" + f'{metrics["lio_centre_m"]["p95"]:.3f}' + """ m</strong></div><div class="metric">导航验收<strong>BLOCKED</strong></div></div>
<nav><a href="#bridge">941–962 桥接</a><a href="#holdout">12 帧留出</a><a href="#video">补验视频</a><a href="#download">证据文件</a></nav>
<section><h2>原始轨迹与视觉分段</h2><img src="trajectory_bridge.png" alt="原始左目 900–1080 轨迹及从 941 起位移。FAST-LIO、固定 RTK 和厂商轨迹连续，历史视觉位置在桥中突跳">
<p class="hint">历史评分位姿来自独立存放的原评价库。位姿、配对缺失处保留空白。</p></section>
<section id="bridge"><h2>941–962 桥接</h2><div class="spread"><label for="frameBridge">左目原始序号</label><button id="previous" aria-label="前一帧">−</button><button id="next" aria-label="后一帧">+</button><output id="bridgeId">941</output></div>
<input id="frameBridge" aria-label="桥接帧序号" type="range" min="941" max="962" value="941">
<div class="grid" id="bridgeImages"></div><p id="bridgeText" aria-live="polite"></p></section>
<section id="holdout"><h2>12 帧冻结留出</h2><div class="spread"><label for="frames">左目序号</label><select id="frames"></select><label for="methods">结构方法</label><select id="methods"></select></div>
<p id="holdNote" aria-live="polite"></p>
<div class="grid" id="holdImages"></div><p class="hint">独立回波颜色从绿到橙表示测距从近到远。结构残差点的绿、黄、橙分别为 &lt;0.10 m、0.10–0.30 m 与 ≥0.30 m。点只标注有对应关系的区域。</p>
<h3>固定相机中心与旋转</h3><div id="poseTable"></div><h3>独立原始 LiDAR 局部表面</h3><div id="surfaceTable"></div></section>
<section id="video"><h2>补验视频</h2><video controls preload="metadata" src="progress.mp4" aria-label="Outdoor1 桥接及持出几何复查视频"></video></section>
<section id="download"><h2>证据文件</h2><div class="exports"><a href="results.json">运行回执</a><a href="frozen_execution.json">拟合与留出约定</a><a href="frame_clock_inventory.csv">原始相机与时钟</a><a href="pair_inventory.csv">逐对匹配</a><a href="holdout_centres.csv">逐帧中心</a><a href="holdout_chords.csv">逐对弦长</a><a href="surface_by_frame.csv">逐帧表面</a><a href="surface_by_group.json">分组表面</a><a href="surface_support.json">视场支持</a><a href="surface_raw_scans.csv">原始扫描</a></div></section>
<script id="evidence" type="application/json">""" + data + """</script>
<script>
"use strict";
const d=JSON.parse(document.getElementById("evidence").textContent), $=id=>document.getElementById(id);
function number(v,n=3){return v===""||v==null||!Number.isFinite(Number(v))?"—":Number(v).toFixed(n)}
function image(label,path,empty){
  const box=document.createElement("figure"), title=document.createElement("figcaption");title.textContent=label;box.append(title);
  const node=document.createElement(path?"img":"div");if(path){node.src=path;node.alt=label}else{node.className="missing";node.textContent=empty}
  box.append(node);return box
}
function table(where,heads,entries){
  const tab=document.createElement("table");const thead=tab.createTHead();const tr=thead.insertRow();
  for(const h of heads){const cell=document.createElement("th");cell.textContent=h;tr.append(cell)}
  const body=tab.createTBody();for(const row of entries){const line=body.insertRow();for(const el of row)line.insertCell().textContent=el}
  where.replaceChildren(tab)
}
function bridge(){
  const i=$("frameBridge").value,f=d.bridge[i], c=f.clock, p=f.from_941, a=f.prev;
  $("bridgeId").value=i;
  $("bridgeImages").replaceChildren(image("原始左目", c.left_thumb, "此帧仅列账"),image("原始右目", c.right_thumb, "此帧仅列账"));
  $("bridgeText").textContent=`相机 Header 顺序 ${c.left_sequence} / ${c.right_sequence}。同序号右目偏差 ${number(c.left_right_same_source_delta_device_ms)} ms。从 941 起的 FAST-LIO 位移 ${number(p.FAST_LIO_cam_translation_m)} m，视觉位移 ${number(p.history_scaled_using_late_fit_m)} m。与上一帧训练库几何内点 ${a.DB_verified_inliers||"—"}，评价库内点 ${a.evaluation_DB_verified_inliers||"—"}，共有视觉点 ${a.historical_shared_points||"—"}。`;
}
for(const [value,row] of Object.entries(d.holdout))$("frames").add(new Option(`${value} · ${row.group}`,value));
for(const [value,title] of Object.entries(d.labels))$("methods").add(new Option(title,value));
function holdout(){
  const i=$("frames").value, arm=$("methods").value, f=d.holdout[i], c=f.clock, s=f.measure;
  $("holdNote").textContent=[f.status,c.old_development_RGB==="True"?"旧开发图":"",
  c.S80_RGB_training==="True"?"S80 RGB 历史训练图":"",c.old_candidate_role?("历史角色 "+c.old_candidate_role):"",
  s.virtual_fov_cells==null?"":`有回波栅格 ${s.echo_occupied_4px_cells}/${s.virtual_fov_cells}，仅表示回波投影支持`].filter(Boolean).join(" · ");
  const qq=arm==="segmented_sim3"||arm==="historical_map_segmented";
  const patch=f.echo&&qq?`frames/residual_${arm}_${String(i).padStart(4,"0")}.webp`:"";
  $("holdImages").replaceChildren(image("虚拟针孔原图",f.image,f.status),image("独立原始 LiDAR 投影",f.echo,f.status),image("表面残差分布",patch,qq?f.status:"选分段重三角化或分段历史地图查看叠图"));
  table($("poseTable"),["方法","FAST-LIO 中心 m","RTK 天线 m","FAST-LIO 旋转 °"],f.centres.map(r=>[d.labels[r.arm],number(r.LIO_centre_error_m),number(r.RTK_antenna_error_m),number(r.LIO_camera_rot_error_deg)]));
  table($("surfaceTable"),["距离层 m","配对 / 实测平面支持","P50 m","P95 m","疑似遮挡"],f.surfaces.filter(r=>r.arm===arm).map(r=>[r.band_m,
  `${r.real_match_count} / ${r.observed_plane_tracks_in_band||"—"}`,number(r.p50_m),number(r.p95_m),r.suspected_occlusion_fraction===""?"—":number(Number(r.suspected_occlusion_fraction)*100,1)+"%"]));
}
$("frameBridge").addEventListener("input",bridge);
$("previous").addEventListener("click",()=>{$("frameBridge").stepDown();bridge()});
$("next").addEventListener("click",()=>{$("frameBridge").stepUp();bridge()});
$("frames").addEventListener("change",holdout);$("methods").addEventListener("change",holdout);
$("methods").value="segmented_sim3";bridge();holdout();
</script></main></body></html>
""",encoding="utf-8")
    return path


def title_card(target, heading, text, images):
    img = Image.new("RGB",(1280,720),"#f4f7f5")
    pen=ImageDraw.Draw(img)
    title=ImageFont.truetype(FONT,36); regular=ImageFont.truetype(FONT,24)
    pen.text((52,39),heading,fill="#132b34",font=title)
    pen.text((54,106),text,fill="#294653",font=regular)
    available=1280-104-20*(len(images)-1); cell=available//len(images)
    for idx, pathname in enumerate(images):
        plate=Image.open(pathname).convert("RGB"); plate.thumbnail((cell,515))
        img.paste(plate,(52+idx*(cell+20)+(cell-plate.width)//2,160))
    img.save(target)


def video(run, rows, ffmpeg):
    with tempfile.TemporaryDirectory(dir=run) as folder:
        folder=Path(folder)
        scenes=[
            ("941 → 962　桥接两端","22 条原始左目消息 · 10.500 s 设备时间 · 视觉位移 0.440 m",
             ["frames/left_000941.webp","frames/left_000953.webp","frames/left_000962.webp"],5),
            ("轨迹和原始图像时间","FAST-LIO 8.405 m · 固定 RTK 8.374 m · 同一对训练图 105 几何内点、0 共视点",
             ["trajectory_bridge.png"],6),
        ]
        for number in [925,945,949,953,957,1064,1072,1080]:
            selected=[r for r in rows if r["arm"]=="segmented_sim3" and int(r["frame"])==number]
            n=sum(int(r["real_match_count"]) for r in selected)
            scenes.append((f"固定留出　{number}","虚拟针孔原图 · 独立原始 LiDAR 投影 · 分段重三角化残差，配对 %d 点"%n,
                          [f"frames/pinhole_{number:04}.webp",f"frames/echo_{number:04}.webp",
                           f"frames/residual_segmented_sim3_{number:04}.webp"],3))
        scenes.append(("局部尺度已有量化支持","分段远距离表面 P95 2.019 m · 1060 保留为 guard · 物理导航验收 BLOCKED",
                       ["trajectory_bridge.png"],4))
        names=[]
        for i,(head,detail,paths,seconds) in enumerate(scenes):
            img=folder/f"card_{i:02}.png"; title_card(img,head,detail,[run/p for p in paths])
            names.extend([img.name]*(seconds*12))
        listing=folder/"input.txt"
        listing.write_text("".join("file '%s'\nduration 0.083333333\n"%name for name in names)+f"file '{names[-1]}'\n")
        subprocess.run([str(ffmpeg),"-v","error","-y","-f","concat","-safe","0","-i",str(listing),
                        "-threads","2","-r","12","-c:v","libx264","-crf","21","-pix_fmt","yuv420p","-movflags","+faststart",
                        str(run/"progress.mp4")],check=True)


def main(run, ffmpeg):
    result=json.loads((run/"results.json").read_text())
    clocks={int(r["number"]):r for r in csv_rows(run/"frame_clock_inventory.csv")}
    pairs=csv_rows(run/"pair_inventory.csv")
    tracks={int(r["frame"]):r for r in csv_rows(run/"track_poses.csv")}
    support=json.loads((run/"surface_support.json").read_text())
    surfaces=csv_rows(run/"surface_by_frame.csv")
    centers=csv_rows(run/"holdout_centres.csv")
    for f in support:
        i=f["frame"]
        if f["status"]=="scored":
            overlay(run,i,parse_xyz(tracks[i]["FAST_LIO_camera_xyz_m"]))
    plot_tracks(run,tracks,pairs)
    video(run,surfaces,ffmpeg)
    print(dashboard(run,clocks,pairs,support,surfaces,centers,result))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--ffmpeg",type=Path,default=Path(sys.executable).resolve().with_name("ffmpeg"))
    options=parser.parse_args()
    main(options.run.resolve(),options.ffmpeg)
