"""Encode and fully decode a calibrated, same-tick comparison of the measured wheel run."""
import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
import os
import subprocess
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.phase12.runtime import now, read, revision, sha, write
from .physical.freeze import ObservationMap
from .onboard import poses

BG, PANEL, INK, MUTE = "#101A23", "#192734", "#F0F5F8", "#ABC0CE"
COLORS = ("#4DDCC5", "#FBC273", "#B9ABFF")
LABELS = ("照片网格", "高斯纹理网格", "直接高斯")
WIDTH, HEIGHT, FPS = 1920, 1080, 30
MAP = (35,724,478,302)


@lru_cache(maxsize=56)
def font(size, bold=False):
    face = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{face}.ttc", size, index=2)


def text(d,xy,value,size=24,fill=INK,bold=False,anchor="lt"):
    d.text(xy,value,font=font(size,bold),fill=fill,anchor=anchor)


def circle(d, point, r, fill=None, outline=None, width=1):
    x,y=point
    d.ellipse((x-r,y-r,x+r,y+r),fill=fill,outline=outline,width=width)


def grid_view(grid, center, rect, scale):
    left,top,w,h = rect
    x0,y0 = center
    # XY index order follows the volume. Z-up is projected with map +Y upward.
    def screen(xy):
        return (left+w/2+(xy[0]-x0)*scale, top+h/2-(xy[1]-y0)*scale)

    u = np.floor((x0+(np.arange(w)+.5-w/2)/scale-grid.origin[0])/grid.cell).astype(int)
    v = np.floor((y0-(np.arange(h)+.5-h/2)/scale-grid.origin[1])/grid.cell).astype(int)
    if u.min()<0 or v.min()<0 or u.max()>=grid.state.shape[0] or v.max()>=grid.state.shape[1]:
        raise ValueError("Map crop leaves the measured grid")
    state=grid.state[u[None,:],v[:,None]]
    valid=grid.supported[u[None,:],v[:,None]]
    colors=np.empty((h,w,3),dtype="uint8")
    colors[:]=[36,48,59]
    colors[(state==0)&valid]=[64,91,101]
    colors[state==1]=[187,102,88]
    return Image.fromarray(colors),screen


def content(run):
    views = poses(run/"dry")
    root = run/"onboard/views.json"
    if len(views)!=602 or views!=read(root)["frames"]:
        raise ValueError("Camera sequence does not reproduce the wheel log")
    groups = []
    for arm in "ABC":
        folder = run/("motion_"+arm)
        manifest = read(folder/"render_manifest.json")
        if manifest["requests_sha256"]!=sha(root) or manifest["route"]!=arm:
            raise ValueError("Frame plan digest differs")
        for req,r in zip(views,manifest["frames"],strict=True):
            if any(req[k]!=r[k] for k in req):
                raise ValueError(f"Mismatched physical time, camera or pose: {r['id']}")
            if r["status"]=="PASS" and sha(folder/r["image"])!=r["sha256"]:
                raise ValueError(f"Corrupted image: {r['id']}")
        groups.append(manifest["frames"])
    if read(run/"paired_physics/replay.json")["status"]!="PASS":
        raise ValueError("Display switch check required")
    with (run/"dry/trajectory_tum_patrol.csv").open() as f:
        body = list(csv.DictReader(f))
    xy = np.array([[float(r[k]) for k in ("x_m","y_m")] for r in body])
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    plan = np.array(read(run/"navigation/route.json")["waypoints_xy_m"])
    coverage = np.array([[r["coverage"] for r in group] for group in groups])
    np.testing.assert_array_equal(coverage[0], coverage[1])
    return views,groups,body,xy,arc,plan,coverage


def layer(run,xy,plan,coverage):
    image=Image.new("RGB",(WIDTH,HEIGHT),BG)
    d=ImageDraw.Draw(image)
    text(d,(36,28),"同一段轮驱，三种机载画面",45,INK,True)
    text(d,(38,93),"TUM  Freiburg1 Room    /    本轮仿真    ·    PhysX 120 Hz    ·    同步离线回放 30 fps",24,MUTE)
    text(d,(1882,31),"FLY2TWIN    /    13",26,MUTE,True,"rt")
    text(d,(1882,90),"同一物理轨迹与相机    ·    640 × 480    ·    无同位实拍真值",23,MUTE,False,"rt")
    for i,(arm,title,accent) in enumerate(zip("ABC",LABELS,COLORS)):
        x=36+624*i
        d.rounded_rectangle((x,143,x+599,665),radius=10,fill=PANEL)
        d.rounded_rectangle((x+13,154,x+53,194),radius=6,fill=accent)
        text(d,(x+33,174),arm,25,BG,True,"mm")
        text(d,(x+70,160),title,29,INK,True)
        text(d,(x+420,164),"有效覆盖",21,MUTE,False,"rt")
    d.line((36,693,1884,693),fill="#314454",width=2)
    grid=ObservationMap.read(run/"navigation/map/observed_free_map.npz")
    scale=178
    crop,screen=grid_view(grid,(xy.min(axis=0)+xy.max(axis=0))/2,MAP,scale)
    image.paste(crop,MAP[:2])
    d.line([screen(p) for p in plan],fill="#ADBDC6",width=3)
    for p in plan:
        circle(d,screen(p),7,BG,INK,2)
    d.line((53,996,142,996),fill=INK,width=4)
    text(d,(54,988),"0.5 m",19,INK,True,"lb")
    text(d,(498,740),"+Y ↑",18,INK,True,"rt")
    text(d,(541,734),"轮驱轨迹",28,INK,True)
    for i,(color,title) in enumerate(((COLORS[0],"实走与足迹"),("#AEBFCA","计划路线"),
                                      ("#70939E","观测支撑"),("#BB6658","占障格"),("#334759","未知或缺支撑"))):
        y=807+45*i
        d.rounded_rectangle((541,y-8,559,y+10),radius=3,fill=color)
        text(d,(575,y),title,21,MUTE,False,"lm")
    text(d,(780,738),"仿真时刻",23,MUTE)
    text(d,(1202,738),"累计行程",23,MUTE)
    text(d,(1545,738),"地图净距",23,MUTE)
    text(d,(780,861),"有效覆盖随时间变化",22,MUTE)
    d.line((1350,874,1380,874),fill=COLORS[0],width=4)
    text(d,(1391,862),"A/B  网格命中",21,MUTE)
    d.line((1557,874,1587,874),fill=COLORS[2],width=4)
    text(d,(1598,862),"C  光轴深度为正且 α ≥ 0.6",21,MUTE)
    def plot(i,p):
        return (854+1026*i/(coverage.shape[1]-1),1011-(p-.60)*250)
    for p in (.6,.8,1.):
        y=plot(0,p)[1]
        d.line((854,y,1880,y),fill="#354859",width=1)
        text(d,(838,y),f"{100*p:.0f}%",17,MUTE,False,"rm")
    for j in (0,2):
        d.line([plot(i,p) for i,p in enumerate(coverage[j])],fill=COLORS[j],width=3)
    return image,screen,scale,plot


def render(run,out,preview=False,crf=17):
    started=time.monotonic()
    cfg=read(run/"run.json")["config"]
    views,groups,body,xy,arc,plan,coverage=content(run)
    base,screen,scale,plot=layer(run,xy,plan,coverage)
    out.mkdir(parents=True)
    phase={"settle":"稳定","drive":"直行","turn":"转向","brake":"停车"}
    path=[screen(p) for p in xy]
    entries=[]
    if not preview:
        target=out/"fr1_onboard.mp4"
        cmd=[cfg["ffmpeg"],"-v","error","-n","-f","rawvideo","-pixel_format","rgb24",
             "-video_size",f"{WIDTH}x{HEIGHT}","-framerate",str(FPS),"-i","pipe:0","-an",
             "-filter_threads","2","-c:v","libx264","-threads","4","-crf",str(crf),"-preset","medium",
             "-pix_fmt","yuv420p","-movflags","+faststart","-metadata","title=Fly2Twin 13 | TUM fr1",str(target)]
        encoder=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for i,view in enumerate(views):
            tick=view["tick"]
            if preview and tick not in (412,1124,2404):
                continue
            frame=base.copy()
            d=ImageDraw.Draw(frame)
            state=body[tick]
            status={}
            for j,arm in enumerate("ABC"):
                x=36+624*j
                source=groups[j][i]
                status[arm]=source["status"]
                if source["status"]=="PASS":
                    with Image.open(run/("motion_"+arm)/source["image"]) as im:
                        frame.paste(im.convert("RGB").resize((600,450),Image.Resampling.LANCZOS),(x,208))
                else:
                    text(d,(x+300,431),"缺帧",34,"#F5AA90",True,"mm")
                text(d,(x+582,158),f"{100*coverage[j,i]:.1f}%",29,COLORS[j],True,"rt")
            if tick:
                d.line(path[:tick+1],fill=COLORS[0],width=5)
            here=path[tick]
            a=float(state["yaw_rad"])
            circle(d,here,.134*scale,BG,COLORS[0],3)
            def tip(u,v):
                return here[0]+u*np.cos(a)-v*np.sin(a),here[1]-u*np.sin(a)-v*np.cos(a)
            d.polygon([tip(17,0),tip(-10,10),tip(-5,0),tip(-10,-10)],fill=COLORS[0])
            text(d,(780,780),f"{tick/120:06.3f} s",37,INK,True)
            text(d,(986,790),f"t{tick:04d}  ·  {phase[view['phase']]}",22,COLORS[0])
            text(d,(1202,780),f"{arc[tick]:.3f} m",37,INK,True)
            gap=float(state["map_swept_clearance_m"])
            text(d,(1545,780),f"{gap*1000:.1f} mm",37,INK,True)
            cursor=plot(i,.6)[0]
            d.line((cursor,903,cursor,1019),fill=INK,width=2)
            for j in (0,2):
                circle(d,plot(i,coverage[j,i]),6,COLORS[j],BG,2)
            d.rectangle((0,1069,1919,1079),fill=PANEL)
            d.rectangle((0,1069,round((WIDTH-1)*(i+1)/len(views)),1079),fill=COLORS[0])
            if tick in (412,1124,2404):
                frame.save(out/f"frame_{tick:04d}.jpg",quality=95,subsampling=0)
            if not preview:
                encoder.stdin.write(frame.tobytes())
            entries.append(dict(frame=i,tick=tick,seconds=tick/120,phase=view["phase"],x_m=xy[tick,0],
                                y_m=xy[tick,1],path_m=arc[tick],map_gap_m=gap,**status,
                                mesh_coverage=coverage[0,i],gaussian_coverage=coverage[2,i]))
    finally:
        if not preview:
            encoder.stdin.close()
            if encoder.wait()!=0:
                raise RuntimeError("Video encode failed")
    if preview:
        return
    with (out/"clock.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(entries[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(entries)
    checked=verify(cfg,target,len(entries))
    write(out/"film.json",dict(status="PASS",finished=now(),pid=os.getpid(),encoder_pid=encoder.pid,
          command=cmd,code=revision(),clock_sha256=sha(out/"clock.csv"),camera_sha256=sha(run/"onboard/views.json"),
          manifests={k:sha(run/("motion_"+k)/"render_manifest.json") for k in "ABC"},
          video_sha256=sha(target),bytes=target.stat().st_size,video=checked,seconds=time.monotonic()-started))
    print("Verified movie:", checked, flush=True)


def verify(cfg,target,frames):
    blob=target.read_bytes()
    if not (0<blob.find(b"moov")<blob.find(b"mdat")):
        raise ValueError("Expected fast-start MP4")
    subprocess.run([cfg["ffmpeg"],"-v","error","-xerror","-threads","3","-i",str(target),"-f","null","-"],
                   check=True)
    cmd=[cfg["ffprobe"],"-v","error","-select_streams","v:0","-show_entries",
         "stream=codec_name,pix_fmt,width,height,avg_frame_rate,duration,nb_frames:frame=best_effort_timestamp_time",
         "-of","json",str(target)]
    report=json.loads(subprocess.check_output(cmd))
    summary,=report["streams"]
    times=np.array([float(f["best_effort_timestamp_time"]) for f in report["frames"]])
    np.testing.assert_allclose(times,np.arange(frames)/FPS,atol=1e-6,rtol=0)
    if (summary["codec_name"],summary["pix_fmt"],summary["width"],summary["height"],
            int(summary["nb_frames"]),summary["avg_frame_rate"])!=("h264","yuv420p",WIDTH,HEIGHT,frames,"30/1"):
        raise ValueError("Unexpected movie stream")
    return dict(summary,decoded_frames=len(times),last_timestamp_s=float(times[-1]),faststart=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--preview",action="store_true")
    parser.add_argument("--crf",type=int,choices=(17,22),default=17)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    render(args.run.resolve(),args.out,args.preview,args.crf)
