"""Data-bound visual comparisons. Use the signed pixels; do not register or relight results."""
import argparse
from pathlib import Path
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw

from scripts.phase12.runtime import read, sha, write
from .film import BG, INK, MUTE, COLORS, PANEL, circle, grid_view, text
from .physical.freeze import ObservationMap

NAMES = {"fr1":"Freiburg1 Room","fr3":"Freiburg3 Long Office Household"}
ACCENT = "#FF846B"


def photos(run,split,out):
    report = read(run/f"score_{split}/report.json")
    scene = report["scene"]
    kind = "旧场景回归" if scene=="fr1" else ("开发" if split=="dev" else "冻结确认")
    data = report["quality"]
    rosters = {"实拍":run/("real_"+split), **{arm:run/f"{split}_{arm}" for arm in "ABC"}}
    # The A and B median rows, their worst row, C median, and C worst. Retain B-only examples too.
    chosen = {}
    for field,label in (("median_lpips_id","中位"),("worst_lpips","最差")):
        for name in "ABC":
            v=data[name][field]
            key=v[0] if isinstance(v,list) else v
            chosen.setdefault(key,{}).setdefault(label,[]).append(name)
    w,h=408,306
    canvas = Image.new("RGB",(1740,183+(h+55)*len(chosen)+54),BG)
    draw=ImageDraw.Draw(canvas)
    text(draw,(30,22),f"{NAMES[scene]}    /    {kind}机位",37,INK,True)
    text(draw,(32,84),"同一相机，未做图像配准。分数按整幅 640 × 480 计算。中位和最差按各路 LPIPS 排序选取。",23,MUTE)
    text(draw,(1709,36),"PSNR ↑    /    LPIPS ↓",22,COLORS[0],True,"rt")
    columns=("实拍 RGB","A   照片网格","B   高斯纹理网格","C   直接高斯")
    for i,label in enumerate(columns):
        text(draw,(32+i*424,135),label,27,INK if not i else COLORS[i-1],True)
    details=[]
    for j,(key,tags) in enumerate(chosen.items()):
        y=183+j*(h+55)
        details.append(dict(id=key,labels=tags,images={}))
        for i,(name,directory) in enumerate(rosters.items()):
            x=32+i*424
            row,=[r for r in read(directory/"render_manifest.json")["frames"] if r["id"]==key]
            path=directory/row["image"]
            if sha(path)!=row["sha256"] or row["status"]!="PASS":
                raise ValueError(f"Rejected comparison {path}")
            with Image.open(path) as img:
                canvas.paste(img.convert("RGB").resize((w,h),Image.Resampling.LANCZOS),(x,y))
            details[-1]["images"][name]=row["sha256"]
            if i:
                r,=[s for s in data[name]["rows"] if s["id"]==key]
                label=f"{r['psnr_db']:.2f} dB      /      {r['lpips_alex']:.3f}"
                text(draw,(x+2,y+h+10),label,21,MUTE)
            else:
                note="    ".join(["+".join(seq)+" "+label for label,seq in tags.items()])
                text(draw,(x+2,y+h+10),key+"    "+note,20,INK)
    text(draw,(32,canvas.height-40),"真实采集与本轮离线渲染    ·    TUM RGB-D Benchmark    /    Sturm 等    /    CC BY 4.0",19,MUTE)
    canvas.save(out/f"{scene}_{split}.jpg",quality=93,subsampling=0)
    return details


def depth_map(z,ok):
    # Near is yellow, far is blue. Black means no measured return or insufficient alpha.
    samples=np.uint8(255*(1-np.clip((z-.10)/.9,0,1)))
    color=cv2.applyColorMap(samples,cv2.COLORMAP_VIRIDIS)[:,:,::-1].copy()
    color[~ok]=[5,11,16]
    return Image.fromarray(color)


def indicator(draw,p):
    x,y=p
    for color,w in ((BG,5),(ACCENT,2)):
        circle(draw,p,12,None,color,w)
        for k in (-1,1):
            draw.line((x+16*k,y,x+24*k,y),fill=color,width=w)
            draw.line((x,y+16*k,x,y+24*k),fill=color,width=w)


def conflict(case,run,out):
    d=read(case/"case.json")
    view=d["pose"]
    camera=np.array(view["c2w"])
    K=np.array(view["K"])
    path=np.array(d["paths"])
    target=path[-1,:2]
    r=d["radius_m"]
    point=np.array(d["world_hit_m"])
    with np.load(case/"surfaces.npz") as m, np.load(case/"gaussian.npz") as g:
        z,zc=m["mesh_z"],m["collision_z"]
        array=[Image.open(case/"A.png"),Image.open(case/"C.png"),None,
               depth_map(z,z>0),depth_map(g["z"],g["valid"]),depth_map(zc,zc>0)]
    w,h=520,390
    canvas=Image.new("RGB",(1664,1178),BG)
    draw=ImageDraw.Draw(canvas)
    text(draw,(32,25),"NavMesh 给出直行路径，终点足迹与低障相交",38,INK,True)
    text(draw,(1629,38),"fr3   /   s4-13   ·   开发段",25,COLORS[0],True,"rt")
    text(draw,(34,88),"起点静态相机  ·  机位高 0.18 m  ·  同一束光线穿过像素 (316, 392)  ·  无实拍真值，未执行轮驱",23,MUTE)
    titles=["A  照片网格与终点足迹","C  高斯与终点足迹","D  返回路径与足迹扫掠",
            "A  可见三角面","C  高斯期望深度","实载碰撞层  ·  首交"]
    angle=np.linspace(0,2*np.pi,160)
    goal_ring=np.array([target[0]+r*np.cos(angle),target[1]+r*np.sin(angle),np.zeros_like(angle)]).T
    projected=(goal_ring-camera[:3,3])@camera[:3,:3]@K.T
    u,v=d["pixel"]
    for idx,im in enumerate(array):
        x=32+(idx%3)*540
        top=140+462*(idx//3)
        y=top+44
        text(draw,(x,top),titles[idx],24,INK,True)
        if idx>=3:
            zz=d[("A_z_m","C_z_m","collision_z_m")[idx-3]]
            text(draw,(x+w,top+2),f"{zz:.3f} m",23,COLORS[0] if idx!=4 else COLORS[2],True,"rt")
        if im is not None:
            panel=im.convert("RGB").resize((w,h),Image.Resampling.LANCZOS)
            overlay=ImageDraw.Draw(panel)
            if idx<2:
                ring=projected[:,:2]/projected[:,2,None]*w/640
                overlay.line(list(map(tuple,ring)),fill=BG,width=5)
                overlay.line(list(map(tuple,ring)),fill=COLORS[0],width=2)
            indicator(overlay,((u+.5)*w/640,(v+.5)*h/480))
            canvas.paste(panel,(x,y))
        else:
            grid=ObservationMap.read(run/"navigation/map/observed_free_map.npz")
            scale=619
            cropped,screen=grid_view(grid,(path[0,:2]+target)*.5,(x,y,w,h),scale)
            canvas.paste(cropped,(x,y))
            a,b=screen(path[0]),screen(target)
            for k in (-1,1):
                draw.line((a[0],a[1]+r*scale*k,b[0],b[1]+r*scale*k),fill=COLORS[0],width=2)
            for p in (a,b):
                circle(draw,p,r*scale,None,COLORS[0],3)
                circle(draw,p,5,INK)
            draw.line((a,b),fill=INK,width=3)
            p=screen(point)
            draw.line((screen(camera[:2,3]),p),fill=COLORS[1],width=4)
            face=[screen(v) for v in d["vertices"]]
            draw.polygon(face,fill=ACCENT)
            indicator(draw,p)
            text(draw,(a[0],a[1]-29),"起点",19,INK,True,"mm")
            text(draw,(b[0],b[1]-29),"终点",19,INK,True,"mm")
            draw.rounded_rectangle((x+7,y+6,x+257,y+81),radius=5,fill=PANEL)
            text(draw,(x+18,y+20),"青圈   半径 134 mm",21,COLORS[0],True)
            text(draw,(x+18,y+53),"黄线   相机射线俯视投影",19,COLORS[1])
            draw.rounded_rectangle((x+7,y+h-51,x+276,y+h-10),radius=5,fill=PANEL)
            text(draw,(x+16,y+h-42),"最近障碍距终点 87.9 mm",21,INK,True)
            draw.line((x+432,y+h-23,x+432+.1*scale,y+h-23),fill=INK,width=3)
            text(draw,(x+458,y+h-36),"0.1 m",17,INK,True,"mb")
    bar=np.tile(np.linspace(.1,1,244),(16,1))
    canvas.paste(depth_map(bar,np.ones_like(bar,bool)),(98,1066))
    text(draw,(32,1062),"0.1 m",19,MUTE)
    text(draw,(353,1062),"≥1 m     黑色表示无有效深度",19,MUTE)
    text(draw,(1633,1061),"全部深度均为光轴 z   ·   同一条碰撞射线的实际长度 0.469 m",20,MUTE,False,"rt")
    text(draw,(32,1120),"红标为三角面 82615 上的可见点。青圈按地面投影，最近点落在足迹内约 46 mm。静态冲突不能单独证明实车受阻。",22,INK)
    canvas.save(out/"fr3_s4-13.png",optimize=True)


def run(root,out):
    out.mkdir(parents=True)
    record=dict(pid=os.getpid(),photos={})
    for scene,name,split in (("fr1","run_002","dev"),("fr3","run_001","dev"),("fr3","run_001","confirm")):
        record["photos"][scene+"_"+split]=photos(root/scene/name,split,out)
    conflict(root/"fr3/ray_case_001",root/"fr3/run_001",out)
    record["files"]={p.name:sha(p) for p in sorted(out.iterdir())}
    write(out/"figures.json",record)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    run(args.root,args.out)
