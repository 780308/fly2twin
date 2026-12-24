"""Scientific plots using archived RGB, optical z and integer counts. No fitting, camera shifts or inpainting."""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle
import numpy as np

from scripts.phase12.runtime import read,sha,write
from .counts import read_rows
from .task_table import rows,cameras

BG,INK,MUTED = "#f9f9f6","#172939","#425361"
BLUE,GREEN,RED = "#263f67","#278679","#df6136"
CJK = Path("/usr/share/fonts/opentype/noto")


def label(fig,x,y,text,size=12,color=INK,bold=False,anchor="left"):
    path = CJK/("NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc")
    fig.text(x,y,text,va="center",ha=anchor,color=color,fontsize=size,fontproperties=FontProperties(fname=path))


def legend(fig,x,y,color,title):
    label(fig,x,y,"■",14,color,True)
    label(fig,x+.017,y,title,11)


def present(run, split, name, tag):
    root = run/"observe"/split/tag/split if tag else run/"capture"/split/"data"
    manifest = cameras(root/"manifest.json")[name]
    prediction = root/"z"/(name+".npy")
    image = root/"rgb"/(name+".png")
    expected = manifest if tag else {k+"_sha256":v for k,v in manifest["sha256"].items()}
    if sha(prediction)!=expected["z_sha256"] or sha(image)!=expected["rgb_sha256"]:
        raise ValueError("Unverified figure data")
    return np.load(prediction,allow_pickle=False), cv2.cvtColor(cv2.imread(str(image)),cv2.COLOR_BGR2RGB)


def arrays(run, split, key, scores):
    depth,rgb = present(run,split,key,None)
    ref = (depth>0) & np.isfinite(depth)
    output = dict(valid=ref,z=depth,image=rgb)
    for tag in ("A_H","A_M90"):
        z,image = present(run,split,key,tag)
        valid = np.isfinite(z) & (z>0)
        err = np.abs(z.astype("f8")-depth)
        mask = np.select([~ref,~valid,err>.2],[0,1,2],default=3)
        row = scores[tag,key]
        if (ref.sum()!=row["reference"] or not np.array_equal(np.bincount(mask.ravel(),minlength=4)[1:],
                          [row["missing"],row["excess"],row["good"]])):
            raise ValueError("Mask counts differ from Q20 table")
        output[tag] = dict(z=z,image=image,mask=mask)
    return output


def plate(run,diagnosis,out,scores):
    key = "dev0_00_h018"
    data = arrays(run,"dev",key,scores)
    h,m = data["A_H"],data["A_M90"]
    fig = plt.figure(figsize=(13.5,13.5),dpi=130,facecolor=BG)
    label(fig,.042,.966,"门的下半部分为什么消失了？",23,INK,True)
    label(fig,.042,.925,"开发段   /   dev0_00_h018      离地 0.18 m      同一光心、朝向和内参      圆圈标出像素 (316, 236)",12,MUTED)
    support = []
    for g in ("H","M90"):
        with np.load(diagnosis/f"support/dev/{g}/votes.npz",allow_pickle=False) as votes:
            ids = votes[key+"_uv_index"]
            count = votes[key+"_counts"][:,5]
            if not np.array_equal(ids,np.arange(4800)):
                raise ValueError("Example requires a complete grid")
            support.append((count>=3).reshape(60,80))
    cmap = matplotlib.colormaps["viridis"].copy()
    cmap.set_bad("#101927")
    status = ListedColormap(["#d4d8dc",BLUE,RED,GREEN])
    inputs = ListedColormap(["#e2e5e8","#dd754c","#7476b5","#138976"])
    column = [.045,.36,.675]
    width = .292
    height = width*.75
    centers = [c+width/2 for c in column]
    def panel(c,r,pixels,colors=None,maximum=None,mark=False):
        axes = fig.add_axes([column[c],[.621,.375,.129][r],width,height])
        axes.set_axis_off()
        im = axes.imshow(pixels,interpolation="nearest",cmap=colors,vmin=0,vmax=maximum)
        if mark:
            for scale,color in ((3,"#0e2030"),(1.5,"#ffdf69")):
                axes.add_patch(Circle((316,236),12,fill=False,edgecolor=color,lw=scale))
        return im
    for i,text in enumerate(("独立场景参考","H    362 高位","M90    272 高位 + 90 低位")):
        label(fig,centers[i],.869,text,14,INK,True,"center")
    for c,rec in enumerate((data,h,m)):
        panel(c,0,rec["image"],mark=True)
        image=panel(c,1,np.ma.masked_less_equal(rec["z"],0),cmap,3.)
        label(fig,centers[c],.607,"RGB",11,MUTED,False,"center")
        label(fig,centers[c],.361,"光轴深度 z",11,MUTED,False,"center")
    bar=fig.colorbar(image,cax=fig.add_axes([.593,.046,.323,.012]),orientation="horizontal",ticks=[0,1,2,3])
    bar.ax.set_xticklabels(["0","1","2","3+ m"])
    bar.ax.tick_params(length=0,labelsize=10,pad=4)
    bar.outline.set_visible(False)
    panel(0,2,support[0].astype(int)+2*support[1].astype(int),inputs,3)
    label(fig,centers[0],.112,f"至少三帧支持    {int(support[0].sum())} → {int(support[1].sum()):,} / 4,800",11,INK,True,"center")
    for col,pred,tag in ((1,h,"A_H"),(2,m,"A_M90")):
        panel(col,2,pred["mask"],status,3)
        label(fig,centers[col],.112,f"Q20    {scores[tag,key]['q20']:.2%}",12,INK,True,"center")
    for x,color,title in ((.045,"#138976","两组支持"),(.152,"#7476b5","仅 M90"),(.25,"#e2e5e8","均不足")):
        legend(fig,x,.084,color,title)
    if np.any(support[0]&~support[1]):
        raise ValueError("Support legend missing H-only samples")
    legend(fig,.37,.084,GREEN,"误差 ≤ 20 cm")
    legend(fig,.517,.084,RED,"误差 > 20 cm")
    legend(fig,.664,.084,BLUE,"缺测")
    legend(fig,.76,.084,"#101927","深度图无读数")
    label(fig,.045,.046,"支持数按 8 像素网格抽样，误差图用全部 307,200 个像素。",11,MUTED)
    label(fig,.58,.052,"z",11,MUTED)
    label(fig,.045,.02,"ICL-NUIM Living Room   /   Jaime Vives Piqueres, A. Handa et al.   /   Fly2Twin  XIV",9,MUTED)
    fig.savefig(out/"same_pose.png")
    plt.close(fig)


def curves(derived,out):
    data = rows(derived/"heights.csv")
    selected = {(r["asset"],int(r["height_cm"])):r for r in data if r["split"]=="confirm"}
    if not selected:
        raise ValueError("Requires full confirmation")
    heights = np.array([18,40,80,140])
    fig = plt.figure(figsize=(14.1,8.4),dpi=135,facecolor=BG)
    label(fig,.047,.947,"把相机降到机器人高度",23,INK,True)
    label(fig,.048,.893,"确认集   /   4 条路线，每段 10 个机位，段内与段间各自等权。横轴为光心离地高度（厘米）。",12,MUTED)
    methods=[("H",BLUE,"o"),("M90","#048467","D"),("M36","#c17312","^"),("L","#8960b4","s")]
    for x,(g,color,_) in zip([.5,.603,.737,.86],methods):
        legend(fig,x,.947,color,{"H":"H 全高","M90":"M90 补 90","M36":"M36 补 36","L":"L 全低"}[g])
    for i,(prefix,title) in enumerate((("A_","A    照片网格 · 首交 z"),("C_","C    完整高斯 · 期望 z  /  α ≥ 0.6"))):
        y0 = [.525,.128][i]
        label(fig,.048,y0+.31,title,14,INK,True)
        for j,(metric,desc,ylim) in enumerate((
                ("q20","Q20   %    ↑",(0,105)),("psnr_db","全图 PSNR   dB    ↑",(5,42)),
                ("lpips","全图 LPIPS    ↓",(0,1.01)))):
            x0 = [.074,.393,.711][j]
            ax=fig.add_axes([x0,y0,.245,.229],facecolor=BG)
            label(fig,x0,y0+.255,desc,11,MUTED)
            # The two mixed arms can be almost coincident. Draw a finer dashed line and
            # open triangles last, keeping every marker at its measured coordinate.
            for group,color,marker in (methods[:2] if i else [methods[k] for k in (3,0,1,2)]):
                values = np.array([float(selected[prefix+group,h][metric]) for h in heights])
                if not j:
                    values *= 100
                if values.min()<ylim[0] or values.max()>ylim[1]:
                    raise ValueError("Plot range clips a measured value")
                overlay = group=="M36"
                ax.plot(heights,values,marker=marker,color=color,lw=1.6 if overlay else 2.3,
                        ms=10 if overlay else 6.8,markerfacecolor="none" if overlay else color,
                        markeredgecolor=color if overlay else BG,markeredgewidth=1.35 if overlay else .7,
                        linestyle="-" if group in ("H","M90") else "--")
            ax.set(xticks=heights,xlim=(13,145),ylim=ylim)
            ax.grid(axis="y",lw=.65,color="#d3dadb")
            ax.spines[["top","left","right"]].set_visible(False)
            ax.spines["bottom"].set_color("#bbc5c8")
            ax.tick_params(axis="both",length=0,colors=MUTED,pad=5,labelsize=10)
    label(fig,.048,.043,"Q20 的分母含近距盲区和缺测。两行各自与原始场景比较。连线只帮助阅读四个实测高度。",11,MUTED)
    fig.savefig(out/"heights.png")
    plt.close(fig)


def corner(run, out):
    from .corner import QUERY, GALLERY
    from .task_table import error
    query = cameras(run/"lists/confirm_low.json")[QUERY]
    poses = cameras(run/"lists/gallery_low.json")
    diffs = {k:error(query["c2w"],v["c2w"]) for k,v in poses.items()}
    if [k for k,(d,a) in diffs.items() if d<=.5 and a<=30] != [GALLERY]:
        raise ValueError("Counterexample must have one eligible camera")
    plans = []
    for tag,title in (("world","独立场景"),("A_M90","A  补 90"),("C_M90","C  补 90")):
        data = read(run/f"local/confirm/{tag}/results/unseal.json")
        order = [r["id"] for r in data["rankings"][QUERY]]
        if tag=="world":
            plans.append((QUERY,"独立查询",QUERY,run/"capture/confirm/data",data["rgb_inventory"]["query"]))
            src = run/"capture/gallery_low/data"
        else:
            src = run/"observe/dev"/tag/"gallery"
        plans.append((GALLERY,title+"  ·  g014",f"合格图排第 {order.index(GALLERY)+1}",src,
                      data["rgb_inventory"]["gallery"]))
        if tag=="A_M90":
            d,a = diffs[order[0]]
            wrong = (order[0],"A  首位  ·  "+order[0][:4],f"误差 {d:.2f} m  /  {a:.0f}°",src,
                     data["rgb_inventory"]["gallery"])
    fig = plt.figure(figsize=(16,4.65),dpi=125,facecolor=BG)
    label(fig,.032,.90,"同一盏落地灯，唯一合格的图库机位却没进前五",20,INK,True)
    d,a = diffs[GALLERY]
    label(fig,.033,.785,f"确认段 4    /    事后反例       中间三张的图库光心、朝向完全相同，与查询相差 {d:.3f} m 和 {a:.0f}°。",12,MUTED)
    for i,(key,title,detail,root,photos) in enumerate([*plans,wrong]):
        path=root/"rgb"/(key+".png")
        if sha(path)!=photos[key]["sha256"]:
            raise ValueError("Counterexample and blind ranking disagree")
        x=.033+.189*i
        ax=fig.add_axes([x,.193,.178,.4594])
        ax.imshow(cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB),interpolation="antialiased")
        ax.set_axis_off()
        label(fig,x+.089,.698,title,12,INK,True,"center")
        label(fig,x+.089,.145,detail,11,MUTED if i<2 else RED,False,"center")
    label(fig,.033,.05,"ICL-NUIM Living Room   /   Jaime Vives Piqueres, A. Handa et al.   /   原始像素等比缩放，未补洞或调色。",9,MUTED)
    fig.savefig(out/"corner.png")
    plt.close(fig)


def cases(run,scores,archive):
    archive.mkdir(parents=True,exist_ok=False)
    selections = {"dev_example":"dev0_00_h018","dev_control":"dev1_05_h018"}
    def q(tag,key):
        return scores[tag,key]["q20"]
    change = lambda k:q("A_M90",k)-q("A_H",k)
    low = [k for (tag,k),v in scores.items() if tag=="A_H" and v["split"]=="confirm" and v["height_cm"]==18]
    for tag in ("A_H","A_M90"):
        ordered = sorted(low,key=lambda key:(q(tag,key),key))
        selections[tag+"_worst"] = ordered[0]
        selections[tag+"_lower_median"] = ordered[(len(ordered)-1)//2]
    selections["smallest_low_gain"] = min(low,key=change)
    high = [k for (tag,k),v in scores.items() if tag=="A_H" and v["split"]=="confirm" and v["height_cm"]==140]
    selections["largest_high_loss"] = min(high,key=change)
    for height in (18,40,80,140):
        chosen = [k for (tag,k),v in scores.items() if tag=="A_H" and v["split"]=="confirm" and v["height_cm"]==height]
        selections[f"worst_delta_{height}"] = min(chosen,key=change)
    manifest = {}
    for key in sorted(set(selections.values())):
        split = scores["A_H",key]["split"]
        info=arrays(run,split,key,scores)
        path = archive/(key+".npz")
        np.savez_compressed(path,**{"reference_"+k:info[k] for k in ("image","z","valid")},
                            **{tag+"_"+k:value for tag in ("A_H","A_M90") for k,value in info[tag].items()})
        manifest[key]=dict(split=split, H=q("A_H",key), M90=q("A_M90",key), delta=change(key),
                           file=path.name,sha256=sha(path))
    write(archive/"index.json",dict(root=str(archive.resolve()),selections=selections,
          masks={"0":"no truth","1":"missing","2":"error above 20 cm","3":"within 20 cm"},cases=manifest))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("run","diagnosis","tables","derived","out"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--archive",type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    scores = {(r["asset"],r["id"]):r for r in read_rows(args.tables/"frames.csv") if r["split"]!="explore"}
    plate(args.run,args.diagnosis,args.out,scores)
    if args.archive:
        curves(args.derived,args.out)
        cases(args.run,scores,args.archive)
        corner(args.run,args.out)
