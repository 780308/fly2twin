"""Generate a standalone HTML, map images, and MP4 from the PhysX evidence."""
import argparse
import base64
import csv
import io
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from prepare import sha, write_json

DARK=(9,19,28)
CARD=(15,31,43)
UNKNOWN=(29,45,58)
FREE=(55,120,112)
OCCUPIED=(224,115,77)
INFLATED=(115,177,170)
BORDER=(48,70,85)
TEAL=(109,245,210)
FRESH=(226,249,243)
PALE=(161,187,199)
AMBER=(255,198,106)
RED=(255,112,104)
PALETTE=np.array([UNKNOWN,FREE,OCCUPIED],dtype=np.uint8)
SIZE=(480,360)
FONT="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

NAMES={
    "closed_loop":"九楼闭环巡检", "alternative_1":"局部改道 1", "alternative_2":"局部改道 2",
    "alternative_3":"局部改道 3", "alternative_4":"局部改道 4", "narrow_passage":"实测窄通道",
    "dead_end":"死胡同封路",
}


def as_url(img):
    data=io.BytesIO()
    img.save(data,format="PNG")
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()


def jpg_url(path):
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()


def text(d, at, content, color=FRESH, size=16):
    d.text(at,content,fill=color,font=ImageFont.truetype(FONT,size,index=2))


def color_image(grid,use_footprint=False):
    rgb=PALETTE[grid["state_2d"].T[::-1] + 1]
    if use_footprint:
        rgb[grid["footprint_pass"].T[::-1]]=INFLATED
    return Image.fromarray(rgb,"RGB")


def path_pixels(view, xy):
    x0,y0,scale=view
    return np.asarray([[(x-x0)*scale,(y0-y)*scale] for x,y in xy])


def map_background(grid, img, view):
    x0,y0,scale=view
    origin=grid["grid_origin_m"][:2]
    r=float(grid["resolution_m"])
    y_max=origin[1] + grid["state_2d"].shape[1]*r
    transform=(1/(scale*r),0,(x0-origin[0])/r,0,1/(scale*r),(y_max-y0)/r)
    return img.transform(SIZE,Image.Transform.AFFINE,transform,Image.Resampling.NEAREST,fillcolor=UNKNOWN)


def choose_view(p):
    box=np.asarray(p)
    center=box.mean(axis=0)
    left,bottom=box.min(axis=0)
    right,top=box.max(axis=0)
    center=(np.array([left,bottom])+[right,top])/2
    scale=min(SIZE[0]/max(2.1,right-left+1.4),SIZE[1]/max(1.8,top-bottom+1.4),235)
    return [float(center[0]-SIZE[0]/scale/2),float(center[1]+SIZE[1]/scale/2),float(scale)]


def project(matrix, points):
    points=np.atleast_2d(points)
    return points @ matrix[:,:3].T + matrix[:,3]


def oblique(cloud, view):
    x0,y0,_ = view
    x_center=x0+SIZE[0]/view[2]/2
    y_center=y0-SIZE[1]/view[2]/2
    x_span=SIZE[0]/view[2]
    y_span=SIZE[1]/view[2]
    c=np.array([x_center,y_center,0])
    scale=min(65, min(SIZE)/(max(x_span,y_span)+.8))
    linear=scale*np.array([[.86,.50,0], [.25,-.47,-.8]])
    matrix=np.c_[linear, [SIZE[0]/2,SIZE[1]*.58]-linear@c]
    selection=(np.abs(cloud[:,0]-x_center) <= x_span*.54) & (np.abs(cloud[:,1]-y_center) <= y_span*.59)
    points=cloud[selection]
    order=np.argsort(points @ [0.5,-.85,.6])
    points=points[order]
    uv=np.rint(project(matrix,points)).astype(int)
    keep=(uv>=0).all(axis=1) & (uv < np.asarray(SIZE)).all(axis=1)
    uv,points=uv[keep],points[keep]
    image=np.empty((SIZE[1],SIZE[0],3),dtype=np.uint8); image[:]=CARD
    color=np.clip(np.array([59,103,115]) + points[:,2,None]*np.array([31,32,24]),0,255).astype(np.uint8)
    floor=points[:,2] < .07
    color[floor] = [55,104,99]
    image[uv[:,1],uv[:,0]]=color
    return Image.fromarray(image),matrix


def read_log(execution, row):
    with (execution / row["trace_file"]).open() as stream:
        pose=np.asarray([[float(x[k]) for k in ["time_s","x_m","y_m","z_m","yaw_rad","cmd_v_m_s"]]
                         for x in csv.DictReader(stream)])
    with (execution / row["clearance_file"]).open() as stream:
        clearance=np.asarray([float(x["footprint_clearance_to_occupied_or_unknown_m"]) for x in csv.DictReader(stream)])
    return np.c_[pose,clearance]


def preparation(package,execution):
    grid=np.load(package/"traversability.npz")
    collision=np.load(package/"collision.npz")
    cloud=np.load(package/"lidar_preview.npy")
    geom=np.r_[cloud, collision["floor_v"][::2]]
    cfg=json.loads((package/"navigation.json").read_text())
    routes=json.loads((package/"routes.json").read_text())
    summary=json.loads((execution/"collision_report.json").read_text())
    physx=json.loads((execution/"physx_execution.json").read_text())
    coordinates=json.loads((package/"coordinates.json").read_text())
    outcome={i["id"]:i for i in summary["executions"]}
    result={i["id"]:i for i in physx["executions"]}
    flat_map=color_image(grid)
    expanded_map=color_image(grid,True)
    reports=[routes["loop"],*routes["tests"]]
    panels=[]
    for case in reports:
        cid=case["id"]
        origin=grid["grid_origin_m"][:2]
        r=float(grid["resolution_m"])
        trace=read_log(execution,outcome[cid]) if cid in outcome else np.empty((0,7))
        row=outcome.get(cid,{})
        ref=np.asarray([p for l in case["legs"] for p in l["reference_base_xyz_m"]]
                       if "legs" in case else case.get("reference_base_xyz_m",[]))
        way=[]
        nominal=case.get("nominal",{}).get("reference_base_xyz_m",[])
        if "legs" in case:
            way=[leg["reference_base_xyz_m"][0] for leg in case["legs"]]
        if not len(ref):
            way=[list(origin+(np.asarray(case[k])+.5)*r)+[0] for k in ("start_ij","goal_ij")]
        key_pts=ref[:,:2] if len(ref) else np.asarray(way)[:,:2]
        view=choose_view(key_pts)
        current_map=map_background(grid,flat_map,view)
        footprint_map=map_background(grid,expanded_map,view)
        geometry,matrix=oblique(geom,view)
        name=NAMES.get(cid, ("拒绝未知目标 " if case.get("goal_cell_state")==-1 else "拒绝占据目标 ") + cid)
        barrier=None
        if "patch_ij_bounds_inclusive" in case:
            b=np.asarray(case["patch_ij_bounds_inclusive"])
            barrier=(origin+(b+[[0,0],[1,1]])*r).tolist()
        if cid=="closed_loop":
            note=f"5 个 waypoint · 回到起点偏差 {row['closed_loop_xyz_error_m']*1000:.2f} mm"
        elif cid.startswith("alternative"):
            hit="/World/ScenarioBarrier" in result[cid]["nominal_forced_sweep_colliders"]
            note="原路线扫掠触及测试障碍，替代路线执行通过" if hit else "原路线侵入 5 cm 安全边界，替代路线执行通过"
        elif cid=="narrow_passage":
            note="原 Proxy 通过 · 半径 0.42 m 的对照在两端均可站立但无法连通"
        elif cid=="dead_end":
            note=f"封路后起侧可达 {case['reachable_center_cells_after_seal']} 格 · 目标不可达 · 实体扫掠确认挡板"
        else:
            note="规划器拒绝目标 · 未启动执行"
        panels.append({"id":cid,"label":name,"note":note,"map":current_map,"inflated_map":footprint_map,
                       "geometry":geometry,"matrix":matrix,"view":view,"trace":trace,
                       "reference":ref,"waypoints":way,"nominal":nominal,"barrier":barrier,"metrics":row})
    return panels,summary,coordinates,cfg,flat_map,expanded_map


def build_html(out, package, panels, summary,coords,cfg,flat_map,expanded):
    rgb_dir=package/"rgb_independent"
    rgb=json.loads((rgb_dir/"manifest.json").read_text())
    stills=[{"src":jpg_url(rgb_dir/f["filename"]),**f} for f in rgb["frames"]]
    body={}
    for k,value in (("cases",panels),("coordinates",coords),("summary",summary),("config",cfg)):
        body[k]=value
    for i, panel in enumerate(panels):
        patch=panel.copy()
        for k in ("map","inflated_map","geometry"):
            patch[k]=as_url(patch[k])
        for k in ("matrix","reference","trace"):
            patch[k]=np.round(patch[k],6).tolist()
        body["cases"][i]=patch
    body["flat_overview"]=as_url(flat_map)
    body["inflated_overview"]=as_url(expanded)
    body["rgb"]=stills
    template=(Path(__file__).parent/"viewer.html").read_text()
    (out/"index.html").write_text(template.replace("/*__PATROL_DATA__*/",json.dumps(body,ensure_ascii=False)))


def draw_polyline(draw, xys, fill, width):
    p=[tuple(v) for v in xys]
    if len(p)>1:
        draw.line(p,fill=fill,width=width,joint="curve")


def draw_map(case,k):
    base=case["inflated_map"].copy()
    d=ImageDraw.Draw(base)
    v=case["view"]
    if case["barrier"] is not None:
        p=path_pixels(v,case["barrier"])
        x0,y0=p.min(axis=0); x1,y1=p.max(axis=0)
        d.rectangle((x0,y0,x1,y1),fill=RED)
    old=case["nominal"]
    if old:
        draw_polyline(d,path_pixels(v,np.asarray(old)[:,:2]),RED,3)
    ref=case["reference"]
    if len(ref):
        draw_polyline(d,path_pixels(v,ref[:,:2]),AMBER,2)
    for i, p in enumerate(case["waypoints"]):
        x,y=path_pixels(v,[p[:2]])[0]
        color=RED if len(case["trace"])==0 and i==1 else AMBER
        d.ellipse((x-6,y-6,x+6,y+6),fill=color,outline=CARD,width=2)
        text(d,(x+8,y-11),f"W{i}" if case["id"]=="closed_loop" else ("起点" if i==0 else "目标"),FRESH,12)
    if len(case["trace"]):
        trace=case["trace"][:k+1]
        draw_polyline(d,path_pixels(v,trace[:,1:3]),TEAL,4)
        x,y=path_pixels(v,[trace[-1,1:3]])[0]
        yaw=trace[-1,4]
        d.ellipse((x-7,y-7,x+7,y+7),fill=TEAL,outline=DARK,width=2)
        d.line((x,y,x+math_cos(yaw)*17,y-math_sin(yaw)*17),fill=FRESH,width=2)
    text(d,(16,15),"北 +Y",FRESH,13)
    length=v[2]
    d.line((22,331,22+length,331),fill=FRESH,width=2)
    text(d,(22,333),"1 m",FRESH,11)
    return base


def draw_oblique(case,k):
    base=case["geometry"].copy()
    d=ImageDraw.Draw(base)
    matrix=case["matrix"]
    ref=case["reference"]
    if len(ref):
        draw_polyline(d,project(matrix,ref+[0,0,.045]),AMBER,2)
    if len(case["trace"]):
        trace=case["trace"][:k+1]
        draw_polyline(d,project(matrix,trace[:,1:4]+[0,0,.045]),TEAL,3)
        x,y=project(matrix,trace[-1,1:4]+[0,0,.16])[0]
        d.rounded_rectangle((x-9,y-10,x+9,y+9),radius=3,fill=TEAL,outline=DARK,width=2)
    if case["barrier"] is not None:
        lo,hi=case["barrier"]
        p=np.asarray([[lo[0],lo[1],0],[hi[0],hi[1],0],[hi[0],hi[1],.8],[lo[0],lo[1],.8]])
        d.polygon([tuple(i) for i in project(matrix,p)],fill=RED)
    return base


from math import cos as math_cos, sin as math_sin


def render_video(panels,summary,out,ffmpeg):
    width,height=1280,720
    fps=20
    cmd=[str(ffmpeg),"-hide_banner","-loglevel","error","-nostdin","-f","rawvideo","-pix_fmt","rgb24",
         "-video_size",f"{width}x{height}","-framerate",str(fps),"-i","-","-c:v","libx264","-threads","4",
         "-preset","fast","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(out/"patrol.mp4")]
    frame_count=0
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
        for case in panels[:7] + [panels[7],panels[11]]:
            trace=case["trace"]
            count=210 if case["id"]=="closed_loop" else 65 if len(trace) else 46
            for f in range(count):
                k=min(len(trace)-1, int(f*(len(trace)-1)/max(1,count-12))) if len(trace) else 0
                canvas=Image.new("RGB",(width,height),DARK)
                d=ImageDraw.Draw(canvas)
                text(d,(34,23),"FLY2TWIN   /   PHASE V",TEAL,19)
                text(d,(34,55),case["label"],FRESH,40)
                text(d,(35,114),case["note"],PALE,20)
                text(d,(35,169),"米制三态与 Proxy 路径",FRESH,20)
                text(d,(680,169),"LiDAR 地面与几何回放",FRESH,20)
                canvas.paste(draw_map(case,k).resize((565,424)),(35,207))
                canvas.paste(draw_oblique(case,k).resize((565,424)),(680,207))
                if len(trace):
                    t,x,y,z,yaw,cmd_v,clear=trace[k]
                    msg=f"模拟 {t:5.1f} / {trace[-1,0]:.1f} s    ·    指令 {cmd_v:.2f} m/s    ·    此刻包络净距 {clear:.3f} m"
                else:
                    msg="规划拒绝     ·     保持起点"
                text(d,(36,647),msg,FRESH,20)
                text(d,(36,682),"Isaac Sim 5.0.0 CPU PhysX   ·   provisional 运动学代理   ·   播放时间压缩",PALE,13)
                text(d,(684,651),"自由",INFLATED,16); text(d,(760,651),"占据",OCCUPIED,16)
                text(d,(836,651),"未知",PALE,16); text(d,(912,651),"计划",AMBER,16)
                text(d,(988,651),"实轨",TEAL,16); text(d,(1064,651),"人工障碍",RED,16)
                encoder.stdin.write(canvas.tobytes())
                frame_count+=1
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg video encoding failed")
    check=subprocess.run([str(ffmpeg),"-hide_banner","-v","error","-i",str(out/"patrol.mp4"),"-f","null","-"],
                         check=True,capture_output=True)
    write_json(out/"video_receipt.json",{"decode_complete":check.returncode==0,"width":width,"height":height,
               "frames":frame_count,"fps":fps,"duration_s":frame_count/fps,"sha256":sha(out/"patrol.mp4")})


def main(package,execution,out,ffmpeg):
    panels,summary,coords,cfg,flat_map,expanded=preparation(package,execution)
    flat_map.resize((840,720),Image.Resampling.NEAREST).save(out/"tristate_full.png")
    expanded.resize((840,720),Image.Resampling.NEAREST).save(out/"footprint_full.png")
    render_video(panels,summary,out,ffmpeg)
    build_html(out,package,panels,summary,coords,cfg,flat_map,expanded)
    print("Media rendered",out/"index.html",out/"patrol.mp4")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("package","execution","out","ffmpeg"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    main(args.package,args.execution,args.out,args.ffmpeg)
