"""Create local spatial and telemetry replays from original 120 Hz PhysX traces."""
import argparse
import base64
import csv
import io
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[3]/'fly2twin_work'
BIN=WORK.parent/'s20_work/calibration_environment/li_init_ros1/bin'
REG='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
BOLD='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
FONTS={s:ImageFont.truetype(REG,s) for s in [13,15,18,24]}
TITLE=ImageFont.truetype(BOLD,28)
COLORS=[(45,54,65),(197,213,207),(122,83,79)]
NAMES=dict(closed_loop='闭环',straight='直线',turn='转弯',narrow='紧通带',detour='预置障碍绕行',
           controlled_contact='接触停车阳性',unexpected_obstacle='在线感知与重规划',drop_and_settle='重力下落',
           straight_2m='2 m 直行',left_90deg='左转 90°',right_90deg='右转 90°',rectangle='矩形闭环',
           brake_0p10='低速制动',brake_0p20='高速制动',wall_contact='接触停车阳性')
COLS=['t_s','x_m','y_m','z_m','yaw_rad','speed_m_s','left_wheel_rad_s','right_wheel_rad_s',
      'floor_force_N','impact_force_N','map_swept_clearance_m','tracking_error_m']


def url_image(img):
    buf=io.BytesIO();img.save(buf,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()


def backdrop(state):
    rgb=np.array(COLORS,dtype='uint8')[state+1]
    return Image.fromarray(np.flipud(rgb.transpose(1,0,2)))


def viewport(points,width,height):
    mn=points.min(0);mx=points.max(0)
    center=(mn+mx)/2
    span=np.maximum(mx-mn,.30)+.60
    scale=min((width-64)/span[0],(height-64)/span[1])
    return center,scale


def transform(p, center, scale, box):
    return ((p[0]-center[0])*scale+(box[0]+box[2])/2,
            (center[1]-p[1])*scale+(box[1]+box[3])/2)


def bg_image(grid, origin, center, scale, box):
    w,h=box[2]-box[0],box[3]-box[1]
    if grid is None:return Image.new('RGB',(w,h),COLORS[1])
    left=center[0]-w/(2*scale);top=center[1]+h/(2*scale)
    # Output pixels -> source pixels, with the real map's Y direction reversed.
    m=1/(scale*.1); coeff=(m,0,(left-origin[0])/.1,0,m,grid.height-(top-origin[1])/.1)
    return grid.transform((w,h),Image.Transform.AFFINE,coeff,Image.Resampling.NEAREST,fillcolor=COLORS[0])


def paint_case(run, arr, case, grid, origin, scene, clip):
    w,h=1000,580;box=(22,90,686,516)
    ref=np.array(case['waypoints_xy_m'])
    center,scale=viewport(np.vstack([arr[:,1:3],ref]),box[2]-box[0],box[3]-box[1])
    def pt(p):return transform(p,center,scale,box)
    base=Image.new('RGB',(w,h),(16,26,32));d=ImageDraw.Draw(base)
    d.text((22,12),scene,font=TITLE,fill=(237,244,239))
    d.text((24,55),NAMES.get(case['id'],case['id'])+'  /  '+run['id'],font=FONTS[18],fill='#a7c6be')
    base.paste(bg_image(grid,origin,center,scale,box),box[:2])
    for obj in case.get('fixture_boxes',[]):
        xy=np.array(obj['center'][:2]);size=np.array(obj['size'][:2])/2
        lo=pt(xy-size);hi=pt(xy+size)
        d.rectangle((lo[0],hi[1],hi[0],lo[1]),fill='#ae4e29')
    if len(ref)>1:d.line([pt(p) for p in ref],fill='#ffb833',width=4)
    for p in ref:
        x,y=pt(p);d.ellipse((x-3,y-3,x+3,y+3),fill='#855000')
    scale_m=.2 if scale>240 else .5
    d.line((42,488,42+scale*scale_m,488),fill='black',width=3)
    d.text((42,458),f'{scale_m:g} m',font=FONTS[15],fill='black')
    d.text((24,529),'黄 计划路线     青 PhysX 实轨     桔 测试夹具',font=FONTS[15],fill='#e3e9e4')
    d.text((24,552),'地面占据投影   浅绿 可通行单元  ·  棕 占据  ·  灰 未知' if grid else '平地测试场    ·    仿真时间与距离均来自物理状态',font=FONTS[13],fill='#b6c4ca')
    d.text((716,90),'物理状态回读',font=FONTS[24],fill='#e1f1ee')
    duration=arr[-1,0]
    for label,k in [('位置跟踪 RMSE', 'tracking_rmse_m'),('路径长度','path_length_m')]:
        value=run.get(k)
        if value is not None:d.text((716,415 if k.startswith('tracking') else 453),f'{label}   {value:.4f} m',font=FONTS[15],fill='#b9d0c9')
    d.text((716,502),f"采样 {run['samples_n']:,} 次  ·  120 Hz",font=FONTS[15],fill='#c2d5d0')
    trace=[pt(p) for p in arr[:,1:3]]
    # Preserve complete time ranges; representative repetitions are identified.
    frames=max(3,math.ceil(duration*12/2))
    for j in range(frames):
        t=duration*j/(frames-1);i=min(np.searchsorted(arr[:,0],t),len(arr)-1)
        im=base.copy();draw=ImageDraw.Draw(im)
        for event in case.get('sensor_events',[]):
            if event['t_s']<=arr[i,0]:
                if event.get('waypoints_xy_m'):
                    draw.line([pt(p) for p in event['waypoints_xy_m']],fill='#843ddb',width=4)
                px,py=pt(event['xy_m']); draw.ellipse((px-4,py-4,px+4,py+4),fill='#833abc')
                label='射线发现障碍' if event['event']=='first_detection' else '实车模型停稳 · 在线改道'
                draw.rectangle((24,91,265,126),fill='#26373b')
                draw.text((32,96),label,font=FONTS[18],fill='#debaff')
        if i:draw.line(trace[:i+1],fill='#037c77',width=4)
        x,y=trace[i];r=.12371*scale;th=arr[i,4]
        draw.ellipse((x-r,y-r,x+r,y+r),outline='#105b60',width=2)
        draw.line((x,y,x+r*math.cos(th),y-r*math.sin(th)),fill='#13353b',width=4)
        for row,(name,val,unit) in enumerate([('仿真时间',arr[i,0],'s'),('机体速度',arr[i,5],'m/s'),
                ('左 / 右轮',f'{arr[i,6]:.2f} / {arr[i,7]:.2f}','rad/s'),('地面法向合力',arr[i,8],'N'),
                ('碰撞冲量 / 步长',arr[i,9],'N'),('机身高度 z',arr[i,3],'m')]):
            val=f'{val:.3f}' if isinstance(val,(np.floating,float)) else val
            draw.text((716,146+41*row),f'{name}   {val} {unit}',font=FONTS[15],fill='#dce8e4')
        clip.stdin.write(im.tobytes())
        if j==frames//2: yield im


def make(exe,plan,out):
    out.mkdir(exist_ok=False,parents=True)
    receipt=json.loads((exe/'physx_execution.json').read_text());model=json.loads((exe/'model.json').read_text())
    defs=json.loads((exe/'replay.json').read_text())
    name=receipt['name']
    scene={'flat':'平地  ·  差速底盘动力学','s20':'S20 九楼  ·  LiDAR 米制地面','tum':'TUM Freiburg1 Room  ·  RGB-D 米制地面','s20_l2':'S20 九楼  ·  车载射线闭环'}[name]
    cases={p['id']:p for p in defs['cases']}
    grid=None;origin=[0.,0.]; cloud=[]
    if plan:
        g=np.load(plan/'costmap.npz');grid=backdrop(g['state_2d']);origin=g['grid_origin_m'][:2].tolist()
        if name.startswith('s20'):
            points=np.load(WORK/'phase5_20261208/p0_patrol_01/package/lidar_preview.npy')
        else:
            r=np.load(WORK/'phase2_20261201/m6_public_rgbd_01/recording/rays.npz')
            points=r['endpoints'][::24]
        grid.save(out/'map.png')
        allxy=np.vstack([np.asarray(c['waypoints_xy_m']) for c in defs['cases']])
        xymin,xymax=allxy.min(0)-1.7,allxy.max(0)+1.7
        points=points[((points[:,:2]>=xymin)&(points[:,:2]<=xymax)).all(axis=1)&(points[:,2]<2.3)]
        sampled=np.round(points[np.linspace(0,len(points)-1,min(len(points),9000),dtype=int)],3)
        cloud=sampled.tolist()
    video=out/'patrol_demo.mp4'
    args=[str(BIN/'ffmpeg'),'-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1000x580',
          '-r','12','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','22','-pix_fmt','yuv420p',
          '-threads','2','-movflags','+faststart',str(video)]
    clip=subprocess.Popen(args,stdin=subprocess.PIPE)
    payload=dict(scene=scene,origin=origin,map=url_image(grid) if grid else None,cloud=cloud,
                  columns=COLS,runs=[],video=video.name,model=model['name'],
                  usd=os.path.relpath(exe/('flat_ground_scene.usdc' if name=='flat' else 'dynamic_scene.usdc'),out),
                  evidence=os.path.relpath(exe/'physx_execution.json',out),run=exe.name)
    for run in receipt['executions']:
        rid=run['id']; case=cases[rid.split('_r0')[0]]
        with (exe/run['trajectory_file']).open() as f:
            rows=list(csv.DictReader(f))
        def numeric(row,k):
            return float(row[k]) if row.get(k) else np.nan
        arr=np.array([[numeric(row,k) for k in COLS] for row in rows])
        keep=np.unique(np.r_[np.arange(0,len(arr),12),len(arr)-1])
        data=[[round(x,5) if math.isfinite(x) else None for x in row] for row in arr[keep]]
        sensor=next(iter(exe.glob('**/live_events.json')),None)
        events=json.loads(sensor.read_text()) if sensor and case.get('live_sensor') else None
        payload['runs'].append(dict(id=rid,name=NAMES.get(case['id'],case['id']),ref=case['waypoints_xy_m'],
                 boxes=case.get('fixture_boxes',[]),trace=data,samples=len(arr),passed=run['status']=='PASS',
                 rms=run.get('tracking_rmse_m'),source=os.path.relpath(exe/run['trajectory_file'],out),events=events))
        if events: case=dict(case,sensor_events=events['events'])
        if '_r0' not in rid or rid.endswith('_r01'):
            for frame in paint_case(run,arr,case,grid,origin,scene,clip):
                if case['id'] in ['rectangle','closed_loop','unexpected_obstacle'] or not (out/'preview.webp').exists():
                    frame.save(out/'preview.webp',quality=80)
    clip.stdin.close()
    if clip.wait():raise ValueError('ffmpeg failed')
    string=json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    (out/'index.html').write_text((HERE/'viewer.html').read_text().replace('/*PAYLOAD*/null',string))
    probe=subprocess.check_output([str(BIN/'ffprobe'),'-v','error','-count_frames','-select_streams','v:0',
            '-show_entries','stream=duration,nb_read_frames,width,height,codec_name','-of','json',str(video)],text=True)
    summary=dict(run=exe.name,html_cases=len(payload['runs']),points_3d=len(cloud),video_time_scale=2.,
                 codec=json.loads(probe)['streams'][0],display_rate_hz=10,source_rate_hz=120)
    (out/'video_receipt.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('execution',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--plan',type=Path);args=p.parse_args();make(args.execution,args.plan,args.output)
