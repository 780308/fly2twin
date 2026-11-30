"""Render a calibrated 30 second Truck walkthrough directly from the exported SH3 PLY."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch

from recon.gaussian.render import render
from recon.geometry.transforms import resize_K
from recon.io.common import digest, dump
from scripts.reproduction.fit_scene import load_export


def trajectory(data, scene, count, timed):
    train = np.isin(data['frame_ids'],scene['capture_corridor']['training_frame_ids'])
    poses, ids = data['c2w'][train], data['frame_ids'][train]
    anchors = data['timestamp_ns'][train].astype(float) if timed else np.arange(len(ids),dtype=float)
    if len(anchors)<2 or (np.diff(anchors)<=0).any():
        raise ValueError('Need at least two strictly ordered training camera anchors')
    anchors = (anchors-anchors[0])/(anchors[-1]-anchors[0])
    # 24 s along the acquisition and 6 s departing sideways from its middle segment.
    near = round(count*.8)
    t = np.r_[np.linspace(0,1,near),np.linspace(.40,.60,count-near)]
    left = np.clip(np.searchsorted(anchors,t,side='right')-1,0,len(ids)-2)
    weight = (t-anchors[left])/(anchors[left+1]-anchors[left])
    result = np.repeat(np.eye(4)[None],count,axis=0)
    result[:,:3,:3] = Slerp(anchors,Rotation.from_matrix(poses[:,:3,:3]))(t).as_matrix()
    result[:,:3,3] = poses[left,:3,3]*(1-weight[:,None])+poses[left+1,:3,3]*weight[:,None]
    rad = scene['world_from_normalized']['meters_per_unit']
    offset = np.r_[np.zeros(near),.09*rad*np.sin(np.linspace(0,np.pi,count-near))**2]
    result[:,:3,3] += result[:,:3,0]*offset[:,None]
    cal = data['K'][train]
    intrinsics = cal[left]*(1-weight[:,None,None])+cal[left+1]*weight[:,None,None]
    return result,intrinsics,ids[left],ids[left+1],weight,offset,near


@torch.inference_mode()
def run_video(run, width, fps, seconds, use_pts):
    out=run/'video'; out.mkdir(parents=True,exist_ok=True)
    scene=json.loads((run/'export/scene.json').read_text())
    with np.load(run/'export/cameras.npz') as data:
        N=round(seconds*fps)
        poses,K,left,right,weight,offset,near=trajectory(data,scene,N,use_pts)
        w,h=map(int,data['resolution'])
    height=2*round(width*h/w/2)
    K=resize_K(K,width,height,w,h); K[:,:2,2]+=.5
    np.savez_compressed(out/'frames.npz',c2w_work=poses,K_raster=K,left_train_id=left,right_train_id=right,
                        fraction=weight,lateral_offset_work=offset,fps=fps,exploration_starts=near)
    norm=scene['world_from_normalized']; radius=norm['meters_per_unit']
    model=load_export(run/'export/gaussians.ply',norm['center'],radius)
    p=poses.copy(); p[:,:3,3]=(p[:,:3,3]-norm['center'])/radius
    p=torch.tensor(p,device='cuda',dtype=torch.float32); k=torch.tensor(K,device='cuda',dtype=torch.float32)
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{width}x{height}',
         '-framerate',str(fps),'-i','-','-c:v','libx264','-threads','4','-preset','fast','-crf','18',
         '-pix_fmt','yuv420p','-movflags','+faststart',str(out/'walkthrough.partial.mp4')]
    rows=[]; samples={}; worst={}; last=None; started=time.perf_counter()
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
        try:
            for i in range(N):
                rgba,alpha,_=render(model,p[i:i+1],k[i:i+1],width,height,depth=True)
                buf=rgba[0].cpu().numpy(); a=alpha[0,:,:,0].cpu().numpy()
                rgb=np.rint(np.clip(buf[:,:,:3],0,1)*255).astype('u1'); z=buf[:,:,3]*radius
                tile=cv2.resize(rgb,(192,108),interpolation=cv2.INTER_AREA).astype(float)/255
                delta=float(np.abs(tile-last).mean()) if last is not None and i!=near else None; last=tile
                good=(a>.5)&np.isfinite(z)&(z>0)
                phase='capture' if i<near else 'exploration'
                row=dict(frame=i,seconds=i/fps,segment=phase,alpha_lt_01=float((a<.1).mean()),
                         adjacent_rgb_mae=delta,median_depth_work=float(np.median(z[good])) if good.any() else None)
                rows.append(row)
                def diagnostic():
                    depth_img=cv2.applyColorMap(np.uint8(np.clip(z/4,0,1)*255),cv2.COLORMAP_TURBO)
                    depth_img[~good]=0
                    tiles=[rgb[...,::-1],cv2.cvtColor((a*255).astype('u1'),cv2.COLOR_GRAY2BGR),depth_img]
                    return np.hstack([cv2.resize(x,(240,round(height*240/width))) for x in tiles])
                if i in [0,near//3,2*near//3,near-1,near+(N-near)//2,N-1]: samples[i]=diagnostic()
                if phase not in worst or row['alpha_lt_01']>worst[phase][0]: worst[phase]=(row['alpha_lt_01'],i,diagnostic())
                cv2.putText(rgb,f'{phase}  {i/fps:.1f}s',(12,height-14),cv2.FONT_HERSHEY_SIMPLEX,.55,(235,235,235),1,cv2.LINE_AA)
                encoder.stdin.write(rgb.tobytes())
        finally:
            encoder.stdin.close()
        if encoder.wait(): raise RuntimeError('ffmpeg encoding failed')
    video=out/'walkthrough.mp4'; (out/'walkthrough.partial.mp4').replace(video)
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_streams','-of','json',str(video)]))['streams'][0]
    assert int(probe['nb_read_frames'])==N and probe['codec_name']=='h264'
    for _,index,img in worst.values(): samples[index]=img
    blocks=[]
    for idx,img in sorted(samples.items()):
        cv2.putText(img,f'{idx/fps:.2f}s',(5,16),cv2.FONT_HERSHEY_SIMPLEX,.5,(250,250,250),1,cv2.LINE_AA); blocks.append(img)
    cv2.imwrite(str(out/'diagnostic.jpg'),np.vstack(blocks))
    with (out/'per-frame.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]); writer.writeheader();writer.writerows(rows)
    dump(out/'report.json',dict(seconds=N/fps,resolution=[width,height],fps=fps,decoded_frames=N,codec=probe['codec_name'],
         exploration_begins_s=near/fps,trajectory_parameter='source PTS' if use_pts else 'ordered training cameras',
         max_offset_work=float(offset.max()),gpu_render_and_encode_wall_s=time.perf_counter()-started,
         source_sha256=digest(run/'export/gaussians.ply'),video_sha256=digest(video),
         worst_alpha={phase:rows[index] for phase,(_,index,_) in worst.items()},
         largest_adjacent_difference=max((r for r in rows if r['adjacent_rgb_mae'] is not None),key=lambda r:r['adjacent_rgb_mae'])))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path);parser.add_argument('--width',type=int,default=960)
    parser.add_argument('--fps',type=int,default=24);parser.add_argument('--seconds',type=int,default=30)
    parser.add_argument('--pts',action='store_true');args=parser.parse_args()
    run_video(args.run,args.width,args.fps,args.seconds,args.pts)
