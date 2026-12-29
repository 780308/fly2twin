"""Apply Phase XIV Q5/Q20 and appearance metrics without hard-coded ICL metadata."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from scripts.phase12.runtime import read,sha,write
from scripts.phase12.appearance import read_rgb
from scripts.phase14.quality import reference_masks,prediction,depth_counts,perceptual,table
from .room import validate_frames
from .room_sensor import SCENE


def score(request,target,candidate,split,run_id,out):
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    metric=LearnedPerceptualImagePatchSimilarity(net_type='alex',normalize=True).eval()
    spec=read(request)
    validate_frames(spec,spec['frames'])
    reference=read(target/'manifest.json')
    asset=read(candidate/'manifest.json')
    for m in (reference,asset):
        assert m['scene']==SCENE and m['requests_sha256']==sha(request)
    assert reference['mode']=='rgbd' and reference['status']=='PASS'
    rows,bands=[],[]
    for camera,truth,pred in zip(spec['frames'],reference['frames'],asset['frames'],strict=True):
        assert all(truth[k]==v for k,v in camera.items()) and camera['id']==pred['id']
        assert all(sha(target/truth[k])==truth['sha256'][k] for k in ('rgb','z'))
        z=np.load(target/truth['z'])
        image=read_rgb(target/truth['rgb'])
        masks=reference_masks(z,np.asarray(camera['c2w']),np.asarray(camera['K']))
        est,valid,rgb,_=prediction(candidate,pred)
        assert int(masks['all'].sum())==truth['reference_valid']
        detail={k:depth_counts(z,est,valid,m) for k,m in masks.items()}
        identity=dict(run=run_id,scene=SCENE,split=split,segment=camera['segment'],site=camera['site'],
                      height_cm=round(camera['height_m']*100),id=camera['id'],asset=asset['asset'])
        psnr,lpips=perceptual(metric,image,rgb)
        rows.append(dict(**identity,**detail.pop('all'),status=pred['status'],unsupported=int((~valid).sum()),
                         psnr_db=psnr,lpips=lpips,target_sha256=truth['sha256']['z'],z_sha256=pred.get('z_sha256')))
        bands.extend(dict(**identity,band=k,**v) for k,v in detail.items())
    table(out/'frames.csv',rows)
    table(out/'bands.csv',bands)
    write(out/'audit.json',dict(reference=sha(target/'manifest.json'),request=sha(request),
          observation=sha(candidate/'manifest.json'),frames=len(rows),empty=sum(r['status']=='EMPTY' for r in rows),
          failed=sum(r['status']=='ERROR' for r in rows)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('request','target','candidate','out','split','run-id'):
        p.add_argument('--'+name,type=str if name in ('split','run-id') else Path,required=True)
    score(**vars(p.parse_args()))
