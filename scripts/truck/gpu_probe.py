"""Run a native CUDA render and backward on measured Truck cameras and sparse points."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from recon.gaussian.render import initialize,render
from recon.geometry.transforms import resize_K
from recon.io.common import dump

p=argparse.ArgumentParser(description=__doc__);p.add_argument('prepared',type=Path);p.add_argument('out',type=Path)
a=p.parse_args();m=json.loads((a.prepared/'manifest.json').read_text())
ix=json.loads((a.prepared/'selection.json').read_text())['train_indices'][0]
with np.load(a.prepared/'cameras.npz') as z:
    points=z['points'];colors=z['colors'];pose=z['c2w'][ix:ix+1];K=z['K'][ix:ix+1]
torch.manual_seed(42)
s,_=initialize(points.astype('f4'),colors.astype('f4'),1)
w,h=320,round(320*m['resolution'][1]/m['resolution'][0])
K=resize_K(K,w,h,*m['resolution']); K[:,:2,2]+=.5
img,alpha,_=render(s,torch.tensor(pose,dtype=torch.float32,device='cuda'),torch.tensor(K,dtype=torch.float32,device='cuda'),w,h,degree=0)
row=m['frames'][ix]
rgb=cv2.cvtColor(cv2.imread(str(a.prepared/row['path'])),cv2.COLOR_BGR2RGB)
rgb=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA).astype('f4')/255
loss=(img[0]-torch.tensor(rgb,device='cuda')).abs().mean();loss.backward()
out=dict(frame=row['frame_id'],seed_points=len(points),size=[w,h],rgb_loss=float(loss),position_gradient_norm=float(s['means'].grad.norm()),
         covered_fraction=float((alpha>.1).float().mean()),peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
assert out['position_gradient_norm']>0 and out['covered_fraction']>0
dump(a.out,out);print(out)
