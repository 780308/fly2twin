"""Anonymous PnP. The input contains no query pose, depth, routes or correctness data."""
from hashlib import sha256
import json
import sys
import time

import cv2
import numpy as np
import pnp

MODES = ('native','world','common_A','common_W','fill','blind_only','near','fill_near','grid')


def masks(uv,a,w):
    xy=np.floor(uv+.5).astype(int)
    x,y=xy.T
    assert np.all((xy>=0)&(xy<a.shape[::-1]))
    za=a[y,x]
    zw=w[y,x]
    va=np.isfinite(za)&(za>0)
    vw=np.isfinite(zw)&(zw>0)
    both=(za>=.5)&(za<=6)&(zw>=.5)&(zw<=6)
    near=vw&(zw<.5)
    return va,vw,both,near


def attempt(points,z,pose,K,keep=None,supplement=None):
    if keep is None:
        keep=np.ones(len(points),bool)
    idx,xyz=pnp.lift(points[:,2:4],z,K,pose)
    if supplement is not None:
        aux,extra=pnp.lift(points[:,2:4],supplement,K,pose)
        pick=~np.isin(aux,idx)
        idx=np.r_[idx,aux[pick]]
        xyz=np.vstack((xyz,extra[pick]))
        order=np.argsort(idx)
        idx,xyz=idx[order],xyz[order]
    valid=keep[idx]
    idx,xyz=idx[valid],xyz[valid]
    counts=dict(matches=len(points),depth=len(idx),index_sha=sha256(idx.astype('<i4').tobytes()).hexdigest())
    if len(points)<pnp.CONFIG['min_inliers']:
        est={'status':'INSUFFICIENT_MATCHES'}
    elif len(idx)<pnp.CONFIG['min_inliers']:
        est={'status':'INSUFFICIENT_DEPTH_MATCHES'}
    else:
        est=pnp.estimate(xyz,points[idx,:2],K)
    return {**counts,**est}


def main():
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    f=sys.stdin.buffer
    points,counts,slots,K,poses,a,w,grid=[np.load(f,allow_pickle=False) for _ in range(8)]
    assert not f.read(1) and counts.sum()==len(points)==len(grid)
    assert slots.shape==counts.shape and slots.shape[1]==5
    modes=MODES if len(w) else MODES[:1]
    start=np.r_[0,np.cumsum(counts)].reshape(-1)
    result={}
    for mode in modes:
        rows=[]
        for j,seq in enumerate(slots):
            t0=time.perf_counter()
            candidates=[]
            for rank,i in enumerate(seq):
                k=5*j+rank
                at=slice(start[k],start[k+1])
                p=points[at]
                keep=supp=None
                z=a[i]
                if mode=='grid':
                    p=p[grid[at]]
                elif mode!='native':
                    va,vw,both,near=masks(p[:,2:4],a[i],w[i])
                    if mode in ('world','common_W','blind_only','near'):
                        z=w[i]
                    if mode.startswith('common_'):
                        keep=both
                    if mode=='blind_only':
                        keep=near&~va
                    if mode=='near':
                        keep=near
                    if mode in ('fill','fill_near'):
                        supp=w[i]
                    if mode=='fill_near':
                        keep=va|near
                r=attempt(p,z,poses[i],K,keep,supp)
                candidates.append(dict(rank=rank+1,**r))
            gold=min((r for r in candidates if r['status']=='SOLVED'),
                     key=lambda r:(-r['inliers'],r['median_px'],r['rank']),default=None)
            rows.append(dict(attempts=candidates,chosen=gold['rank'] if gold else 0,seconds=time.perf_counter()-t0))
        result[mode]=rows
    json.dump(result,sys.stdout,allow_nan=False)


if __name__=='__main__':
    main()
