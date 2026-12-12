"""Fuse opacity-supported model depths from the exact train-camera atlas into a metric cloud."""
import json

import numpy as np
from recon.io.ply import write_ply
from scripts.phase9.visual.input_data import digest


def samples(rgbd, alpha, pose, K):
    raster=rgbd[::4,::4]
    depth=raster[...,3]
    valid=(alpha[::4,::4]>=.6)&np.isfinite(depth)&(depth>=.35)&(depth<=5.0)
    y,x=np.nonzero(valid)
    rays=np.column_stack((x*4,y*4,np.ones(len(x))))@np.linalg.inv(K).T
    world=(rays*depth[valid,None])@pose[:3,:3].T+pose[:3,3]
    return world.astype('f4'), np.clip(raster[valid,:3],0,1)


def fuse(arrays, path, frames, reference):
    xyz,rgb=(np.concatenate(values) for values in zip(*arrays))
    grid=np.floor(xyz/.02).astype('i4')
    _, inv=np.unique(grid,axis=0,return_inverse=True)
    count=np.bincount(inv)
    def average(data):
        return np.column_stack([np.bincount(inv,weights=d)/count for d in data.T])
    means=average(xyz);colors=np.rint(255*average(rgb)).astype('u1')
    vertex=np.empty(len(count),dtype=[(k,'f4') for k in 'xyz']+[(k,'u1') for k in ('red','green','blue')])
    for k,col in zip('xyz',means.T):vertex[k]=col
    for k,col in zip(('red','green','blue'),colors.T):vertex[k]=col
    write_ply(path,vertex)
    path.with_suffix('.json').write_text(json.dumps(dict(source_ply_sha256=digest(reference),train_frames=frames,
        output_sha256=digest(path),voxel_m=.02,alpha_min=.6,z_range_m=[.35,5.0],stride=4,
        raw_points=len(xyz),fused_points=len(vertex),color='same SH3-rendered RGB as expected optical-z; mean in each occupied voxel',
        bounds_m=[means.min(axis=0).tolist(),means.max(axis=0).tolist()]),indent=2)+'\n')
