"""Apply the same fixed-camera coverage diagnostic to historical S20 assets."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from recon.io.common import digest,dump


def audit(root, label, dest):
    with (root/'input/views.json').open() as stream: rows=json.load(stream)
    with np.load(root/'geometry/off/initial.npz') as z: pts=z['points']
    depth=[r for r in rows if r['split']=='train' and r.get('depth') and Path(r['depth']).is_file()]
    dev=[r for r in rows if r['split']=='test']
    supports=np.array([r['c2w'] for r in depth]);out=[]
    for r in dev:
        cam=np.array(r['c2w']);K=np.array(r['K'])
        color=cv2.imread(r['image']);mask=cv2.imread(r['mask'],0)>0
        h,w=mask.shape
        if (w,h)!=(r['width'],r['height']): raise ValueError('Mask calibration mismatch')
        q=(pts-cam[:3,3]) @ cam[:3,:3]
        q=q[np.isfinite(q).all(1)&(q[:,2]>.001)]
        uv=q @ K.T;uv=np.rint(uv[:,:2]/uv[:,2:]).astype(int)
        u,v=uv[:,0],uv[:,1];valid=(u>=0)&(u<w)&(v>=0)&(v<h);u,v=u[valid],v[valid]
        valid=mask[v,u];u,v=u[valid],v[valid]
        # A bin counts once when a fused point projects into one of its valid pixels.
        grid=np.zeros(((h+7)//8,(w+7)//8),bool);grid[v//8,u//8]=True
        gy,gx=np.where(mask);domain=np.zeros_like(grid);domain[gy//8,gx//8]=True
        delta=np.linalg.norm(supports[:,:3,3]-cam[:3,3],axis=1);j=int(delta.argmin())
        ang=np.rad2deg(np.arccos(np.clip((np.trace(supports[j,:3,:3].T@cam[:3,:3])-1)/2,-1,1)))
        row=dict(arm=label,frame_id=r['id'],support_views=len(depth),cloud_points=len(pts),valid_pixels=int(mask.sum()),
                 occupied_8px_bins=int(grid.sum()),valid_8px_bins=int(domain.sum()),coverage=float(grid.sum()/domain.sum()),
                 nearest_support_id=depth[j]['id'],nearest_distance_source_units=float(delta[j]),nearest_angle_deg=float(ang))
        out.append(row)
        if r['id'] in [955,1050]:
            overlay=color.copy();green=np.repeat(np.repeat(grid,8,axis=0),8,axis=1)[:h,:w]
            overlay[green&mask]=(overlay[green&mask]*.6+np.array([35,185,110])*.4).astype('u1')
            overlay[~green&mask]=(overlay[~green&mask]*.5+np.array([45,55,210])*.5).astype('u1')
            cv2.imwrite(str(dest/f'{label}-{r["id"]}.jpg'),overlay)
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('s20',type=Path);ap.add_argument('output',type=Path)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True); rows=[]
    for version,stem in [('first','20261128_v1'),('expanded','20261128_coverage')]: rows+=audit(a.s20/stem,version,a.output)
    assert len(rows)==16 and len({r['frame_id'] for r in rows})==8
    with (a.output/'per-view.csv').open('w',newline='') as dest:
        writer=csv.DictWriter(dest,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    summary={v:{'dev_images':len(rr),'mean_8px_coverage':np.mean([r['coverage'] for r in rr]),
                'worst':min(rr,key=lambda r:r['coverage'])} for v in ('first','expanded')
             for rr in [[r for r in rows if r['arm']==v]]}
    dump(a.output/'summary.json',dict(arms=summary,domain='8x8 image bins containing at least one original valid mask pixel',
         off_clouds={s:digest(a.s20/s/'geometry/off/initial.npz') for s in ('20261128_v1','20261128_coverage')}))
