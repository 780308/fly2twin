"""Evaluate visible surface normals and 3D point error on the same measured edges."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scripts.phase10.training.inputs import TRAINING, old_survey


def normals(depth, valid, rays):
    xyz=rays*depth[...,None]
    ok=valid[1:-1,1:-1].copy()
    for sy,sx in ((slice(2,None),slice(1,-1)),(slice(None,-2),slice(1,-1)),
                  (slice(1,-1),slice(2,None)),(slice(1,-1),slice(None,-2))):
        ok &= valid[sy,sx]
    n=np.cross(xyz[1:-1,2:]-xyz[1:-1,:-2],xyz[2:,1:-1]-xyz[:-2,1:-1])
    length=np.linalg.norm(n,axis=-1)
    return n/np.maximum(length[...,None],1e-15),ok&(length>1e-12)


def run(candidate,output):
    survey=old_survey()
    rays=survey.native_rays
    rows=[]
    for split in ('legacy','extra'):
        for path in sorted((candidate/split).glob('*.npz')):
            with np.load(TRAINING/'dev_cache'/split/path.name) as target:
                measured=target['depth'];mask=target['mask']
            # Reject measured silhouettes and Kinect jumps >5 cm before measuring a normal.
            target_n, normal_domain=normals(measured,mask,rays)
            c=measured[1:-1,1:-1]
            for neighbor in (measured[:-2,1:-1],measured[2:,1:-1],measured[1:-1,:-2],measured[1:-1,2:]):
                normal_domain &= np.abs(c-neighbor)<=.05
            common=mask.copy()
            values={}
            for name,source in (('R0',TRAINING/'references/R0'/split/path.name),('best',path)):
                with np.load(source) as data:
                    depth=data['depth'];valid=(depth>0)&(data['alpha']>=.6)
                norm,support=normals(depth,valid,rays)
                normal_domain &= support
                common &= valid
                values[name]=(norm,depth)
            for name,(norm,depth) in values.items():
                d=np.sum(norm[normal_domain]*target_n[normal_domain],axis=1)
                angles=np.degrees(np.arccos(np.clip(d,-1,1)))
                distance=(np.abs(depth-measured)*np.linalg.norm(rays,axis=2))[common]
                rows.append(dict(arm=name,split=split,frame=int(path.stem),common_normals=int(len(angles)),
                                 common_points=int(len(distance)),normal_median_deg=float(np.median(angles)),
                                 normal_p90_deg=float(np.percentile(angles,90)),
                                 surface_p50_cm=float(np.median(distance)*100),
                                 surface_p90_cm=float(np.percentile(distance,90)*100)))
    with output.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result={}
    for name in ('R0','best'):
        arm=[r for r in rows if r['arm']==name]
        result[name]=dict(frames=len(arm),common_normals=sum(r['common_normals'] for r in arm),
                          common_points=sum(r['common_points'] for r in arm),
                          **{k:float(np.mean([r[k] for r in arm])) for k in ('normal_median_deg','normal_p90_deg','surface_p50_cm','surface_p90_cm')})
    output.with_suffix('.json').write_text(json.dumps(dict(method='mean of per-view quantiles; oriented optical normals via centered cross product; all 5 samples valid in both arms, measured neighboring z jumps <=5cm; point distance in XYZ on both-valid centers',arms=result),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('prediction',type=Path);p.add_argument('csv',type=Path)
    a=p.parse_args();run(a.prediction,a.csv)
