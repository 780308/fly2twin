"""Recompute swept clearance directly against occupied and unknown grid boxes."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt,label

A=Path(__file__).resolve().parent
B=A.parent
W=B.parent
H=W/'phase9_20261211'


def clearance(grid, traj):
    d=np.load(grid); g=d['state_2d']; origin=d['grid_origin_m'][:2]; c=float(d['resolution_m']);
    centers=origin+(np.argwhere(g!=0)+.5)*c
    tree=cKDTree(centers)
    with traj.open() as stream: rows=list(csv.DictReader(stream))
    p=np.array([[float(r['x_m']),float(r['y_m'])] for r in rows]);
    step=np.linalg.norm(np.diff(p, axis=0),axis=1); assert step.max() <= min(.01,c*.125)
    upper=origin+np.asarray(g.shape)*c
    boundary=np.min(np.c_[p-origin,upper-p],axis=1)
    lookup=tree.query_ball_point(p,.75+np.sqrt(.5)*c)
    D=np.asarray([min(.75,float(np.min(np.linalg.norm(np.maximum(np.abs(centers[indices]-point)-c/2,0),axis=1)))) if len(indices) else .75 for point,indices in zip(p,lookup,strict=True)])
    radius=float(d['envelope_radius_m']); span=np.minimum(np.minimum(boundary[1:],boundary[:-1]),np.minimum(D[1:],D[:-1])-step*.5)-radius
    worst=int(span.argmin()); reported=float(rows[worst+1]['map_swept_clearance_m'])
    return {'independent_minimum_m':float(span[worst]),'independent_worst_tick':worst+1,'logged_clearance_at_worst_tick_m':reported,'min_logged_m':min(float(r['map_swept_clearance_m']) for r in rows),'gate_m':float(d['min_margin_m']),'all_steps':len(span),'margin_m':float(span[worst]-d['min_margin_m'])}


anchors={
    'tum_strict':(H/'nav_tum_usd_002/costmap.npz',H/'nav_tum_physx_001/trajectory_tum_patrol.csv'),
    'tum_engineering_T0':(B/'native_t0_package_002/costmap.npz',B/'native_t0_film_001/trajectory_tum_patrol.csv'),
    'tum_engineering_T3':(B/'native_t3_package_001/package/costmap.npz',B/'native_t3_physx_002/trajectory_tum_patrol.csv'),
    'kings_hall':(H/'nav_castle_usd_001/costmap.npz',H/'nav_castle_record_005/trajectory_castle_patrol.csv'),
}
report={name:clearance(*a) for name,a in anchors.items()}
old=np.load(W/'phase8_20261210/package_001/costmap.npz');
source=old['state_2d']==0; r,m=float(old['envelope_radius_m']),float(old['min_margin_m']); c=.02;
xy=np.repeat(np.repeat(source,5,axis=0),5,axis=1); D=distance_transform_edt(xy)*c-c/np.sqrt(2);
report['historical_126']={}
for name,clear in [('fine_uninflated',0),('footprint',r),('footprint_and_margin',r+m),('footprint_margin_and_reserve',r+m+.012)]:
    mask=xy&(D>=clear); components,n=label(mask); sizes=np.bincount(components.ravel())[1:];
    report['historical_126'][name]={'threshold_m':clear,'cells':int(mask.sum()),'largest_4connected_cells':int(sizes.max())}
(A/'clearance_independent.json').write_text(json.dumps(report,indent=2)+'\n')
