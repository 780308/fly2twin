"""Read stored conservative maps and independently solve component diameters."""
from collections import Counter, deque
from pathlib import Path
import csv
import json
import numpy as np
from scipy.ndimage import label

A=Path(__file__).resolve().parent
W=A.parents[1]
H=W/'phase9_20261211'


def region(allowed,res,origin):
    a,n=label(allowed)
    sizes=np.bincount(a.ravel())[1:]
    region=np.argwhere(a==np.argmax(sizes)+1)
    pts={tuple(p) for p in region}
    diam=0
    for p in pts:
        visited={p:0}; todo=deque([p]);
        while todo:
            a0,b0=todo.popleft()
            for q in [(a0-1,b0),(a0+1,b0),(a0,b0-1),(a0,b0+1)]:
                if q in pts and q not in visited:
                    visited[q]=visited[(a0,b0)]+1;todo.append(q)
        diam=max(diam,max(visited.values()))
    return {'four_neighbour_components':sorted(sizes.tolist(),reverse=True),'maximum_component_graph_diameter_m':float(diam*res),'max_no_revisit_grid_distance_bound_m':float((max(sizes)-1)*res),'largest_component_xy_bounds_m':np.vstack((region.min(axis=0),region.max(axis=0))).tolist()}


m1=[]; m2=[]; out={}
for d,q in [('nav_tum_map_002','nav_tum_route_001'),('eng_map_001','eng_route_002')]:
    sm=np.load(H/d/'observed_free_map.npz'); cm=np.load(H/d/'conservative_navigation_map.npz'); ss=sm['state_2d']; res=float(cm['resolution_m']); ori=cm['grid_origin_m'][:2]; rr=json.loads((H/q/'route.json').read_text()); points=np.asarray(rr['waypoints_xy_m']); cameras=sm['camera_xyz_m'];
    out[d]={**region(cm['center_allowed'],res,ori),'plan_length_m':float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()),'pixel_states':dict(Counter(ss.ravel().astype(str))),'sampled_camera_centres':len(cameras),'camera_xyz_aabb':np.stack((cameras.min(0),cameras.max(0))).tolist()}
    m1.append(ss);m2.append(sm)
new=(m1[0]==-1)&(m1[1]==0); col=m2[1]['column_clear_frames']; flo=m2[1]['dense_floor_frames'];
out['engineering_change']={'strict_unknown_to_engineering_free':int(new.sum()),'strict_occupied_removed':int(((m1[0]==1)&(m1[1]!=1)).sum()),'strict_free_removed':int(((m1[0]==0)&(m1[1]!=0)).sum()),'minimum_raw_clear_frames':int(col[new].min()),'minimum_raw_floor_frames':int(flo[new].min()),'maximum_body_hit_frames':int(m2[1]['body_hit_frames'][new].max())}
for d in ('nav_tum_map_001','nav_tum_map_002'):
    with (A.parent/'t3_holdout_001/frames.csv').open() as s: hold={r['depth'] for r in csv.DictReader(s)}
    with (H/d/'input_depth_manifest.csv').open() as s: used={r['depth_file'] for r in csv.DictReader(s)}
    out.setdefault(d,{})['t3_new_holdout_depth_files_already_used']=[len(hold&used),len(hold),len(used)]
(A/'maps_independent.json').write_text(json.dumps(out,indent=2)+'\n')
