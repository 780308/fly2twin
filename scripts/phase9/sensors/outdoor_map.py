"""Build a local gravity-aligned LiDAR-only diagnostic map with scan-disjoint checks."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation
import subprocess
from outdoor_alignment import RUN, STORE, read_lio
from rosbags.rosbag1 import Reader
from outdoor_rtk import REPO, WORK


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    bag=RUN/'outdoor_lio_001/records/consumer_topics.bag'
    times,centres,clouds=read_lio(bag)
    with Reader(bag) as reader:
        c=next(c for c in reader.connections if c.topic=='/Odometry')
        poses=[STORE.deserialize_ros1(b,c.msgtype).pose.pose for _,_,b in reader.messages(connections=[c])]
    q=[(p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w) for p in poses]
    centres+=Rotation.from_quat(q).apply([-.011,-.02329,.04412])
    up=np.array(json.loads((RUN/'outdoor_align_001/results.json').read_text())['up_lio'])
    ax=np.array([1.,0,0]); ax-=ax.dot(up)*up; ax/=np.linalg.norm(ax)
    rotation=np.stack([ax,np.cross(up,ax),up])
    centres=centres@rotation.T
    step=.10
    origin=np.floor((centres.min(0)-[12,12,4])/step)*step
    dims=np.ceil((centres.max(0)+[12,12,4]-origin)/step).astype(int)+1
    sh=tuple(dims)
    hit=np.zeros(sh,'uint16');free=np.zeros(sh,'uint16')
    train_surface=[];check_surface=[]
    for i,(center,points) in enumerate(zip(centres,clouds)):
        points=points[::4]@rotation.T
        v=points-center
        d=np.linalg.norm(v,axis=1)
        keep=(d>=.5)&(d<=10)&(abs(v[:,2])<3.8)
        v,d,points=v[keep],d[keep],points[keep]
        below=(v[:,2]<-.25)&(d<6)
        # Split by complete scans before any plane fitting or voxel votes.
        if i%5==0:
            check_surface.append(points[below]);continue
        train_surface.append(points[below])
        idx=np.floor((points-origin)/step).astype(int)
        flat=np.ravel_multi_index(idx.T,sh)
        hit.ravel()[np.unique(flat)]+=1
        # Measured zero-width beams only. Each scan votes at most once per voxel.
        rr=np.arange(.15,10,.08)[None,:]
        ray,ds=np.nonzero(rr<(d[:,None]-.15))
        sample=center+v[ray]*(rr[0,ds]/d[ray])[:,None]
        cell=np.floor((sample-origin)/step).astype(int)
        free.ravel()[np.unique(np.ravel_multi_index(cell.T,sh))]+=1
    fit=np.concatenate(train_surface); chk=np.concatenate(check_surface)
    rng=np.random.default_rng(606)
    # A 0.8 m trajectory-height interval is never assumed. Fit measured returns.
    probe=fit[rng.choice(len(fit),min(12000,len(fit)),replace=False)]
    best_n=0
    for _ in range(300):
        tri=probe[rng.choice(len(probe),3,replace=False)]
        norm=np.cross(tri[1]-tri[0],tri[2]-tri[0]); norm/=max(np.linalg.norm(norm),1e-9)
        if abs(norm[2])<np.cos(np.deg2rad(12)):continue
        mask=np.abs((probe-tri[0])@norm)<.06
        if mask.sum()>best_n:
            best_n=mask.sum();best=mask
    if not best_n:raise ValueError('no gravity-compatible plane')
    ab=np.linalg.lstsq(np.column_stack([probe[best,:2],np.ones(best_n)]),probe[best,2],rcond=None)[0]
    xx,yy=np.indices(sh[:2])
    gz=ab[0]*(origin[0]+(xx+.5)*step)+ab[1]*(origin[1]+(yy+.5)*step)+ab[2]
    zz=origin[2]+(np.arange(sh[2])+.5)*step
    relative=zz[None,None,:]-gz[:,:,None]
    support=((abs(relative)<=.10)&(hit>=3)).any(axis=2)
    band=(relative>=.08)&(relative<=.33)
    occupied=((hit>=2)&band).any(axis=2)
    cleared=((free>=3)|~band).all(axis=2)&band.any(axis=2)
    state=np.zeros(sh,'uint8');state[free>=3]=1;state[hit>=2]=2
    planar=np.zeros(sh[:2],'uint8');planar[support&cleared&~occupied]=1;planar[occupied]=2
    dist=np.maximum(0.,distance_transform_edt(planar==1)*step-step*np.sqrt(2)/2)
    center_feasible=(planar==1)&(dist>=.134+.12071)
    np.savez_compressed(out/'occupancy_map.npz',state=state,hit_scans=hit,free_scans=free,
        origin=origin,resolution=step,R_gravity_from_lio=rotation)
    np.savez_compressed(out/'traversability_map.npz',state=planar,center_candidate=center_feasible,
        floor_evidence=support,plane_height=np.where(support,gz,np.nan),clearance_m=dist,origin=origin,resolution=step)
    # Mesh wraps actual repeated occupied samples within the robot height band,
    # including the floor, for debugging registration and unsupported gaps.
    solids=(hit>=3)&(relative>=-.12)&(relative<=.4)
    np.savez_compressed(out/'solid_cells.npz', mask=solids, origin=origin)
    m6=REPO/'study/phase2/2026-12-01/M6_navigation'
    tool=Path(__file__).with_name('outdoor_mesh.py')
    subprocess.run([str(WORK/'environment/native/bin/python'), '-B', str(tool), str(m6), str(out)],check=True)
    counts=json.loads((out/'mesh_counts.json').read_text())
    ij=np.floor((chk[:,:2]-origin[:2])/step).astype(int)
    direct=support[ij[:,0],ij[:,1]]
    resid=np.abs(chk[:,2]-(chk[:,:2]@ab[:2]+ab[2]))
    info=dict(role='Local FAST-LIO diagnostic; pose backend uses all scans; no RGB physics approval.',
        axes='xyz array index; 0 unknown, 1 observed free, 2 return',shape=dims.tolist(),
        odometry=len(centres),mapping_scans=sum(i%5!=0 for i in range(len(centres))),withheld_scans=sum(i%5==0 for i in range(len(centres))),
        floor_plane_z_from_xy=ab.tolist(),floor_slope_deg=float(np.degrees(np.arctan(np.linalg.norm(ab[:2])))),
        below_sensor_checker_points=len(chk),in_observed_support=int(direct.sum()),fraction_within_10cm_on_support=float(np.mean(resid[direct]<=.10)),
        median_p95_residual_on_support_m=np.percentile(resid[direct],[50,95]).tolist(),
        state_counts_3d=np.bincount(state.ravel(),minlength=3).tolist(),state_counts_2d=np.bincount(planar.ravel(),minlength=3).tolist(),
        supported_cells=int(support.sum()),candidate_centres=int(center_feasible.sum()),mesh_vertices=counts['vertices'],mesh_triangles=counts['triangles'],
        mesh_scope='Observed repeated LiDAR hit cells within [-0.12, 0.4] m of fitted plane. Voxel envelope has gaps and is not wheel support certification.')
    (out/'map.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
