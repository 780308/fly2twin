"""Recover supported 5 cm clearance cells from native RGB-D projection."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from numba import njit
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "navigation"))
from tum_map import digest, qualified_frames, read_native_depth

Z_BANDS = (.025, .060, .10, .14, .18, .215)
BEHIND_M = .012
REPEATS = 3


@njit(cache=False)
def observations(raw, pose, K, origin, cell, shape):
    """Native backprojection, per-frame floor heights and returns in the body."""
    h,w = raw.shape
    hits = np.zeros(shape, np.uint16)
    floors = np.zeros(shape, np.uint16)
    floor_sum = np.zeros(shape, np.float64)
    slope_sum = np.zeros(shape, np.float64)
    t = pose[:3,3]
    r = pose[:3,:3]
    for v in range(4,h-4):
        for u in range(4,w-4):
            d = raw[v,u]/5000.
            if d<.5 or d>6.:
                continue
            x_cam = (u-K[0,2])*d/K[0,0]
            y_cam = (v-K[1,2])*d/K[1,1]
            z = r[2,0]*x_cam+r[2,1]*y_cam+r[2,2]*d+t[2]
            if z < -.04 or z > Z_BANDS[-1]:
                continue
            x = r[0,0]*x_cam+r[0,1]*y_cam+r[0,2]*d+t[0]
            y = r[1,0]*x_cam+r[1,1]*y_cam+r[1,2]*d+t[1]
            gx,gy = int(np.floor((x-origin[0])/cell)), int(np.floor((y-origin[1])/cell))
            if not (0<=gx<shape[0] and 0<=gy<shape[1]):
                continue
            if z >= Z_BANDS[0]:
                hits[gx,gy] += 1
            if abs(z)>.04:
                continue
            left,right,up,down = raw[v,u-4]/5000.,raw[v,u+4]/5000.,raw[v-4,u]/5000.,raw[v+4,u]/5000.
            if min(left,right,up,down)<.5 or max(left,right,up,down)>6.:
                continue
            if max(left,right,up,down,d)-min(left,right,up,down,d)>.16:
                continue
            a0 = ((u+4-K[0,2])*right-(u-4-K[0,2])*left)/K[0,0]
            a1 = (v-K[1,2])*(right-left)/K[1,1]
            a2 = right-left
            b0 = (u-K[0,2])*(down-up)/K[0,0]
            b1 = ((v+4-K[1,2])*down-(v-4-K[1,2])*up)/K[1,1]
            b2 = down-up
            n0,n1,n2 = a1*b2-a2*b1,a2*b0-a0*b2,a0*b1-a1*b0
            norm = np.sqrt(n0*n0+n1*n1+n2*n2)
            if norm<=1e-7:
                continue
            cosang = abs(r[2,0]*n0+r[2,1]*n1+r[2,2]*n2)/norm
            if cosang < .965925826289:
                continue
            if hits[gx,gy] and z >= Z_BANDS[0]:
                # Horizontal ground near the survey zero is not an obstacle.
                hits[gx,gy] -= 1
            floors[gx,gy] += 1
            floor_sum[gx,gy] += z
            slope_sum[gx,gy] += np.arccos(min(1.,cosang))
    return hits,floors,floor_sum,slope_sum


@njit(cache=False)
def clear_columns(raw, pose, K, xy, cell):
    """Each complete AABB slab must have its whole image rectangle behind it."""
    h,w = raw.shape
    passed = np.zeros(len(xy),np.bool_)
    r = pose[:3,:3]
    for i in range(len(xy)):
        gx,gy = xy[i]
        x0,y0 = gx-pose[0,3],gy-pose[1,3]
        all_ok = True
        for k in range(len(Z_BANDS)-1):
            umin,umax,vmin,vmax,near,far = 1.e12,-1.e12,1.e12,-1.e12,1.e12,-1.e12
            for q in range(8):
                x=x0+(q%2)*cell
                y=y0+((q//2)%2)*cell
                z=Z_BANDS[k+q//4]-pose[2,3]
                a=x*r[0,0]+y*r[1,0]+z*r[2,0]
                b=x*r[0,1]+y*r[1,1]+z*r[2,1]
                c=x*r[0,2]+y*r[1,2]+z*r[2,2]
                near,far = min(near,c),max(far,c)
                if c<=.4:
                    all_ok=False
                    break
                u,v=K[0,0]*a/c+K[0,2],K[1,1]*b/c+K[1,2]
                umin,umax,vmin,vmax=min(umin,u),max(umax,u),min(vmin,v),max(vmax,v)
            if not all_ok:
                break
            lu,hu,lv,hv=int(np.floor(umin)),int(np.ceil(umax)),int(np.floor(vmin)),int(np.ceil(vmax))
            if lu<0 or lv<0 or hu>=w or hv>=h or far>5.95:
                all_ok=False
                break
            bound=max(2500.,(far+BEHIND_M)*5000.)
            # Center-first test accelerates the frequent masked/occluded cases.
            if not bound < raw[(lv+hv)//2,(lu+hu)//2] <= 30000:
                all_ok=False
                break
            for v in range(lv,hv+1):
                for u in range(lu,hu+1):
                    if not bound < raw[v,u] <= 30000:
                        all_ok=False
                        break
                if not all_ok:
                    break
            if not all_ok:
                break
        passed[i]=all_ok
    return passed


def grid_fields(state, cell, radius, margin, reserve):
    # EDT minus half-cell diagonal bounds true distance to blocked cell rectangles.
    clearance = np.maximum(0., ndimage.distance_transform_edt(
        np.pad(state == 0,1))[1:-1,1:-1]*cell-cell/np.sqrt(2))-radius
    center = (state==0)&(clearance>=margin+reserve)
    labels,_ = ndimage.label(center)
    return clearance,center,labels


def build(survey_dir, strict_dir, out, *, raw=None, supplied_frames=None):
    out.mkdir(parents=True,exist_ok=False)
    survey = json.loads((survey_dir/"survey.json").read_text())
    baseline = json.loads((strict_dir/"map_summary.json").read_text())
    cfg = baseline["config"]
    K = np.array(survey["TUM_recommended_ros_default_K"])
    data = Path(survey["dataset_root"]) if raw is None else raw.resolve(strict=True)
    with np.load(survey_dir/"survey.npz") as d:
        t = d["T_world_from_mocap"]
    if supplied_frames is None:
        frames, info = qualified_frames(data,survey_dir,t,cfg)
    else:
        frames, info = supplied_frames[0], dict(supplied_frames[1])
    with np.load(strict_dir/"conservative_navigation_map.npz") as d:
        strict=d["state_2d"]
        origin=d["grid_origin_m"]
        cell,radius,margin=(float(d[k]) for k in ("resolution_m","envelope_radius_m","min_margin_m"))
        old_labels=d["components"]
    with np.load(strict_dir/"observed_free_map.npz") as strict_3d:
        old_floor=strict_3d["floor_evidence_frames"]
    # Allow narrow gaps around all known floor observations, without choosing a route first.
    candidates=(strict<0)&ndimage.binary_dilation(old_floor>0,iterations=3)
    ij=np.argwhere(candidates)
    xy=origin[:2]+ij*cell
    floor_count=np.zeros_like(strict,dtype=np.uint16)
    hit_count=floor_count.copy()
    free_count=floor_count.copy()
    floor_sum=np.zeros_like(strict,dtype=float)
    floor_samples=floor_count.astype(np.uint32)
    slope_sum=floor_sum.copy()
    evidence=[]
    candidate_frames={}
    for i, (time, name), gap, pose in frames:
        depth=read_native_depth(data,name)
        hits,points,z,slope=observations(depth,pose,K,origin,cell,strict.shape)
        hit_count += hits>=2
        floor_count += points>=4
        floor_samples += points
        floor_sum += z
        slope_sum += slope
        keep=clear_columns(depth,pose,K,xy,cell)
        g=ij[keep]
        free_count[tuple(g.T)] += 1
        if len(g):
            candidate_frames[i]=np.flatnonzero(keep)
        evidence.append([i,time,name,float(gap),int((points>=4).sum()),int((hits>=2).sum()),int(keep.sum())])
        if i%150==0:
            print(i, len(g),int(((floor_count>=3)&(free_count>=3)).sum()),flush=True)
    # One-offs remain in the ledger, and repeated native endpoints veto clearance.
    dense_obstacle=hit_count>=REPEATS
    new=(strict<0)&(floor_count>=REPEATS)&(free_count>=REPEATS)&~dense_obstacle
    state=strict.copy()
    state[new]=0
    clearance,center,labels=grid_fields(state,cell,radius,margin,cfg["planning_reserve_m"])
    floor_z=np.divide(floor_sum,floor_samples,out=np.full_like(floor_sum,np.nan),where=floor_samples>0)
    # Keep previously admitted measured floor and add only independently supported floor.
    floor_slope=np.degrees(np.divide(slope_sum,floor_samples,out=np.full_like(floor_sum,np.nan),where=floor_samples>0))
    collision_floor=np.maximum(old_floor, np.where(new,floor_count,0))
    np.savez_compressed(out/"conservative_navigation_map.npz",state_2d=state,grid_origin_m=origin,
                        resolution_m=cell,envelope_radius_m=radius,min_margin_m=margin,
                        center_clearance_m=clearance,center_allowed=center,components=labels)
    np.savez_compressed(out/"observed_free_map.npz",state_2d=state,grid_origin_m=origin,resolution_m=cell,
                        floor_evidence_frames=collision_floor,floor_z_m=floor_z,floor_slope_deg=floor_slope,
                        direct_new_free=new,dense_floor_frames=floor_count,body_hit_frames=hit_count,
                        column_clear_frames=free_count,interpolated_ground_mask=np.zeros_like(new),
                        camera_xyz_m=np.array([p[:3,3] for *_,p in frames]))
    with (out/"native_depth_evidence.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["frame","timestamp","depth_file","mocap_gap_s","native_floor_cells","native_body_hits",
                    "certified_clear_columns"])
        w.writerows(evidence)
    frame_ids=np.array(list(candidate_frames), dtype=np.int64)
    counts=np.array([len(candidate_frames[i]) for i in frame_ids], dtype=np.int64)
    np.savez_compressed(out/"candidate_clear_provenance.npz",candidate_ij=ij,raw_frame_ids=frame_ids,
                        frame_offsets=np.r_[0,np.cumsum(counts)],
                        candidate_indices=(np.concatenate(list(candidate_frames.values())) if candidate_frames
                                           else np.empty(0, dtype=np.int64)))
    info.update(config=cfg,source_sha256=digest(Path(__file__)),
                strict_sha256=digest(strict_dir/"conservative_navigation_map.npz"),
                native_pixels_per_frame=640*480, native_candidate_columns=len(ij),
                column_z_slabs_m=Z_BANDS, column_depth_margin_m=BEHIND_M,
                original_state_counts={str(i):int((strict==i).sum()) for i in (-1,0,1)},
                engineering_state_counts={str(i):int((state==i).sum()) for i in (-1,0,1)},
                strict_largest_center=int(np.bincount(old_labels.ravel())[1:].max(initial=0)),
                engineering_components=sorted(np.bincount(labels.ravel())[1:].tolist(),reverse=True),
                native_new_free=int(new.sum()), native_clear_ge_3=int((free_count>=3).sum()),
                native_clear_and_support_ge_3=int(((free_count>=3)&(floor_count>=3)).sum()),
                native_veto_count=int((dense_obstacle & (free_count>=3)&(floor_count>=3)).sum()),
                new_collision_floor_cells=int(((old_floor<3)&(collision_floor>=3)).sum()),
                modeled_gap_cells=0, input_manifest_sha256=baseline["depth_manifest_sha256"])
    assert np.all(state[strict==1]==1)
    if raw is not None:
        info["raw_root_resolved"] = str(data)
    (out/"map_summary.json").write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(info,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--survey",type=Path,required=True)
    p.add_argument("--strict",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    build(args.survey, args.strict, args.out)
