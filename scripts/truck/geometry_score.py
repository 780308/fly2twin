"""Evaluate a fused Truck point cloud in the official laser crop using Open3D 0.19.

Pairs CSV: frame_id (prepared camera), reference_index (zero-based row of the official LOG).
Thresholds and crop follow TanksAndTemples/python_toolbox/evaluation, commit 2a0d1b25.
"""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw

TAU = .005


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hash_stream(stream)


def hash_stream(stream):
    h=hashlib.sha256()
    for block in iter(lambda:stream.read(4<<20),b''): h.update(block)
    return h.hexdigest()


def sim3(source, target):
    a, b = source.mean(0), target.mean(0)
    U,s,Vt=np.linalg.svd((target-b).T @ (source-a))
    sign=np.ones(3);sign[-1]=np.sign(np.linalg.det(U@Vt))
    R=(U*sign)@Vt
    scale=(s@sign)/np.square(source-a).sum()
    M=np.eye(4); M[:3,:3]=scale*R;M[:3,3]=b-scale*(R@a)
    return M


def apply(M, xyz):
    return xyz @ M[:3,:3].T + M[:3,3]


def trajectory(prep, gt, pairs):
    with np.load(prep/'cameras.npz') as z:
        poses=dict(zip(z['frame_ids'].tolist(),z['c2w']))
    split=json.loads((prep/'selection.json').read_text())
    train=set(split['train_frame_ids'])
    lines=[line.split() for line in (gt/'Truck_COLMAP_SfM.log').read_text().splitlines() if line.strip()]
    assert len(lines)%5==0
    refs=np.array([np.array(lines[i+1:i+5],float) for i in range(0,len(lines),5)])
    if pairs.suffix=='.json':
        verified=json.loads(pairs.read_text())['evidence_rows']
        records=[r for r in verified if r['visually_verified'] and r['reference_pose_valid']]
    else:
        with pairs.open() as inp: records=list(csv.DictReader(inp))
    assignment=[(int(r['frame_id']),int(r['reference_index'])) for r in records if int(r['frame_id']) in poses]
    ids=np.array([a for a,b in assignment]); target_ids=np.array([b for a,b in assignment])
    assert len(np.unique(ids))==len(ids) and len(np.unique(target_ids))==len(ids)
    reference=refs[target_ids]
    valid=np.isfinite(reference).all((1,2)) & np.isclose(np.linalg.det(reference[:,:3,:3]),1,atol=.02)
    source=np.array([poses[i][:3,3] for i in ids])[valid]
    target=apply(np.loadtxt(gt/'Truck_trans.txt'), reference[valid,:3,3])
    ids=ids[valid]; mask=np.isin(ids,list(train))
    if mask.sum()<6: raise ValueError('Insufficient confirmed training camera pairs')
    a=source[mask];b=target[mask];rng=np.random.default_rng(42);best=None
    for _ in range(3000):
        ix=rng.choice(len(a),6,replace=False)
        rough=sim3(a[ix],b[ix]);d=np.linalg.norm(apply(rough,a)-b,axis=1)
        key=(int((d<.2).sum()),-np.median(d))
        if best is None or key>best[0]: best=(key,d<.2)
    if best[1].sum()<6: raise ValueError('Insufficient trajectory inliers at the official 0.2 m gate')
    M=sim3(a[best[1]],b[best[1]])
    resid=np.linalg.norm(apply(M,source)-target,axis=1)
    audit=dict(training_pairs=int(mask.sum()),inliers=int(best[1].sum()),dev_pairs=int((~mask).sum()),
               train_median_m=float(np.median(resid[mask])),train_p90_m=float(np.percentile(resid[mask],90)),
               dev_median_m=float(np.median(resid[~mask])) if (~mask).any() else None,
               dev_p90_m=float(np.percentile(resid[~mask],90)) if (~mask).any() else None,
               pairs_sha256=sha(pairs),work_to_gt_initial=M.tolist(),
               meters_per_work_unit=float(np.cbrt(np.linalg.det(M[:3,:3]))))
    return M,audit


def colored_projections(points, dist, path):
    xyz=np.asarray(points)
    lo,hi=np.percentile(xyz,[.05,99.95],axis=0)
    colors=np.zeros((len(xyz),3),np.uint8)
    u=np.clip(dist/(TAU*5),0,1)
    colors[:,0]=np.rint(u*225+22);colors[:,1]=np.rint((1-u)*175+60);colors[:,2]=55
    panels=[]
    for x,y,z in [(0,1,2),(0,2,1),(1,2,0)]:
        dim=np.maximum(hi-lo,.01); scale=min(412/dim[x],316/dim[y])
        X=np.clip(((xyz[:,x]-lo[x])*scale).astype(int)+4,0,419)
        Y=319-np.clip(((xyz[:,y]-lo[y])*scale).astype(int)+2,0,319)
        order=np.argsort(xyz[:,z])
        canvas=np.full((320,420,3),28,np.uint8);canvas[Y[order],X[order]]=colors[order]
        panels.append(canvas)
    Image.fromarray(np.concatenate(panels,axis=1)).save(path)


def cross_section(reconstruction,laser,path):
    # Same horizontal slice and camera-independent XY grid in the official scan coordinates.
    height=float(np.median(laser[:,2])); half_thickness=.05
    sets=[x[np.abs(x[:,2]-height)<=half_thickness,:2] for x in (reconstruction,laser)]
    lo,hi=np.percentile(laser[:,:2],[.1,99.9],axis=0)
    scale=min(500/max(hi[0]-lo[0],.01),400/max(hi[1]-lo[1],.01))
    canvas=np.zeros((415,515,3),dtype=np.uint8);canvas[:]=[24,34,37]
    grids=[]
    for xy in sets:
        ij=np.rint((xy-lo)*scale).astype(int)+5
        ok=(ij[:,0]>=0)&(ij[:,0]<515)&(ij[:,1]>=0)&(ij[:,1]<415)
        grid=np.zeros((415,515),dtype=bool);grid[414-ij[ok,1],ij[ok,0]]=True;grids.append(grid)
    pred,gt=grids;canvas[pred]=[241,119,58];canvas[gt]=[86,175,238];canvas[pred & gt]=[245,238,191]
    img=Image.fromarray(canvas);d=ImageDraw.Draw(img)
    d.text((8,6),f'Z {height:.2f} m +/- 0.05 m | scan: blue | reconstructed: orange',fill='white')
    img.save(path);return dict(center_scan_z_m=height,half_thickness_m=half_thickness,reconstruction=len(sets[0]),laser=len(sets[1]))


def evaluate(args):
    t=time.perf_counter();args.out.mkdir(exist_ok=True,parents=True)
    M,audit=trajectory(args.prepared,args.gt,args.pairs)
    (args.out/'trajectory.json').write_text(json.dumps(audit,indent=2))
    if (audit['train_p90_m'] > .2 or (audit['dev_p90_m'] is not None and audit['dev_p90_m'] > .2)):
        raise ValueError('Camera pairs do not establish a sufficiently consistent scan alignment')
    if args.mesh is None:
        with np.load(args.fuse/'initial.npz') as z: xyz=z['points'].astype(float)
        if not np.isfinite(xyz).all(): raise ValueError('Nonfinite fused points')
        cloud=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    else:
        if args.fixed_alignment is None: raise ValueError('Mesh comparison requires the verified fused-cloud alignment')
        mesh=o3d.io.read_triangle_mesh(str(args.mesh))
        o3d.utility.random.seed(42)
        cloud=mesh.sample_points_uniformly(number_of_points=2000000)

    target=o3d.io.read_point_cloud(str(args.gt/'Truck.ply'))
    vol=o3d.visualization.read_selection_polygon_volume(str(args.gt/'Truck.json'))
    target=vol.crop_point_cloud(target)
    if not len(target.points): raise ValueError('Empty official laser crop')
    registration=o3d.pipelines.registration; stages=[]
    def sampling(p,size):
        if size: return p.voxel_down_sample(size)
        return p.uniform_down_sample(max(1,round(len(p.points)/4e6)))
    settings=[(TAU,TAU*80),(TAU/2,TAU*20),(None,TAU*2)]
    if args.fixed_alignment is not None:
        fixed=json.loads(args.fixed_alignment.read_text())
        if fixed['fuse_sha256']!=sha(args.fuse/'initial.npz'): raise ValueError('Surface alignment must refer to its own fused cloud')
        if fixed['gt_sha256']!=sha(args.gt/'Truck.ply') or fixed['crop_sha256']!=sha(args.gt/'Truck.json'):
            raise ValueError('The frozen alignment refers to a different laser scan or crop')
        M=np.array(fixed['work_to_gt_final']);settings=[]
    for size,gate in settings:
        aligned=copy.deepcopy(cloud).transform(M)
        a=sampling(vol.crop_point_cloud(aligned),size);b=sampling(target,size)
        reg=registration.registration_icp(a,b,gate,np.eye(4),registration.TransformationEstimationPointToPoint(True),
            registration.ICPConvergenceCriteria(relative_fitness=1e-6,relative_rmse=1e-6,max_iteration=20))
        if reg.fitness<=0 or not np.isfinite(reg.transformation).all(): raise ValueError('No ICP support')
        M=reg.transformation@M
        stages.append(dict(voxel=size,gate_m=gate,fitness=reg.fitness,rmse_m=reg.inlier_rmse,source=len(a.points),target=len(b.points)))
    a=vol.crop_point_cloud(cloud.transform(M)).voxel_down_sample(TAU/2)
    b=target.voxel_down_sample(TAU/2); v=np.asarray(a.points);g=np.asarray(b.points)
    if not len(v) or not len(g): raise ValueError('Empty evaluation crop')
    vd=cKDTree(g).query(v,workers=args.threads)[0];gd=cKDTree(v).query(g,workers=args.threads)[0]
    p=float((vd<TAU).mean());r=float((gd<TAU).mean())
    colored_projections(v,vd,args.out/'precision.jpg')
    stride=max(1,len(g)//500000);colored_projections(g[::stride],gd[::stride],args.out/'recall.jpg')
    section=cross_section(v,g,args.out/'section.jpg')
    np.savez_compressed(args.out/'distances.npz',reconstruction_to_laser_m=vd.astype('f4'),laser_to_reconstruction_m=gd.astype('f4'))
    report=dict(geometry='multiview-filtered fused initialization cloud',threshold_m=TAU,voxel_m=TAU/2,
            laser_points=len(g),reconstructed_points=len(v),precision=p,recall=r,fscore=2*p*r/(p+r) if p+r else 0,
            work_to_gt_final=M.tolist(),icp_stages=stages,trajectory=audit,reconstruction_to_laser_m=dict(median=float(np.median(vd)),p90=float(np.percentile(vd,90))),
            laser_to_reconstruction_m=dict(median=float(np.median(gd)),p90=float(np.percentile(gd,90))),
            gt_sha256=sha(args.gt/'Truck.ply'),fuse_sha256=sha(args.fuse/'initial.npz'),
            cross_section=section,crop_sha256=sha(args.gt/'Truck.json'),elapsed_s=time.perf_counter()-t,open3d_version=o3d.__version__,
            protocol='Local implementation of official crop, 5mm threshold, symmetric distances and three similarity ICP stages; initial fit uses confirmed training-camera pairs only.')
    if args.mesh is not None:
        report.update(geometry='exported static collision mesh, uniform surface samples',mesh_sha256=sha(args.mesh),mesh_samples=2000000,
            sampling_seed=42,fixed_fused_alignment_sha256=sha(args.fixed_alignment),
            protocol='Supplemental surface diagnostic at 5mm, same official scan crop/distance domains, fixed fused-cloud Sim(3), without additional ICP')
    (args.out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['precision','recall','fscore','elapsed_s']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('prepared','fuse','gt','pairs','out'): p.add_argument(name,type=Path)
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--mesh',type=Path)
    p.add_argument('--fixed-alignment',type=Path)
    evaluate(p.parse_args())
