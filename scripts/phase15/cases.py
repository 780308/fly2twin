"""Post-hoc explanatory traces for the cases selected by the first lock."""
from pathlib import Path
import argparse

import cv2
import numpy as np
import open3d as o3d
from scripts.phase12.runtime import read,sha,write
from scripts.phase14.support import trace
from .bench import ROOT,ICL,REF
from .geometry import warp,validate
from .intake import K
from .replay import image

LAB=ROOT/'icl/replay_001/confirm'
BASE=LAB/'scored/diagnose'
GALLERY=ICL/'observe/dev/A_M90/gallery'
Q=ICL/'capture/confirm/data'
W=ICL/'capture/gallery_low/data'
INTR=np.asarray(K,float)


def native(tag):
    return {r['id']:r for r in read(BASE/tag/'native.json')}


def choose():
    sift,x,w=map(native,('M90_SIFT','M90_X','Wfix_X'))
    ids=sorted(x)
    def correct(rows,i):
        return rows[i]['state']=='CORRECT'
    def first(ok):
        return next((i for i in ids if ok(i)),None)
    return dict(control=first(lambda i:correct(sift,i)),
                recovered=first(lambda i:not correct(sift,i) and correct(x,i)),
                persistent=first(lambda i:i.startswith('confirm2') and not correct(sift,i)
                                 and not correct(x,i) and x[i]['top5']),
                retrieval=first(lambda i:i.startswith('confirm3') and not x[i]['top5']),
                W_only=first(lambda i:correct(w,i) and not correct(x,i)),
                segment2_recovery=first(lambda i:i.startswith('confirm2') and not correct(sift,i) and correct(x,i)))


def get_points(label,q,rank):
    stage=LAB/'match'/label
    which=read(stage/'index.json')
    i=5*which['q'].index(q)+rank-1
    assert sha(stage/'matches.npz')==which['matches_sha']
    with np.load(stage/'matches.npz') as data:
        cuts=np.r_[0,data['counts'].cumsum()]
        sl=slice(cuts[i],cuts[i+1])
        return data['points'][sl]


def duplicate_fraction(im):
    # Raw evidence for repetitive texture. Diagnostic, never used in pose choice.
    k,d=cv2.SIFT_create(2048).detectAndCompute(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),None)
    if d is None or len(k)<3:
        return [0,len(k)]
    matches=cv2.BFMatcher(cv2.NORM_L2).knnMatch(d,d,k=3)
    n=sum(any(m.distance<150 and np.linalg.norm(np.subtract(k[i].pt,k[m.trainIdx].pt))>40
              for m in row if m.trainIdx!=i) for i,row in enumerate(matches))
    return [n,len(k)]


def local_evidence(target):
    selected=choose()
    scene=o3d.t.geometry.RaycastingScene(nthreads=4)
    build=ICL/'build/M90'
    mesh=o3d.io.read_triangle_mesh(str(build/'survey/registered_rgbd_tsdf.ply'))
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    with np.load(build/'layout/layout.npz') as f:
        labels=f['labels']
        sources=f['selected']
        np.testing.assert_array_equal(f['faces'],np.asarray(mesh.triangles))
    raw=ICL/'inputs/M90'
    train=read(raw/'manifest.json')['frames']
    poses={r['id']:np.array(r['c2w']) for f in ('gallery_low','confirm_low')
           for r in read(REF/'lists'/(f+'.json'))['frames']}
    all_rows={key:native(key) for key in ['Wfix_SIFT','M90_SIFT','Wfix_X','M90_X']}
    records={}
    for name,q in selected.items():
        if q is None:
            records[name]=None
            continue
        label='M90_SIFT' if name=='control' else 'M90_X'
        row=all_rows[label][q]
        rank=row['rank'] or next((a['rank'] for a in row['attempts'] if a['eligible']),1)
        a=row['attempts'][rank-1]
        g=a['g']
        xy=get_points(label,q,rank)
        zq,zg,za=[np.load(d/'z'/(key+'.npy')) for d,key in ((Q,q),(W,g),(GALLERY,g))]
        stats,good,why,errs=validate(xy,poses[q],poses[g],zq,zg,INTR)
        assert stats['correct']==a['correct'] and stats['judged']==a['judged']
        uv=xy[:,2:4]
        x,y=np.floor(uv+.5).astype(int).T
        wz,az=zg[y,x],za[y,x]
        known=(wz>0)&np.isfinite(wz)
        _,_,xyz=warp(uv,np.where(known,wz,0),poses[g],poses[q],INTR)
        _,_,lift=warp(uv,az,poses[g],poses[q],INTR)
        votes=trace(raw,train,xyz)
        rays=np.column_stack(((uv-INTR[:2,2])/INTR.diagonal()[:2],np.ones(len(uv))))@poses[g][:3,:3].T
        start=poses[g][:3,3]+.05*rays
        hit=scene.cast_rays(o3d.core.Tensor(np.c_[start,rays].astype('f4')),nthreads=4)
        optical=hit['t_hit'].numpy()+.05
        faces=hit['primitive_ids'].numpy()
        found=known&np.isfinite(optical)&(np.abs(optical-wz)<=.05)
        slots=np.full(len(xy),-1,int)
        slots[found]=labels[faces[found]]
        events=found&(slots>=0)
        grgb,wrgb=image(GALLERY,g),image(W,g)
        delta=np.mean(abs(grgb[y,x].astype(float)-wrgb[y,x]),axis=1)
        err=np.full(len(xy),np.inf)
        if row['estimate'] is not None:
            p=np.array(row['estimate'])
            c=(lift-p[:3,3])@p[:3,:3]
            ok=(c[:,2]>0)&(az>0)
            err[ok]=np.linalg.norm(c[ok,:2]/c[ok,2:]*420+INTR[:2,2]-xy[ok,:2],axis=1)
            assert (err<=3).sum()==a['inliers']
        def numbers(mask):
            return dict(n=int(mask.sum()),near=int((mask&(wz<.5)).sum()),
                        zero_support=int((mask&(votes[:,5]==0)).sum()),
                        multi=int((mask&(votes[:,5]>=3)).sum()),multi_lost_z=int((mask&(votes[:,5]>=3)&~found).sum()),
                        retained=int((mask&found).sum()),textured=int((mask&events).sum()),
                        rgb_mae=float(delta[mask].mean()) if mask.any() else None)
        eligible=np.flatnonzero(good&events&(az>0)&(err<=3 if row['rank'] else True))
        if not len(eligible):
            eligible=np.flatnonzero(known&events&(az>0))
        if not len(eligible):
            eligible=np.flatnonzero(known)
        point=None
        if len(eligible):
            i=int(eligible[0])
            point=dict(index=i,uvq=xy[i,:2].tolist(),uvg=uv[i].tolist(),score=float(xy[i,4]),
                       W_z=float(wz[i]),A_z=float(az[i]),xyz_W=xyz[i].tolist(),xyz_A=lift[i].tolist(),
                       votes=votes[i].tolist(),slot=int(slots[i]),surface=bool(found[i]),
                       source=train[sources[slots[i]]]['id'] if events[i] else None,
                       judged=bool(why[i]==0),correct=bool(good[i]),reprojection_px=errs[i].tolist(),
                       retained_as_inlier=bool(err[i]<=3) if row['rank'] else None)
        records[name]=dict(query=q,gallery=g,rank=rank,tool=label,state=row['state'],estimate=row['estimate'],
            t=row['t'],r=row['r'],attempt=a,known=numbers(known),correct=numbers(known&good),example=point,
            repeated_A=duplicate_fraction(grgb),repeated_W=duplicate_fraction(wrgb),
            five={tag:all_rows[tag][q]['attempts'] for tag in all_rows})
        print(name,q,g,numbers(known),point['votes'] if point else None)
        np.savez_compressed(target/(name+'.npz'),xy=xy,xyz=xyz,lift=lift,votes=votes,good=good,reason=why,
                            errors=errs,slots=slots,z_W=wz,z_A=az,faces=faces,pose_residual=err)
    write(target/'cases.json',dict(order=['out_of_view','out_of_range','missing','occluded','conflict','support5',
                                         'support2.5','support10','low_support5'],cases=records))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('target',type=Path)
    dest=p.parse_args().target
    dest.mkdir(parents=True)
    local_evidence(dest)
