"""Post-seal adjudication only. Independent of the PnP backprojection code."""
import numpy as np


def cells(uv):
    return np.clip(np.floor(uv / [160,120]).astype(int),0,3) @ np.array([1,4])


def occupied(uv):
    return len(np.unique(cells(uv)))


def tolerance(z):
    return .02 + .01*np.maximum(z,0.)


def sample(uv, depth):
    """Nearest pixel, conservative unknown flag for 3x3 edges and invalid neighbourhoods."""
    h,w=depth.shape
    x,y=np.floor(uv+.5).astype(int).T
    ok=(x>=1)&(x<w-1)&(y>=1)&(y<h-1)
    x,y=np.clip(x,1,w-2),np.clip(y,1,h-2)
    d=depth[y,x].astype(float)
    a,b=np.mgrid[-1:2,-1:2].reshape(2,-1)
    patch=depth[y[:,None]+a,x[:,None]+b]
    valid=np.isfinite(patch).all(1)&(patch.min(1)>0)
    smooth=patch.max(1)-patch.min(1)<=2*tolerance(d)
    return d,ok,valid,smooth


def warp(uv, z, src, dst, K):
    local=np.column_stack(((uv-K[:2,2])/K.diagonal()[:2],np.ones(len(uv))))*z[:,None]
    world=local@src[:3,:3].T+src[:3,3]
    camera=(world-dst[:3,3])@dst[:3,:3]
    mapped=camera[:,:2]/np.maximum(camera[:,2:],1.e-6)*K.diagonal()[:2]+K[:2,2]
    return mapped,camera[:,2],world


def visibility(uv, source, target, zsrc, zdst, K):
    d,b,v,s=sample(uv,zsrc)
    xy,z,_=warp(uv,np.where(np.isfinite(d),d,0),source,target,K)
    d2,b2,v2,s2=sample(xy,zdst)
    status=np.select([~b,~v,~s,(z<=0)|~b2,~v2,~s2,z-d2>tolerance(z),d2-z>tolerance(z)],
                     [1,2,3,4,2,3,5,6],default=0).astype('u1')
    return xy,status


REASONS=['judged','border','missing','edge','outside','occluded','conflict']


def validate(pairs,q,g,zq,zg,K):
    a,b=pairs[:,:2],pairs[:,2:4]
    gv,f=visibility(a,q,g,zq,zg,K)
    qv,r=visibility(b,g,q,zg,zq,K)
    reason=np.where(f,f,r)
    errors=np.column_stack((np.linalg.norm(gv-b,axis=1),np.linalg.norm(qv-a,axis=1)))
    good=(reason==0)&(errors.max(axis=1)<=3.)
    counts=np.bincount(reason,minlength=len(REASONS))
    stats={k:int(v) for k,v in zip(REASONS,counts,strict=True)}
    stats.update(correct=int(good.sum()),q_cells=occupied(a[good]),g_cells=occupied(b[good]),
                 all_q_cells=occupied(a),all_g_cells=occupied(b),
                 precision=float(good.sum()/counts[0]) if counts[0] else None)
    return stats,good,reason,errors


def pose_error(pose,truth):
    t=float(np.linalg.norm(pose[:3,3]-truth[:3,3]))
    r=float(np.degrees(np.arccos(np.clip((np.trace(pose[:3,:3].T@truth[:3,:3])-1)*.5,-1,1))))
    return t,r


def calibrate(folder,out):
    from scripts.phase12.runtime import read,write,sha
    plan=read(folder/'lists/all.json')
    table={r['id']:np.array(r['c2w']) for r in plan['frames']}
    K=np.asarray(plan['K'],float)
    qid,gid='q0_h018','g0_h018'
    q,g=table[qid],table[gid]
    zq,zg=[np.load(folder/'pool/z'/f'{key}.npy') for key in (qid,gid)]
    y,x=np.mgrid[4:480:8,4:640:8]
    a=np.column_stack((x.ravel(),y.ravel()))
    d=zq[y,x].ravel()
    a=a[np.isfinite(d)&(d>0)]
    b,z,_=warp(a,zq[a[:,1],a[:,0]],q,g,K)
    target,inside,valid,smooth=sample(b,zg)
    both=inside&valid&smooth&(z>0)
    residual=np.abs(target[both]-z[both])
    pos,*_=validate(np.c_[a,b],q,g,zq,zg,K)
    neg,*_=validate(np.c_[a,np.random.default_rng(13).permutation(b)],q,g,zq,zg,K)
    assert pos['judged']>500 and pos['precision']>.95 and neg['judged']>500 and neg['precision']<.02
    fixture=dict(views=[qid,gid],input=sha(folder/'lists/all.json'),positive=pos,permuted=neg,
                 smooth_target=len(residual),abs_z_p50_p90_p95_m=np.quantile(residual,[.5,.9,.95]).tolist(),
                 formula='0.02 + 0.01 * z [m], 3x3 range <= twice tolerance')
    print(fixture)
    write(out/'geometry.json',fixture)


if __name__=='__main__':
    from pathlib import Path
    import sys
    calibrate(*map(Path,sys.argv[1:]))
