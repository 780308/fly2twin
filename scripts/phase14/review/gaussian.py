"""CPU audit of native rays and phase XIV full-SH3 training witnesses from the final PLY."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys
import platform

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.special import expit

from scripts.phase14.review.freeze import REPO, git, read


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        while block:=f.read(1<<20):
            h.update(block)
    return h.hexdigest()


def vertices(path):
    fields=[]
    with path.open("rb") as f:
        assert f.readline().strip()==b"ply" and f.readline().strip()==b"format binary_little_endian 1.0"
        n=int(f.readline().split()[-1])
        while (line:=f.readline().decode().strip())!="end_header":
            if not line.startswith("property float "):
                raise ValueError("Unexpected Gaussian PLY field")
            fields.append((line.split()[-1],"<f4"))
        offset=f.tell()
    dtype=np.dtype(fields)
    assert offset+n*dtype.itemsize==path.stat().st_size
    return np.memmap(path,dtype=dtype,mode="r",offset=offset,shape=(n,))


def project(block,pose):
    means=np.column_stack([block[x] for x in ("x","y","z")])
    camera=(means-pose[:3,3]) @ pose[:3,:3]
    valid=(camera[:,2]>=.05)&(camera[:,2]<=10.)
    g=block[valid]
    x,y,z=camera[valid].T
    u,v=420*x/z+320.,420*y/z+240.
    quats=np.column_stack([g[f"rot_{i}"] for i in [1,2,3,0]])
    axes=pose[:3,:3].T @ Rotation.from_quat(quats).as_matrix()
    scales=np.exp(np.column_stack([g[f"scale_{i}"] for i in range(3)]))
    axes*=scales[:,None,:]
    # Project the ellipsoid through the perspective Jacobian with the same
    # native camera field of view. 0.3 pixel^2 is the classic EWA low-pass.
    dx=420/z[:,None]*(axes[:,0]-axes[:,2]*np.clip(x/z,-1.3*320/420,1.3*320/420)[:,None])
    dy=420/z[:,None]*(axes[:,1]-axes[:,2]*np.clip(y/z,-1.3*240/420,1.3*240/420)[:,None])
    xx=np.einsum("ij,ij->i",dx,dx)+.3
    yy=np.einsum("ij,ij->i",dy,dy)+.3
    xy=np.einsum("ij,ij->i",dx,dy)
    opacity=expit(g["opacity"].astype(float))
    ext=np.minimum(3.33,np.sqrt(np.maximum(0,2*np.log(opacity*255.))))
    return z,u,v,xx,xy,yy,opacity,np.ceil(ext*np.sqrt(xx)),np.ceil(ext*np.sqrt(yy))


def composite(model,pose,pixels):
    acc=[[] for _ in pixels]
    for lo in range(0,len(model),64000):
        z,u,v,xx,xy,yy,o,rx,ry=project(model[lo:lo+64000],pose)
        for i,(px,py) in enumerate(pixels):
            origin=(px//16*16,py//16*16)
            selected=(u+rx>origin[0])&(v+ry>origin[1])&(u-rx<origin[0]+16)&(v-ry<origin[1]+16)
            zz,uu,vv,a,c,b,op=[arr[selected] for arr in (z,u,v,xx,xy,yy,o)]
            uu-=px+.5
            vv-=py+.5
            sigma=(b*uu**2+a*vv**2-2*c*uu*vv)/(2*(a*b-c**2))
            alpha=np.minimum(.999,op*np.exp(-np.maximum(0,sigma)))
            keep=(sigma>=0)&(alpha>=1/255.)
            if np.any(keep):
                acc[i].append(np.column_stack((zz[keep],alpha[keep])))
    results=[]
    for samples in acc:
        if not samples:
            results.append((0.,0.,0))
            continue
        pairs=np.vstack(samples)
        pairs=pairs[np.argsort(pairs[:,0],kind="stable")]
        z,alpha=pairs.T
        T=np.cumprod(1-alpha)
        used=int((T>1e-4).sum())
        weight=np.r_[1.,T[:-1]][:used]*alpha[:used]
        opacity=weight.sum()
        expected=(weight @ z[:used])/opacity if opacity else 0.
        results.append((float(opacity),float(expected),used))
    return results


def trace_stage(run,stage,roots,arm):
    state=read(run/f"_state/{stage}.json")
    assert state["status"]=="complete" and state["exit"]==0
    declared={Path(k) for k in state["parents"] if k.startswith("/")}
    allowed={run/name for name in roots}
    assert declared==allowed
    trace=Path(state["log"]).with_name("open.trace")
    opened=set()
    work=run.parents[2]
    for line in trace.open(errors="replace"):
        if "O_DIRECTORY" in line or "O_WRONLY" in line: continue
        m=re.search(r'= [0-9]+<([^>]+)>$',line)
        if not m: continue
        path=Path(m[1])
        if not (path.is_relative_to(run.parent.parent) or path.is_relative_to(work/"phase13_real2sim")): continue
        if path.is_relative_to(run/stage): continue
        assert any(path==p or path.is_relative_to(p) for p in allowed),(stage,path)
        opened.add(path)
    manifest=read(run/"inputs"/arm/"manifest.json")["frames"]
    selections={run/"inputs"/arm/r[k] for r in manifest for k in ("rgb","depth")}
    assert selections=={p for p in opened if p.is_relative_to(run/"inputs"/arm)}
    return dict(trace_sha256=sha(trace),selected_image_reads=len(selections),total_distinct_parent_files=len(opened),
                code_commit=state["source"]["head"],seconds=state["seconds"],parents=roots)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=["H","M90"])
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    arm=args.arm
    run=REPO.parent/"fly2twin_work/phase14_robot_view/icl/main_001"
    train=run/"train"/arm
    witness=run/f"witness/{arm}"
    receipt=read(train/"receipt.json")
    verified=read(witness/"receipt.json")
    model=train/"model/export/gaussians.ply"
    cloud=vertices(model)
    assert len(cloud)==receipt["gaussian_count"] and receipt["iteration"]==50000 and receipt["active_sh_degree"]==3
    assert sum(n.startswith("f_rest_") for n in cloud.dtype.names)==45
    assert verified["renderer"]["reopened_sha256"]==receipt["export_sha256"]
    assert all(sha(model.parent/name)==h for name,h in receipt["export_sha256"].items())
    stages={}
    initial_roots=[f"build/{arm}/survey",f"inputs/{arm}"]
    for stage,roots in [(f"seed/{arm}",initial_roots),(f"train/{arm}",initial_roots+[f"seed/{arm}"]),
                        (f"witness/{arm}",initial_roots+[f"seed/{arm}",f"train/{arm}"])]:
        stages[stage]=trace_stage(run,stage,roots,arm)
    spec=read(run/f"inputs/{arm}/manifest.json")
    native=np.array([[420.,0,319.5],[0,420.,239.5],[0,0,1.]])
    b=run/f"seed/{arm}/cache"
    depth=np.load(b/"depth.npy",mmap_mode="r")
    rgb=np.load(b/"rgb.npy",mmap_mode="r")
    mask=np.load(b/"mask.npy",mmap_mode="r")
    cams=np.load(model.parent/"cameras.npz")
    np.testing.assert_array_equal(cams["c2w"],np.asarray([r["c2w"] for r in spec["frames"]],dtype="f4"))
    np.testing.assert_array_equal(cams["K"],np.broadcast_to(native,(362,3,3)))
    support=[]
    for i,row in enumerate(spec["frames"]):
        p=run/"inputs"/arm
        with Image.open(p/row["rgb"]) as im:
            np.testing.assert_array_equal(rgb[i],np.array(im))
        with Image.open(p/row["depth"]) as im:
            z=np.asarray(im).astype("f4")/5000.
        np.testing.assert_array_equal(mask[i],z>0)
        np.testing.assert_allclose(depth[i],z,atol=2e-6,rtol=0)
        support.append(int(np.count_nonzero(mask[i])))
    assert read(b/"receipt.json")["registered_depth_pixels"]==support
    checks=[]
    all_pixels=[]
    for row in verified["witnesses"]:
        i=row["frame_id"]
        bundle=witness/row["file"]
        assert sha(bundle)==row["sha256"]
        with np.load(bundle) as w:
            np.testing.assert_array_equal(rgb[i],w["target_rgb"])
            np.testing.assert_array_equal(mask[i],w["target_valid"])
            np.testing.assert_array_equal(depth[i],w["target_z"])
            alpha,z=w["pred_alpha"],w["pred_z"]
            valid=(alpha>=.6)&(z>0)
            both=valid&mask[i]
            assert valid.sum()==row["rendered_valid_pixels"] and both.sum()==row["paired_pixels"]
            err=np.abs(z[both]-depth[i][both]).mean()
            assert np.isclose(err,row["depth_mae_m"])
            checks.append(dict(frame=i,alpha_rejected=int((alpha<.6).sum()),valid=int(valid.sum()),
                               paired=int(both.sum()),mae_m=float(err)))
            if i==0:
                pixels=[(319,239),(157,361),(37,44)]
                for (x,y),(aa,zz,n) in zip(pixels,composite(cloud,w["c2w"],pixels),strict=True):
                    da=abs(aa-float(alpha[y,x])); dz=abs(zz-float(z[y,x]))
                    assert da<1e-4 and dz<1e-4,(x,y,da,dz,n)
                    all_pixels.append(dict(uv=[x,y],composited=n,alpha_cpu=aa,z_cpu=zz,
                                           alpha_reopened=float(alpha[y,x]),z_reopened=float(z[y,x]),
                                           alpha_abs_delta=da,z_abs_delta_m=dz))
    out=dict(status="PASS",run="main_001",arm=arm,checked_utc=datetime.now(timezone.utc).isoformat(),cpu_only=True,
             python=platform.python_version(),cwd=str(REPO),command=shlex.join([sys.executable,"-B","-m","scripts.phase14.review.gaussian",arm,str(args.out)]),
             review_sha256=sha(Path(__file__)),repo_revision=git("rev-parse","HEAD").decode().strip(),
             count=len(cloud),iterations=receipt["iteration"],full_sh_degree=3,ply_sha256=sha(model),stages=stages,
             rgbd_frames=len(support),rgb_only=sum(n==0 for n in support),cache_depth_pixels=sum(support),
             integer_pixel_K=native.tolist(),gsplat_pixel_center_K=(native+np.array([[0,0,.5],[0,0,.5],[0,0,0]])).tolist(),
             witness=checks,compositing=all_pixels)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(args.out,all_pixels)


if __name__=="__main__":
    main()
