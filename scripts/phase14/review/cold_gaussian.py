"""Audit a cold 50k fit directly from raw input, checkpoint and three reopened witness views on CPU."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from math import isclose
from pathlib import Path
import shlex
import sys
from time import monotonic

import numpy as np
from PIL import Image
from scipy.special import sph_harm_y
import torch

from scripts.phase14.review.gaussian import REPO,git,project,read,sha,trace_stage,vertices


def schedule(run,arm,cloud):
    root=run/f"train/{arm}"
    path=root/"fit/checkpoint_050000.pt";metadata=read(root/"receipt.json")
    assert sha(path)==metadata["checkpoint_sha256"] and path.samefile(root/"fit/restart.pt")
    assert not path.samefile(run.parent/f"main_001/train/{arm}/fit/checkpoint_050000.pt")
    safe=[np.dtype,np.core.multiarray._reconstruct,np.ndarray,torch.torch_version.TorchVersion,
          type(np.dtype("int64")),type(np.dtype("uint32"))]
    with torch.serialization.safe_globals(safe):
        saved=torch.load(path,map_location="cpu",mmap=True,weights_only=True)
    actual=np.array(saved["sequence"])
    survey=run/f"build/{arm}/survey/survey.npz"
    with np.load(survey,allow_pickle=False) as s:
        ids=s["train"];assert ids.shape==(362,) and s["holdout"].size==0
    rng=np.random.default_rng(42)
    for i in range(0,len(actual),len(ids)):
        remaining=min(len(ids),len(actual)-i)
        np.testing.assert_array_equal(actual[i:i+remaining],rng.permutation(ids)[:remaining])
    counts=np.bincount(actual)
    assert set(actual)==set(range(362)) and len(actual)==saved["iteration"]==metadata["iteration"]==50000
    assert metadata["first_iteration_this_invocation"]==0 and metadata["kind"]=="FORMAL"
    np.testing.assert_array_equal(counts,saved["visits"])
    cfg=read(root/"fit/config.json");assert cfg==saved["config"] and cfg["source_cameras_sha256"]==sha(survey)
    spec=read(root/"training_spec.json");seed=run/f"seed/{arm}";seedinfo=read(seed/"H2.json")
    init=seed/"H2.npz";init_hash=sha(init)
    assert cfg["init_sha256"]==init_hash==seedinfo["output_sha256"]==spec["inputs"]["initializer_sha256"]==sha(root/"model/fuse/initial.npz")
    assert sha(run.parent/f"main_001/seed/{arm}/H2.npz")==init_hash and spec["training_seed"]==cfg["seed"]==42 and spec["initialization_seed"]==seedinfo["seed"]==7331
    with np.load(init,allow_pickle=False) as f:
        assert f["points"].shape==f["colors"].shape==(60000,3)
        assert np.isfinite(f["points"]).all() and np.isfinite(f["colors"]).all() and len(np.unique(f["voxel_keys"]))==60000
    splats=saved["splats"];idx=np.linspace(0,len(cloud)-1,127,dtype=int)
    def columns(fields):return np.column_stack([cloud[k][idx] for k in fields])
    np.testing.assert_array_equal(columns("xyz"),splats["means"][idx].numpy())
    checks=[("sh0","f_dc_",3),("scales","scale_",3),("quats","rot_",4)]
    for key,prefix,n in checks:
        expected=splats[key][idx].numpy().reshape(-1,n)
        exported=columns([prefix+str(j) for j in range(n)])
        if key=="quats":
            unit=expected/np.linalg.norm(expected,axis=1,keepdims=True)
            np.testing.assert_allclose(exported,unit,atol=2e-7,rtol=0)
            quat=dict(max_unit_length_error=float(np.max(abs(np.linalg.norm(exported.astype(float),axis=1)-1))),
                      max_signed_component_delta=float(np.max(abs(exported-unit))),
                      checkpoint_norm_range=[float(np.min(np.linalg.norm(expected,axis=1))),float(np.max(np.linalg.norm(expected,axis=1)))])
        else:
            np.testing.assert_array_equal(exported,expected)
    np.testing.assert_array_equal(columns(["f_rest_"+str(i) for i in range(45)]),splats["shN"][idx].numpy().transpose(0,2,1).reshape(-1,45))
    np.testing.assert_array_equal(cloud["opacity"][idx],splats["opacities"][idx].numpy().reshape(-1))
    assert [x["iteration"] for x in metadata["segments"]]==[30000,50000] and [x["first"] for x in metadata["segments"]]==[0,30000]
    assert [x["lr_endpoint_held"] for x in metadata["segments"]]==[False,True]
    return dict(seed_points=60000,seed_sha256=init_hash,checkpoint=sha(path),checked_parameters=127,quaternion=quat,
                visits_min=int(min(counts)),visits_max=int(max(counts)),visits_139=int(sum(counts==139)),visits_138=int(sum(counts==138)),
                sequence_sha256_int32=hashlib.sha256(actual.astype("<i4").tobytes()).hexdigest(),
                camera_count=len(ids),training_steps=len(actual),first_step=metadata["first_iteration_this_invocation"],
                gaussians=metadata["gaussian_count"],cap_events=sum(bool(r["growth_skipped_at_cap"]) for r in saved["topology"]))


def native(run,arm,model):
    raw=run/f"inputs/{arm}";spec=read(raw/"manifest.json")
    cache=run/f"seed/{arm}/cache";rc=read(cache/"receipt.json");tr=read(run/f"train/{arm}/training_spec.json")["inputs"]
    survey=run/f"build/{arm}/survey"
    assert tr["raw_manifest_sha256"]==rc["raw_manifest_sha256"]==sha(survey/"raw_inputs.sha256")
    assert tr["cache_receipt_sha256"]==sha(cache/"receipt.json")
    assert read(survey/"protocol.json")["input_manifest_sha256"]==sha(raw/"manifest.json")
    rgb,z,mask=(np.load(cache/(k+".npy"),mmap_mode="r") for k in ("rgb","depth","mask"))
    native=np.array([[420.,0.,319.5],[0.,420.,239.5],[0.,0.,1.]])
    with np.load(model.parent/"cameras.npz") as cams:
        np.testing.assert_array_equal(cams["frame_ids"],range(362))
        np.testing.assert_array_equal(cams["K"],np.broadcast_to(native,(362,3,3)))
        np.testing.assert_array_equal(cams["c2w"],np.array([r["c2w"] for r in spec["frames"]],dtype="f4"))
    support=[]
    for i,r in enumerate(spec["frames"]):
        for key in ("rgb","depth"):assert r["sha256"][key]==rc["raw_inputs_sha256"][str(i)][key]==sha(raw/r[key])
        with Image.open(raw/r["rgb"]) as f:np.testing.assert_array_equal(rgb[i],np.asarray(f))
        with Image.open(raw/r["depth"]) as f:depth=np.asarray(f,dtype=np.float32)/5000.
        np.testing.assert_array_equal(mask[i],depth>0)
        np.testing.assert_allclose(z[i],depth,atol=2e-6,rtol=0)
        support.append(int(np.count_nonzero(mask[i])))
    assert support==rc["registered_depth_pixels"]
    return dict(group_manifest_sha256=sha(raw/"manifest.json"),raw_files_manifest_sha256=sha(survey/"raw_inputs.sha256"),registered_depth_pixels=sum(support),zero_depth_frames=support.count(0),checked_rgb_pngs=len(support),checked_depth_pngs=len(support)),rgb,z,mask


def shade(g,center):
    d=np.column_stack([g[k] for k in "xyz"])-center
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    phi=np.arccos(np.clip(d[:,2],-1,1));theta=np.arctan2(d[:,1],d[:,0]);terms=[]
    for l in range(4):
        y=sph_harm_y(l,np.arange(l+1)[None,:],phi[:,None],theta[:,None])
        terms.extend((np.sqrt(2)*y[:,m].imag for m in range(l,0,-1)));terms.append(y[:,0].real)
        terms.extend((np.sqrt(2)*y[:,m].real for m in range(1,l+1)))
    co=np.stack(tuple(np.column_stack([g["f_dc_"+str(j)],*(g["f_rest_"+str(15*j+i)] for i in range(15))]) for j in range(3)),axis=1)
    return np.maximum(.5+np.einsum("nk,nck->nc",np.column_stack(terms),co),0.)


def pixels(cloud,camera,xy):
    support=[[] for _ in xy];position=camera[:3,3]
    for i in range(0,len(cloud),64000):
        block=cloud[i:i+64000];means=np.column_stack([block[k] for k in "xyz"])
        depth=(means-position)@camera[:3,2];visible=block[(depth>=.05)&(depth<=10)]
        z,u,v,xx,cv,yy,opacity,rx,ry=project(block,camera)
        for k,(x,y) in enumerate(xy):
            left=x//16*16;top=y//16*16
            sel=(u+rx>left)&(u-rx<left+16)&(v+ry>top)&(v-ry<top+16)
            ix=np.flatnonzero(sel);dx=u[ix]-x-.5;dy=v[ix]-y-.5
            quadratic=(yy[ix]*dx**2-2*cv[ix]*dx*dy+xx[ix]*dy**2)/(xx[ix]*yy[ix]-cv[ix]**2)
            alpha=np.minimum(.999,opacity[ix]*np.exp(-.5*np.maximum(quadratic,0)))
            keep=(quadratic>=0)&(alpha>=1/255.)
            if keep.any():support[k].append(np.column_stack((z[ix[keep]],alpha[keep],shade(visible[ix[keep]],position))))
    result=[]
    for packets in support:
        if not packets:result.append((0.,0.,np.zeros(3,dtype=int),0));continue
        a=np.concatenate(packets);a=a[np.argsort(a[:,0],kind="stable")];T=np.cumprod(1-a[:,1]);end=sum(T>1e-4)
        wt=(np.r_[1.,T[:-1]]*a[:,1])[:end];opacity=float(wt.sum());expected=float(wt@a[:end,0]/opacity)
        colors=np.rint(255*np.clip(wt@a[:end,2:5],0,1)).astype(int)
        result.append((opacity,expected,colors,int(end)))
    return result


def audit(run,arm):
    train=run/f"train/{arm}";model=train/"model/export/gaussians.ply";cloud=vertices(model)
    tr=read(train/"receipt.json");wr=run/f"witness/{arm}";receipt=read(wr/"receipt.json")
    assert len(cloud)==tr["gaussian_count"] and tr["active_sh_degree"]==3 and sum(k.startswith("f_rest_") for k in cloud.dtype.names)==45
    assert tr["export_sha256"]==receipt["renderer"]["reopened_sha256"]
    assert all(h==sha(model.parent/f) for f,h in tr["export_sha256"].items())
    assert not model.samefile(run.parent/f"main_001/train/{arm}/model/export/gaussians.ply")
    s=schedule(run,arm,cloud);stats,rgb,z,mask=native(run,arm,model)
    base=[f"build/{arm}/survey",f"inputs/{arm}"]
    stages={k:trace_stage(run,k,r,arm) for k,r in ((f"seed/{arm}",base),(f"train/{arm}",base+[f"seed/{arm}"]),(f"witness/{arm}",base+[f"seed/{arm}",f"train/{arm}"]))}
    views=[];sampled=[]
    for r in receipt["witnesses"]:
        frame=r["frame_id"];path=wr/r["file"];assert sha(path)==r["sha256"]
        with np.load(path) as w:
            for key,src in (("target_z",z),("target_valid",mask),("target_rgb",rgb)):np.testing.assert_array_equal(w[key],src[frame])
            accepted=(w["pred_alpha"]>=.6)&(w["pred_z"]>0);paired=accepted&w["target_valid"]
            assert r["rendered_valid_pixels"]==int(accepted.sum()) and r["paired_pixels"]==int(paired.sum())
            mae=float(np.abs(w["pred_z"][paired]-w["target_z"][paired]).mean());assert isclose(mae,r["depth_mae_m"])
            views.append(dict(frame=frame,valid=int(accepted.sum()),paired=int(paired.sum()),mae_m=mae))
            coords=[(319,239),(157,361),(37,44)] if frame==0 else [(319,239)]
            for (x,y),(a,b,c,n) in zip(coords,pixels(cloud,w["c2w"],coords)):
                da=abs(a-float(w["pred_alpha"][y,x]));dz=abs(b-float(w["pred_z"][y,x]));ref=w["pred_rgb"][y,x].astype(int)
                assert da<1e-4 and dz<1e-4 and np.max(abs(c-ref))<=1,(frame,x,y,da,dz,c,ref)
                sampled.append(dict(frame=frame,xy=[x,y],composited=n,cpu_alpha=a,cpu_z_m=b,cpu_rgb=c.tolist(),
                                    recorded_rgb=ref.tolist(),alpha_abs_delta=da,z_abs_delta_m=dz))
    assert sorted(v["frame"] for v in views)==[0,181,361]
    return dict(training=s,inputs=stats,opens=stages,views=views,raw_PLY_sampled_pixels=sampled,export_sha256=tr["export_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("run",type=Path);p.add_argument("arm",choices=("H","M90"));p.add_argument("out",type=Path)
    q=p.parse_args();start=monotonic();assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    record=audit(q.run.resolve(),q.arm)
    record.update(status="PASS",arm=q.arm,run=q.run.name,cpu_only=True,checked_utc=datetime.now(timezone.utc).isoformat(),
                  python=sys.version.split()[0],numpy=np.__version__,torch=torch.__version__,wall_s=monotonic()-start,
                  reviewer_sha256=sha(Path(__file__)),prior_gaussian_script_sha256=sha(REPO/"scripts/phase14/review/gaussian.py"),
                  git=git("rev-parse","HEAD").decode().strip(),cwd=str(REPO),
                  command=shlex.join([sys.executable,"-B","-m","scripts.phase14.review.cold_gaussian",str(q.run),q.arm,str(q.out)]))
    q.out.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    print(q.arm,record["training"],record["raw_PLY_sampled_pixels"])
