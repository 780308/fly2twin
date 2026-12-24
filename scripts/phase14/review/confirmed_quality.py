"""Recompute the primary A comparison and depth bands from native confirmation arrays."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shlex
import sys
from time import monotonic

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom

from scripts.phase14.review.freeze import REPO,read,git
from scripts.phase14.review.gaussian import sha


def load_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def masks(ref,pose,k):
    ref_valid=np.isfinite(ref)&(ref>0)
    v,u=np.indices(ref.shape,dtype=float)
    d=np.stack(((u-k[0,2])/k[0,0],(v-k[1,2])/k[1,1],np.ones_like(u)),axis=2)
    world_z=(d@pose[2,:3])*ref+pose[2,3]
    bounds=[("all",ref_valid),("lt05",ref<.5),("mid",(ref>=.5)&(ref<1)),("ge1",ref>=1),
            ("sensor",(ref>=.5)&(ref<=6)),("long",ref>6),("obstacle",(world_z>=.03)&(world_z<=.20))]
    return {name:ref_valid&m for name,m in bounds}


def compare(ref,z,band,official):
    valid=np.isfinite(z)&(z>0)
    diff=abs(z[valid&band].astype("f8")-ref[valid&band])
    den=int(band.sum())
    paired=diff.size
    good5,good10,good20=[int((diff<=d).sum()) for d in (.05,.10,.20)]
    counts=dict(reference=den,paired=paired,missing=den-paired,good05=good5,good10=good10,good=good20,excess=paired-good20)
    assert counts=={k:int(official[k]) for k in counts}, (official["id"],counts)
    assert den==counts["missing"]+counts["good"]+counts["excess"]
    if len(diff):
        assert np.isclose(diff.mean(),float(official["mae_m"]),rtol=1e-10)
        assert np.isclose(np.percentile(diff,90),float(official["p90_m"]),rtol=1e-10)
    else:
        assert official["mae_m"]==official["p90_m"]==""
    return counts


def original(old):
    vertices,indices=[],[]
    with (old/"icl/reference_001/raw/living-room.obj").open() as stream:
        for line in stream:
            parts=line.split()
            if not parts: continue
            if parts[0]=="v": vertices.append([float(v) for v in parts[1:4]])
            if parts[0]=="f":
                poly=[int(x.split("/")[0])-1 for x in parts[1:]]
                indices.extend([[poly[0],a,b] for a,b in zip(poly[1:],poly[2:])])
    t=np.array(read(old/"icl/run_001/survey/world.json")["world_from_global"]) @ np.array(read(REPO/"study/phase13/physical/icl_obj_basis.json")["global_from_obj"])
    return (np.array(vertices)@t[:3,:3].T+t[:3,3])[indices]


def asset(folder):
    stage=Usd.Stage.Open(str(folder/"scene.usda"))
    m=stage.GetPrimAtPath("/World/RealRoom/Surface")
    np.testing.assert_array_equal(np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(m)),np.eye(4))
    faces=np.asarray(m.GetAttribute("faceVertexIndices").Get()).reshape(-1,3)
    return np.asarray(m.GetAttribute("points").Get()).astype(float)[faces]


def first(tris,o,d):
    a,b,c=tris.transpose(1,0,2)
    e,f=b-a,c-a
    n=np.cross(e,f)
    denom=n @ d
    eligible=np.flatnonzero(abs(denom)>1e-12)
    t=np.einsum("ij,ij->i",n[eligible],a[eligible]-o)/denom[eligible]
    ix=eligible[t>0]
    t=t[t>0]
    p=o+t[:,None]*d-a[ix]
    magnitude=np.square(n[ix]).sum(axis=1)
    u=np.einsum("ij,ij->i",np.cross(p,f[ix]),n[ix])/magnitude
    v=np.einsum("ij,ij->i",np.cross(e[ix],p),n[ix])/magnitude
    inside=(u>=0)&(v>=0)&(u+v<=1)
    return float(t[inside].min()) if np.any(inside) else 0.


def calculate(run,old):
    split="confirm"
    target=run/"capture/confirm/data"
    independent=read(target/"manifest.json")
    sites=read(run/"lists/confirm.json")
    assert independent["input_sha256"]==sha(run/"lists/confirm.json")==sha(REPO/"study/phase14/lists/confirm.json")
    assert [r["id"] for r in independent["frames"]]==[r["id"] for r in sites["frames"]]
    seal="525e17f"
    clock=datetime.fromisoformat(git("log","-1","--format=%cI",seal).decode().strip())
    begins={}
    for stage in ("capture/confirm","score/confirm/A_H","score/confirm/A_M90","local/confirm/A_H","local/confirm/A_M90"):
        receipt=read(run/f"_state/{stage}.json")
        assert receipt["status"]=="complete" and datetime.fromisoformat(receipt["start"])>clock
        begins[stage]=dict(start=receipt["start"],end=receipt["end"],seconds=receipt["seconds"],rss_kib=receipt["peak_rss_kib"])
    aux={}
    stats=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    bands=defaultdict(lambda:defaultdict(lambda:defaultdict(int)))
    for g in ("H","M90"):
        folder=run/f"score/confirm/A_{g}"
        t=load_csv(folder/"frames.csv")
        layers=load_csv(folder/"bands.csv")
        observations=run/f"observe/confirm/A_{g}/confirm"
        assert read(folder/"audit.json")["target"]==sha(target/"manifest.json")
        aux[g]=(observations,{r["id"]:r for r in t},{(r["id"],r["band"]):r for r in layers})
    zero_reference=0
    statuses=defaultdict(lambda:defaultdict(int))
    for obs,r in zip(independent["frames"],sites["frames"],strict=True):
        key=r["id"]; site=r["segment"]; h=str(int(round(r["height_m"]*100)))
        assert r=={k:obs[k] for k in r}
        path=target/obs["z"]
        assert sha(path)==obs["sha256"]["z"]
        ref=np.load(path)
        blank=masks(ref,np.asarray(r["c2w"]),np.asarray(r["K"]))
        zero_reference+=int(not blank["all"].any())
        assert blank["all"].sum()==obs["reference_valid"]
        for arm,(root,frames,layers) in aux.items():
            official=frames[key]
            assert official["target_sha256"]==obs["sha256"]["z"] and official["status"] in ("PASS","EMPTY","ERROR")
            statuses[arm][official["status"]]+=1
            z_path=root/f"z/{key}.npy"
            if official["status"]=="ERROR":
                z=np.zeros_like(ref)
            else:
                assert sha(z_path)==official["z_sha256"];z=np.load(z_path)
            for name,mask in blank.items():
                n=compare(ref,z,mask,official if name=="all" else layers[(key,name)])
                if h=="18":
                    for k,v in n.items(): bands[arm][name][k]+=v
                if name=="all":
                    stats[h][site][arm].append(n["good"]/n["reference"])
    totals={}
    for h,segments in stats.items():
        effects={}
        raw={}
        for seg,which in segments.items():
            a,b=np.array(which["H"]),np.array(which["M90"])
            assert len(a)==len(b)==10
            effects[seg]=float(np.mean(b-a))
            raw[seg]={"H":a.mean(),"M90":b.mean()}
        totals[h]=dict(equal_segment_delta=np.mean(list(effects.values())),by_segment_delta=effects,by_segment=raw)
    checkkey="confirm3_06_h018"
    q=next(r for r in sites["frames"] if r["id"]==checkkey)
    p=np.array(q["c2w"]);k=np.array(q["K"])
    x,y=319,239
    direction=p[:3,:3]@np.linalg.solve(k,[x,y,1])
    surfaces={"raw_OBJ":original(old)}
    for arm in aux:
        surfaces[arm]=asset(run/f"package/{arm}/scene")
    rays={}
    for name,triangles in surfaces.items():
        z=first(triangles,p[:3,3],direction)
        folder=target if name=="raw_OBJ" else aux[name][0]
        array=np.load(folder/f"z/{checkkey}.npy")
        observed=float(array[y,x])
        tolerance=.005 if name=="raw_OBJ" else .0001
        assert abs(z-observed)<tolerance, (name,z,observed)
        rays[name]=dict(independent_z=z,observed_z=observed,absolute_error=abs(z-observed))
    return dict(phase_lock=git("rev-parse",seal).decode().strip(),lock_time=clock.isoformat(),timings=begins,
                target_manifest_sha256=sha(target/"manifest.json"),frames=len(sites["frames"]),band_count_per_frame=6,
                statuses=statuses,zero_reference=zero_reference,checked_raw_fields="Q5/Q10/Q20/coverage/missing/excess/MAE/P90",
                height=totals,low_native_pixel_counts=bands,first_hit=dict(query=checkkey,pixel=[x,y],by_source=rays))


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("out",type=Path);args=cli.parse_args()
    w=REPO.parent/"fly2twin_work";start=monotonic()
    result=calculate(w/"phase14_robot_view/icl/main_001",w/"phase13_real2sim")
    result.update(status="PASS",checked_utc=datetime.now(timezone.utc).isoformat(),wall_s=monotonic()-start,
                  python=platform.python_version(),usd=Usd.GetVersion(),reviewer_sha256=sha(Path(__file__)),cwd=str(REPO),
                  command=shlex.join([sys.executable,"-B","-m","scripts.phase14.review.confirmed_quality",str(args.out)]))
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["height"]["18"],result["first_hit"])


if __name__=="__main__": main()
