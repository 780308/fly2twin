"""Reopen two development A assets and independently check the first H query on CPU."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import shlex
import sys
import time

import cv2
import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from scripts.phase14.review.freeze import REPO, git, read


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(f.read()).hexdigest()


def trace(run, stage, mounts):
    worker = read(run/f"_state/{stage}.json")
    assert worker["exit"]==0 and worker["status"]=="complete"
    trace_path = Path(worker["log"]).with_name("open.trace")
    args = worker["command"]
    read_only = {Path(args[i+1]) for i,k in enumerate(args) if k=="--ro-bind"}
    assert "--unshare-all" in args and "--dev-bind" not in args
    inputs = [run/m for m in mounts]
    additional = [p for p in read_only if p.is_relative_to(run.parent.parent) and p not in inputs]
    assert all(p in read_only for p in inputs) and not additional, (stage, additional)
    result = set()
    for line in trace_path.read_text(errors="replace").splitlines():
        if "O_DIRECTORY" in line or "O_WRONLY" in line:
            continue
        match = re.search(r'= [0-9]+<([^>]+)>$',line)
        if not match:
            continue
        p = Path(match[1])
        if p.is_relative_to(run/stage):
            continue
        if p.is_relative_to(run.parent.parent) or p.is_relative_to(run.parents[2]/"phase13_real2sim"):
            assert any(p==i or p.is_relative_to(i) for i in inputs), (stage,p)
            result.add(p)
    return dict(trace_sha256=sha(trace_path), opened_inputs=len(result), seconds=worker["seconds"],
                peak_rss_kib=worker["peak_rss_kib"], source_revision=worker["source"]["head"],
                actual_code_sha256=hashlib.sha256(json.dumps(worker["code"],sort_keys=True).encode()).hexdigest(),
                input_mounts=mounts, end=worker["end"]), result


def physics(stage):
    cache = UsdGeom.XformCache()
    prims = {}
    for p in stage.Traverse():
        schemas = p.GetAppliedSchemas()
        if not (p.IsA(UsdPhysics.Scene) or p.IsA(UsdPhysics.Joint) or
                any(s.startswith(("Physics","Physx")) for s in schemas)):
            continue
        attrs = {a.GetName():str(a.Get()) for a in p.GetAttributes() if a.GetName().startswith(("physics:","physx"))}
        rels = {v.GetName():[str(t) for t in v.GetTargets()] for v in p.GetRelationships() if v.GetName().startswith(("physics:","physx"))}
        prims[str(p.GetPath())] = [p.GetTypeName(),schemas,np.asarray(cache.GetLocalToWorldTransform(p)).tolist(),attrs,rels]
    return prims


def verify_asset(run, old, group):
    delivered = run/"inputs"/group
    build = run/"build"/group
    asset = run/"package"/group/"scene"
    requests = read(run/"lists/build.json")["frames"]
    index = {r["id"]:r for r in requests}
    assigned = read(run/"lists/groups.json")[group]
    with (build/"sources.csv").open() as f:
        sources = list(csv.DictReader(f))
    receipt = read(build/"audit.json")
    rows = read(delivered/"manifest.json")["frames"]
    assert len(rows)==len(assigned)==362 and len(index)==724
    stage_roots = {
        f"inputs/{group}": ["capture/build/data","lists/build.json","lists/groups.json"],
        f"build/{group}": [f"inputs/{group}"],
        f"package/{group}":[f"build/{group}","rig"],
        f"validate/{group}":[f"build/{group}",f"inputs/{group}",f"package/{group}/scene","rig"],
        f"observe/dev/A_{group}":[f"package/{group}/scene","lists/dev.json","lists/gallery_low.json","rig/motion.json"] + (["lists/gallery_high.json"] if group=="H" else []),
    }
    traces = {}
    readsets = {}
    for stage,dirs in stage_roots.items():
        traces[stage],readsets[stage]=trace(run,stage,dirs)
    expected_names = set()
    per_input = {}
    effective = []
    valid = []
    for key,row in zip(assigned,rows,strict=True):
        assert index[key] == {k:row[k] for k in index[key]} and key == row["id"]
        pair = []
        for label in ("rgb","depth"):
            path = delivered/row[label]
            assert path.name==key+".png" and path.parent==delivered/label and not path.is_symlink()
            assert row["sha256"][label]==sha(path)==sha(run/"capture/build/data"/row[label])
            assert path.stat().st_ino != (run/"capture/build/data"/row[label]).stat().st_ino
            expected_names.add(path)
            pair.append(row["sha256"][label])
        per_input[key]=pair
        with Image.open(delivered/row["depth"]) as im:
            z = np.asarray(im)
        assert z.shape==(480,640) and ((z==0)|((z>=2500)&(z<=30000))).all()
        valid.append(int((z>0).sum()))
        effective.append(int(((z>=2500)&(z<30000)).sum()))
    assert set(delivered.glob("*/*.png")) == expected_names
    assert readsets[f"build/{group}"] == expected_names|{delivered/"manifest.json"}
    assert {run/"capture/build/data"/n.relative_to(delivered) for n in expected_names} == {
        p for p in readsets[f"inputs/{group}"] if p.suffix==".png"}
    assert sum(valid)==receipt["valid_pixels"] and sum(effective)==receipt["effective_pixels"]
    assert np.count_nonzero(effective)==receipt["effective_frames"]
    with np.load(build/"survey/survey.npz") as survey:
        expected_poses=np.array([index[i]["c2w"] for i in assigned])
        for key in ("rgb_c2w","depth_c2w"):
            np.testing.assert_array_equal(survey[key],expected_poses)
        np.testing.assert_array_equal(survey["T_world_from_mocap"],np.eye(4))
        np.testing.assert_array_equal(survey["train"],np.arange(362))
        assert not len(survey["holdout"])
    atlas = cv2.imread(str(asset/"appearance.png"))
    assert atlas.shape==(4096,4096,3) and len(sources)==102
    low_slots=0
    stage=Usd.Stage.Open(str(asset/"scene.usda"))
    assert UsdGeom.GetStageUpAxis(stage)=="Z" and UsdGeom.GetStageMetersPerUnit(stage)==1
    assert Path(stage.GetAttributeAtPath("/World/Looks/SurveyTexture/Texture.inputs:file").Get().resolvedPath)==asset/"appearance.png"
    surface=stage.GetPrimAtPath("/World/RealRoom/Surface")
    assert not surface.HasAPI(UsdPhysics.CollisionAPI)
    with np.load(build/"layout/layout.npz") as layout:
        np.testing.assert_array_equal(surface.GetAttribute("faceVertexIndices").Get(),layout["faces"].reshape(-1))
        np.testing.assert_array_equal(surface.GetAttribute("primvars:st").Get(),layout["uv"].reshape(-1,2))
        np.testing.assert_array_equal(layout["selected"],[int(s["frame"]) for s in sources])
    for s in sources:
        frame=rows[int(s["frame"])]
        assert frame["id"]==s["id"]
        ix=int(s["slot"])
        low_slots += frame["height_m"]==.18
        width,h=(640,480) if ix<30 else (320,240)
        x,y=(ix%6*644,ix//6*484) if ix<30 else ((ix-30)%12*324,2420+(ix-30)//12*244)
        photo=cv2.imread(str(delivered/frame["rgb"]))
        target=cv2.resize(photo,(width,h),interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(atlas[y:y+h+4,x:x+width+4],np.pad(target,((2,2),(2,2),(0,0)),mode="edge"))
    assert low_slots==receipt["low_slots"]
    scaffold=read(run/"rig/rig.json")
    source=old/"icl/run_001/A/scene"
    for name,h in scaffold["sha256"].items():
        assert sha(asset/name)==sha(source/name)==sha(run/"rig"/name)==h
    loaded={Path(l.realPath).name for l in stage.GetUsedLayers() if l.realPath}
    manifest=read(run/f"observe/dev/A_{group}/dev/manifest.json")
    for name,h in manifest["model"].items():
        assert sha(asset/name)==h and (asset/name) in readsets[f"observe/dev/A_{group}"]
    assert loaded == set(manifest["model"])-{"appearance.png"}
    prims=physics(stage)
    assert prims==physics(Usd.Stage.Open(str(source/"scene.usda")))
    trace_clocks={}
    for key,src in (("dev","lists/dev.json"),("gallery","lists/gallery_low.json"),("motion","rig/motion.json")):
        manifest=read(run/f"observe/dev/A_{group}/{key}/manifest.json")
        assert manifest["requests_sha256"]==sha(run/src)
        assert [r["id"] for r in manifest["frames"]]==[r["id"] for r in read(run/src)["frames"]]
        trace_clocks[key] = {"length":len(manifest["frames"]),"requests_sha256":manifest["requests_sha256"]}
    return dict(valid=sum(valid),integrated=sum(effective),effective_frames=int(np.count_nonzero(effective)),
                atlas_slots=102,low_slots=low_slots,physical_prims=len(prims),scaffold_files=len(scaffold["sha256"]),
                atlas_sha256=sha(asset/"appearance.png"), mesh_sha256=sha(build/"survey/registered_rgbd_tsdf.ply"),
                compose_layers=sorted(loaded),streams=trace_clocks,stages=traces),per_input


def sample(run,old):
    import torch
    from torchvision import models
    from torch.nn import functional as functional

    key="dev0_00_h018"
    gallery=run/"observe/dev/A_H/gallery/rgb"
    query=run/"eligibility/dev/rgb"/(key+".png")
    assert sha(query)==sha(run/f"capture/dev/data/rgb/{key}.png")
    weight=old.parent/"models/torch/hub/checkpoints/alexnet-owt-7be5be79.pth"
    torch.set_num_threads(2)
    model=models.alexnet(weights=None).cpu().eval()
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    extractor=torch.nn.Sequential(model.features,model.avgpool).eval()
    def rgb(path):
        with Image.open(path) as image:
            return np.array(image.convert("RGB"))
    def descriptor(frames):
        with torch.inference_mode():
            tensor=torch.from_numpy(np.stack(frames)).permute(0,3,1,2).float()/255
            tensor=functional.interpolate(tensor,(224,224),mode="bilinear",align_corners=False,antialias=True)
            center=torch.tensor([0.485,0.456,0.406])[None,:,None,None]
            scale=torch.tensor([0.229,0.224,0.225])[None,:,None,None]
            feature=extractor((tensor-center)/scale).flatten(1)
            return functional.normalize(feature).numpy()
    q=rgb(query)
    query_feat=descriptor([q])[0]
    files=sorted(gallery.glob("*.png"))
    scores={}
    for start in range(0,len(files),6):
        subset=[(p.stem,rgb(p)) for p in files[start:start+6]]
        keep=[(key,x) for key,x in subset if np.any(x)]
        if keep:
            scores.update(zip([key for key,_ in keep],descriptor([x for _,x in keep])@query_feat))
    # Finish the pixel ranking before loading the scoring poses and previous run.
    ranked=sorted(scores,key=scores.get,reverse=True)
    cameras=read(run/"lists/gallery_low.json")["frames"]
    query_pose=next(np.array(r["c2w"]) for r in read(run/"lists/dev_low.json")["frames"] if r["id"]==key)
    distances={}
    for r in cameras:
        g=np.array(r["c2w"])
        meters=float(np.linalg.norm(g[:3,3]-query_pose[:3,3]))
        degrees=float(np.degrees(Rotation.from_matrix(query_pose[:3,:3].T @ g[:3,:3]).magnitude()))
        distances[r["id"]]=(meters,degrees)
    eligible=[k for k,(m,d) in distances.items() if m<=.5 and d<=30]
    loc=run/"local/dev/A_H/results"
    row=next(r for r in read(loc/"retrieval.json")["by_threshold_m"]["0.50"]["rows"] if r["id"]==key)
    rank5=ranked[:5]
    assert rank5==[x["id"] for x in row["list5"]]
    assert len(eligible)==row["eligible_count"] and row["ranked_candidates"]==len(scores)
    assert bool(set(eligible)&set(rank5))==row["top5"] and (ranked[0] in eligible)==row["top1"]
    cosine_error=max(abs(float(scores[r["id"]])-r["cosine"]) for r in row["list5"])
    assert cosine_error < 2e-6
    np.testing.assert_allclose(distances[ranked[0]],[row["translation_m"],row["rotation_deg"]],atol=1e-8)
    # Independently count reciprocal Lowe-ratio matches for the five rejected candidates.
    sift=cv2.SIFT_create(nfeatures=2048)
    def desc(image):
        _,v=sift.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY),None)
        return v
    def ratio_pairs(a,b):
        distances,neighbors=cv2.batchDistance(a,b,cv2.CV_32F,normType=cv2.NORM_L2,K=2)
        accepted=np.flatnonzero(distances[:,0]<.75*distances[:,1])
        return set(zip(accepted.tolist(),neighbors[accepted,0].tolist()))
    qs=desc(q)
    matches=[]
    for name in rank5:
        gs=desc(rgb(gallery/(name+".png")))
        pairs=ratio_pairs(qs,gs) & {(y,x) for x,y in ratio_pairs(gs,qs)}
        matches.append(len(pairs))
    pnp=next(r for r in read(loc/"pnp.json")["rows"] if r["id"]==key)
    assert matches==[a["mutual_matches"] for a in pnp["attempts"]] and max(matches)<12
    assert pnp["status"]=="NO_VERIFIED_POSE"
    audit=read(loc/"audit.json")
    sealed=audit["ranking_sealed"]
    assert sealed["sha256"]==sha(loc/"ranking_opaque.npz")
    assert sealed["monotonic_ns"]<audit["pose_unseal_start_monotonic_ns"]
    for kind,worker in audit["workers"].items():
        assert worker["returncode"]==0
        assert all(not Path(m).is_relative_to(run.parents[2]) for m in worker["mounts_read_only"] if Path(m)!=weight)
        assert ("--clearenv" in worker["command"] and "--unshare-all" in worker["command"]
                and "--dev-bind" not in worker["command"])
    return dict(id=key,query_sha256=sha(query),weights_sha256=sha(weight),released_candidates=len(files),
                available=len(scores),eligible=eligible,top5=rank5,top1_m_deg=distances[ranked[0]],
                top5_scores=[float(scores[k]) for k in rank5],max_cosine_delta=cosine_error,
                top1=row["top1"],top5_hit=row["top5"],mutual_sift_matches=matches,pnp=pnp["status"],
                sealed_before_pose_lookup=True,torch=torch.__version__,opencv=cv2.__version__)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    work=REPO.parent/"fly2twin_work"
    run=work/"phase14_robot_view/icl/main_001"
    old=work/"phase13_real2sim"
    t=time.monotonic()
    cv2.setNumThreads(1)
    result=dict(status="PASS",run="review_dev_001",started_utc=datetime.now(timezone.utc).isoformat(),cpu_only=True,
                source_revision=git("rev-parse","HEAD").decode().strip(),command=shlex.join([sys.executable,"-B","-m","scripts.phase14.review.development",str(args.out)]),
                reviewer_sha256=sha(Path(__file__)),python=platform.python_version(),usd=Usd.GetVersion(),cwd=str(REPO))
    h,h_files=verify_asset(run,old,"H")
    m,m_files=verify_asset(run,old,"M90")
    common=set(h_files)&set(m_files)
    assert len(common)==272 and all(h_files[k]==m_files[k] for k in common) and m["streams"]==h["streams"]
    result.update(H=h,M90=m,common_rgbd_pairs_byte_identical=len(common),sample=sample(run,old))
    result.update(ended_utc=datetime.now(timezone.utc).isoformat(), elapsed_s=time.monotonic()-t)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(args.out,result["sample"]["top1_m_deg"],result["sample"]["mutual_sift_matches"])


if __name__=="__main__":
    main()
