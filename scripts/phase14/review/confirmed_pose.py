"""Re-rank two confirmation queries from original pixels and re-solve their local RGB-D matches."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys
from time import monotonic

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F
from torchvision.models import alexnet

from scripts.phase14.review.freeze import REPO, read
from scripts.phase14.review.gaussian import sha


def rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def errors(a,b):
    return [float(np.linalg.norm(a[:3,3]-b[:3,3])),
            float(np.degrees(Rotation.from_matrix(a[:3,:3].T@b[:3,:3]).magnitude()))]


def local(detector, query_desc, query_points, db, depth, camera, K):
    keypoints,features=detector.detectAndCompute(cv2.cvtColor(db,cv2.COLOR_RGB2GRAY),None)
    if min(len(features),len(query_desc))<2: return {"matches":0}
    def pairs(a,b):
        d,j=cv2.batchDistance(a,b,cv2.CV_32F,normType=cv2.NORM_L2,K=2)
        i=np.flatnonzero(d[:,0]<.75*d[:,1])
        return set(zip(i.tolist(),j[i,0].tolist()))
    matched=sorted(pairs(query_desc,features)&{(j,i) for i,j in pairs(features,query_desc)})
    result=dict(matches=len(matched))
    if len(matched)<12: return result
    qi,gi=np.array(matched).T
    gallery_uv=np.array([keypoints[j].pt for j in gi])
    pix=np.floor(gallery_uv+.5).astype(int)
    z=depth[pix[:,1],pix[:,0]]
    valid=np.isfinite(z)&(z>0)
    result["depth_matches"]=int(valid.sum())
    if valid.sum()<12: return result
    observations=query_points[qi][valid]
    local_xyz=np.column_stack([(gallery_uv[valid]-K[:2,2])/K.diagonal()[:2],np.ones(valid.sum())])*z[valid,None]
    world_xyz=local_xyz@camera[:3,:3].T+camera[:3,3]
    cv2.setRNGSeed(13)
    ok,r,t,idx=cv2.solvePnPRansac(world_xyz,observations,K,None,iterationsCount=1000,
        reprojectionError=3.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or idx is None: return result
    result["ransac_inliers"]=len(idx)
    if len(idx)<12 or len(idx)/len(observations)<.25: return result
    selected=idx.reshape(-1)
    r,t=cv2.solvePnPRefineLM(world_xyz[selected],observations[selected],K,None,r,t)
    Q=cv2.Rodrigues(r)[0]
    uv,_=cv2.projectPoints(world_xyz,r,t,K,None)
    residual=np.linalg.norm(uv.reshape(-1,2)-observations,axis=1)
    final=(residual<=3)&((world_xyz@Q.T+t.T)[:,2]>0)
    result["inliers"]=int(final.sum())
    if final.sum()<12 or final.mean()<.25:return result
    cam=np.eye(4);cam[:3,:3]=Q.T;cam[:3,3]=(-Q.T@t).ravel()
    return {**result,"pose":cam,"median_px":float(np.median(residual[final]))}


def run_audit(run,weight):
    qids=["confirm0_03_h018","confirm3_06_h018"]
    torch.set_num_threads(2);cv2.setNumThreads(1)
    detector=cv2.SIFT_create(2048)
    network=alexnet(weights=None).cpu().eval()
    network.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    def encode(imgs):
        batch=torch.from_numpy(np.stack(imgs)).float().permute(0,3,1,2)/255
        batch=F.interpolate(batch,size=(224,224),mode="bilinear",align_corners=False,antialias=True)
        batch=(batch-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
        with torch.inference_mode():
            f=network.avgpool(network.features(batch)).flatten(1)
            return F.normalize(f,dim=1).numpy()
    qimages=[]
    for key in qids:
        path=run/f"eligibility/confirm/rgb/{key}.png"
        assert sha(path)==sha(run/f"capture/confirm/data/rgb/{key}.png")
        qimages.append(rgb(path))
    qfeat=encode(qimages)
    rankings={}
    for arm in ("H","M90"):
        root=Path(read(run/f"local/confirm/A_{arm}/results/audit.json")["inputs"]["gallery"]);assert root==run/f"observe/dev/A_{arm}/gallery"
        paths=sorted((root/"rgb").glob("*.png"));ids=[];features=[]
        for start in range(0,len(paths),8):
            chunk=[(p.stem,rgb(p)) for p in paths[start:start+8]]
            good=[(name,im) for name,im in chunk if im.any()]
            if good:
                ids.extend(name for name,im in good);features.extend(encode([im for name,im in good]))
        cosine=qfeat@np.stack(features).T
        rankings[arm]=[[(ids[j],float(sim[j])) for j in np.argsort(-sim,kind="stable")] for sim in cosine]
    # The ranking above used no pose. Only the database's poses/depth enter solving.
    qs=read(run/"lists/confirm_low.json")
    gallery=read(run/"lists/gallery_low.json")
    poses={r["id"]:np.array(r["c2w"]) for r in gallery["frames"]}
    K=np.array(gallery["K"])
    recovered={}
    for arm,rank in rankings.items():
        dir_=Path(read(run/f"local/confirm/A_{arm}/results/audit.json")["inputs"]["gallery"])
        recovered[arm]={}
        for idx,key in enumerate(qids):
            keypoints,features=detector.detectAndCompute(cv2.cvtColor(qimages[idx],cv2.COLOR_RGB2GRAY),None)
            p=np.array([v.pt for v in keypoints])
            result=[]
            for name,similarity in rank[idx][:5]:
                r=local(detector,features,p,rgb(dir_/f"rgb/{name}.png"),np.load(dir_/f"z/{name}.npy"),poses[name],K)
                result.append(dict(id=name,cosine=similarity,**r))
            solved=[r for r in result if "pose" in r]
            best=min(solved,key=lambda r:(-r["inliers"],r["median_px"],result.index(r))) if solved else None
            recovered[arm][key]=(result,best)
    qposes={r["id"]:np.array(r["c2w"]) for r in qs["frames"]}
    report={}
    for arm,by_q in recovered.items():
        records=run/f"local/confirm/A_{arm}/results"
        released=read(records/"unseal.json")["rankings"]
        gold_pnp={r["id"]:r for r in read(records/"pnp.json")["rows"]}
        report[arm]={}
        for idx,key in enumerate(qids):
            qpose=qposes[key]
            eligible={g for g,p in poses.items() if (_:=errors(qpose,p))[0]<=.50 and _[1]<=30.}
            rank=rankings[arm][idx]
            assert [n for n,sim in rank[:10]]==[r["id"] for r in released[key][:10]]
            max_delta=max(abs(v-r["cosine"]) for (name,v),r in zip(rank[:10],released[key][:10],strict=True))
            assert max_delta<=1.e-6
            result,best=by_q[key]
            gold=gold_pnp[key]
            assert [r["matches"] for r in result]==[r["mutual_matches"] for r in gold["attempts"]]
            assert (best is None)==(gold["status"]=="NO_VERIFIED_POSE")
            estimate=None
            if best:
                assert best["id"]==gold["selected_gallery_id"]
                error=errors(qpose,best["pose"])
                target=next(r for r in gold["attempts"] if r["gallery_id"]==best["id"])
                np.testing.assert_allclose(error,[gold["translation_m"],gold["rotation_deg"]],atol=2e-5)
                assert best["inliers"]==target["inliers"]
                estimate=dict(gallery=best["id"],translation_m=error[0],rotation_deg=error[1],final_inliers=best["inliers"])
            first_good=next((i for i,(name,sim) in enumerate(rank,1) if name in eligible),None)
            summarize=[{k:v for k,v in r.items() if k!="pose"} for r in result]
            report[arm][key]=dict(query_sha256=sha(run/f"eligibility/confirm/rgb/{key}.png"),
                                  eligible=sorted(eligible),available=len(rank),first_eligible_rank=first_good,
                                  top1_m_deg=errors(qpose,poses[rank[0][0]]),cosine_max_error=max_delta,
                                  candidates=summarize,pnp=estimate)
    assert report["M90"][qids[1]]["eligible"]==["g014_h018"] and report["M90"][qids[1]]["first_eligible_rank"]==7
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("out",type=Path);args=parser.parse_args()
    w=REPO.parent/"fly2twin_work";timer=monotonic()
    result=run_audit(w/"phase14_robot_view/icl/main_001",w/"models/torch/hub/checkpoints/alexnet-owt-7be5be79.pth")
    result.update(status="PASS",checked_utc=datetime.now(timezone.utc).isoformat(),wall_s=monotonic()-timer,
                  python=sys.version.split()[0],torch=torch.__version__,opencv=cv2.__version__,review_sha256=sha(Path(__file__)),cwd=str(REPO),
                  command=shlex.join([sys.executable,"-B","-m","scripts.phase14.review.confirmed_pose",str(args.out)]))
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n");print(args.out)


if __name__=="__main__": main()
