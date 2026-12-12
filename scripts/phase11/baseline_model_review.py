"""Independent CPU scoring of the frozen M1 single-variable pair and its PLY readbacks."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchmetrics.functional.image import structural_similarity_index_measure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def ledger(folder):
    return read(folder/"render_receipt.json")


def get_arrays(folder, label, receipt):
    entry=receipt["outputs"][label]
    p=folder/entry["file"]
    if digest(p)!=entry["sha256"]:
        raise ValueError(f"Bad render digest at {p}")
    with np.load(p) as z:
        return z["rgb"],z["depth"],z["alpha"]


def score(work,run):
    repo=Path(__file__).resolve().parents[2]
    p=read(repo/"study/phase11/protocol.json")
    base=read(repo/"study/phase11/baseline.json")
    if run!=(work/p["run"]).resolve():
        raise ValueError("Unexpected output root")
    old=work/Path(p["sources"]["split"]["path"]).parents[1]
    history=read(old/"audit/split.json")
    archive=Path(history["historical_survey"]).parents[2]
    raw=work/Path(history["dataset_root"]).relative_to(archive)
    out=repo/"study/phase11/pipeline_model_recompute.json"
    print(f"inputs={run/'model'}, {old}, {raw}; output={out}",flush=True)
    modes=["classic","antialiased"]
    dirs={m:run/"model/M1_checkpoint"/m for m in modes}
    pdirs={m:run/"model/M1_ply"/m for m in modes}
    receipts={m:ledger(dirs[m]) for m in modes}
    ply_receipts={m:ledger(pdirs[m]) for m in modes}
    for k in ["asset_sha256","gaussians","sh_degree","render_mode","packed","eps2d","near_plane","far_plane",
              "background_rgb","resolution","K_opencv","K_gsplat","camera_sha256","frames","c2w"]:
        if receipts[modes[0]][k]!=receipts[modes[1]][k]:
            raise ValueError(f"Non-raster variable differs: {k}")
    if any(receipts[m]["rasterize_mode"]!=m or receipts[m]["asset_sha256"]!=base["models"]["H2-50k"]["checkpoint"]["sha256"]
           or ply_receipts[m]["asset_sha256"]!=base["models"]["H2-50k"]["model"]["sha256"] for m in modes):
        raise ValueError("Model identity differs")
    torch.set_num_threads(2)
    metric=LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).cpu().eval()
    views=[]
    crops=[]
    pooled={}
    reopen_by_mode=defaultdict(list)
    for split in ("legacy","extra"):
        frames={int(x["frame_id"]):x["rgb"] for x in csv.DictReader((old/"audit"/f"{split}.csv").open())}
        frame_ids=[n for ns in p["data"]["dev_blocks"][split].values() for n in ns]
        if sorted(frames)!=sorted(frame_ids) or len(frames)!=91:
            raise ValueError("Split identity mismatch")
        cum={m:[] for m in modes}
        for i in frame_ids:
            label=f"{split}_{i:03d}"
            with Image.open(raw/frames[i]) as im:
                gt=np.array(im.convert("RGB"))
            with np.load(old/"training/dev_cache"/split/f"{i:03d}.npz") as ref:
                np.testing.assert_array_equal(gt,ref["rgb"])
                measured,zref=ref["mask"],ref["depth"]
            truth=gt.astype(np.float32)/255
            data=[get_arrays(dirs[m],label,receipts[m]) for m in modes]
            ok=[measured & np.isfinite(d) & (d>0) & (a>=.6) for _,d,a in data]
            common=ok[0]&ok[1]
            predicted=torch.from_numpy(np.stack([ele[0] for ele in data])).permute(0,3,1,2)
            reference=torch.from_numpy(truth).permute(2,0,1)[None].expand_as(predicted)
            with torch.inference_mode():
                scores=metric.net(predicted,reference,normalize=True).flatten().tolist()
                ssim=structural_similarity_index_measure(predicted,reference,data_range=1.,reduction="none").tolist()
                items=p["diagnostic"]["regions_xyxy_320"].get(f"{i:03d}",{}) if split=="extra" else {}
                for crop in items.get("crops",[]):
                    x,y,xx,yy=[v*2 for v in crop["xyxy"]]
                    roi=metric.net(predicted[:,:,y:yy,x:xx],reference[:,:,y:yy,x:xx],normalize=True).flatten().tolist()
                    crops.extend(dict(label=label,mode=m,roi=crop["label"],lpips=lp) for m,lp in zip(modes,roi))
            for n,m in enumerate(modes):
                rgb,z,_=data[n]
                mse=np.mean((rgb.astype(np.float64)-truth)**2)
                cum[m].append(np.abs(z[common]-zref[common]))
                views.append(dict(label=label,mode=m,split=split,frame=i,psnr=float(-10*np.log10(mse)),ssim=ssim[n],
                                  lpips=scores[n],sensor_px=int(measured.sum()),own_px=int(ok[n].sum()),
                                  common_px=int(common.sum()),tail=i in p["diagnostic"]["model_tail_by_split"][split]))
                if label in p["diagnostic"]["default_views"]:
                    ply=get_arrays(pdirs[m],label,ply_receipts[m])
                    reopen_by_mode[m].append({"label":label,"rgb_mae":float(np.abs(rgb-ply[0]).mean(dtype=np.float64)),
                                             "max_depth_abs_m":float(np.abs(z-ply[1]).max())})
        pooled[split]={m:np.percentile(np.concatenate(cum[m]),[50,90]).tolist() for m in modes}
        print(f"completed {split} x 2 modes",flush=True)
    joint={}
    for m in modes:
        domain=[v for v in views if v["mode"]==m]
        sc=[v for v in crops if v["mode"]==m]
        coverage=np.mean([sum(v["own_px"] for v in domain if v["split"]==split)/
                          sum(v["sensor_px"] for v in domain if v["split"]==split) for split in pooled])
        joint[m]={k:float(np.mean([v[k] for v in domain])) for k in ("psnr","ssim","lpips")}
        joint[m].update(named_roi_lpips=float(np.mean([v["lpips"] for v in sc])),
                        tail_lpips=float(np.mean([v["lpips"] for v in domain if v["tail"]])),coverage=coverage,
                        common_depth_p50_p90_m=np.mean([v[m] for v in pooled.values()],axis=0).tolist())
    a,b=[joint[m] for m in modes]
    ds=b["psnr"]-a["psnr"]
    dl=b["lpips"]/a["lpips"]-1
    dr=b["named_roi_lpips"]/a["named_roi_lpips"]-1
    dz=np.array(b["common_depth_p50_p90_m"])/a["common_depth_p50_p90_m"]-1
    dc=(b["coverage"]-a["coverage"])*100
    src=repo/"study/phase11/evidence/model"
    official={(r["mode"],r["split"],int(r["frame"])):r for r in csv.DictReader((src/"per_frame.csv").open())}
    errors={k:max(abs(v[k]-float(official[v["mode"],v["split"],v["frame"]][alias])) for v in views)
            for k,alias in (("psnr","psnr_db"),("ssim","ssim"),("lpips","lpips_alex"))}
    official_roi={(r["mode"],r["split"],int(r["frame"]),r["roi"]):r for r in csv.DictReader((src/"roi.csv").open())}
    errors["roi_lpips"]=max(abs(v["lpips"]-float(official_roi[v["mode"],"extra",int(v["label"].split("_")[1]),v["roi"]]["lpips_alex"])) for v in crops)
    if any(float(v)>2e-4 for v in errors.values()):
        raise ValueError(f"Source RGB metrics differ unexpectedly {errors}")
    pairs={(v["label"],v["mode"]):v["lpips"] for v in views}
    worse=sum(pairs[v["label"],"antialiased"]>v["lpips"] for v in views if v["mode"]=="classic")
    report=dict(method="Independent CPU evaluation directly from 364 checked render NPZs, 182 original PNGs and frozen registered sensor cache. SSIM and AlexNet LPIPS use the same declared network. Two PLY modes checked against 12 readback NPZs.",
                mode_receipt_sha256={m:digest(dirs[m]/"render_receipt.json") for m in modes},
                pixels_per_frame=640*480,cameras=182,named_crops_per_mode=8,model_receipt_population=len(views),
                joint=joint,paired_lpips_increase_count=int(worse),lpips_rel_delta=dl,psnr_delta_db=ds,
                roi_lpips_rel_delta=dr,common_depth_rel_delta=dz.tolist(),coverage_delta_pp=dc,
                max_abs_per_view_vs_primary=errors,positive_primary_gate=((dl<=-.05 and ds>=-.2) or (ds>=.5 and dl<=.02)),
                named_roi_constraint=(dr<=.02),depth_constraints=[bool(v<=.05) for v in dz],coverage_constraint=bool(dc>=-.2),
                matched_ply_reopen=reopen_by_mode,source_protocol_sha256=digest(repo/"study/phase11/protocol.json"))
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(joint,errors,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work",type=Path,required=True)
    ap.add_argument("--run",type=Path,required=True)
    args=ap.parse_args()
    score(args.work.resolve(),args.run.resolve())
