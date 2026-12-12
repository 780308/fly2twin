"""Reopen the M2 continuations on CPU; independently recover their training order and score all three arms."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchmetrics.functional.image import structural_similarity_index_measure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from .baseline_model_review import digest, get_arrays, read


def same(x, y):
    if torch.is_tensor(x):
        return torch.equal(x, y)
    if isinstance(x, np.ndarray):
        return np.array_equal(x, y)
    if isinstance(x, dict):
        return x.keys()==y.keys() and all(same(x[k],y[k]) for k in x)
    if isinstance(x, (list,tuple)):
        return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
    return x==y


def checkpoints(pair, start_path, frozen):
    plan=read(pair/"plan.json")
    plan_hash=digest(frozen)
    if plan_hash!=digest(pair/"plan.json") or plan["checkpoint_sha256"]!=digest(start_path):
        raise ValueError("Training plan or initial checkpoint differs")
    original=torch.load(start_path,map_location="cpu",weights_only=False,mmap=True)
    ids=np.array(plan["training_ids"])
    n=len(ids)
    rng=np.random.default_rng()
    rng.bit_generator.state=original["rng"]["order"]
    permutation=np.array(original["permutation"])
    control=[]
    first,end=plan["start"],plan["stop"]
    for t in range(first,end):
        if t%n==0:
            permutation=rng.permutation(n)
        control.append(int(ids[permutation[t%n]]))
    ref_draws=ids[np.array(plan["control_draws"])].tolist()
    if control!=ref_draws or n!=362:
        raise ValueError("Reset RNG does not produce frozen control permutation")
    proposed=control.copy()
    for row in plan["replacements"]:
        k=row["iteration"]-first-1
        if (proposed[k]!=row["removed"] or row["removed"] not in plan["low_error_train_ids"]
                or row["added"] not in plan["high_error_train_ids"]):
            raise ValueError("Unexpected sampler substitution")
        proposed[k]=row["added"]
    if proposed!=ids[np.array(plan["candidate_draws"])].tolist():
        raise ValueError("Candidate order differs from declared substitution")
    receipt={"start_sha256":plan["checkpoint_sha256"],"plan_sha256":plan_hash,"changed_draws":len(plan["replacements"])}
    states={}
    for name, expected in (("control",control),("candidate",proposed)):
        path=pair/name/"restart.pt"
        s=torch.load(path,map_location="cpu",weights_only=False,mmap=True)
        r=read(path.with_name("receipt.json"))
        checksum=digest(path)
        if (checksum!=r["final_checkpoint_sha256"] or r["source_checkpoint_sha256"]!=plan["checkpoint_sha256"]
                or r["plan_sha256"]!=plan_hash or s["phase11_sampling"]!={"plan_sha256":plan_hash,"arm":name}
                or s["iteration"]!=end or s["active_sh_degree"]!=3 or s["sequence"][:first]!=original["sequence"]
                or s["sequence"][first:]!=expected or not set(expected)<=set(ids)
                or any(not same(original[k],s[k]) for k in ("config","topology","scheduler","strategy_state"))
                or s["config"]["metric_smooth_l1_weight"]!=.2):
            raise ValueError(f"Unexpected training state: {name}")
        np.testing.assert_array_equal(s["visits"]-original["visits"],[Counter(expected)[i] for i in ids])
        for field,x in s["splats"].items():
            if x.shape!=original["splats"][field].shape or len(x)!=1497688 or not torch.isfinite(x).all():
                raise ValueError(f"Invalid field {field}")
        states[name]=s
        receipt[name]={"checkpoint_sha256":checksum,"effective_updates":len(expected),"distinct_train_ids":len(set(expected)),
                       "bytes":path.stat().st_size,"peak_reserved_mib":r["peak_reserved_mib"],"gpu_start":r["gpu_start"],
                       "lr_means":r["lr_means"],"seconds_active":r["seconds_active"]}
    if not same(states["candidate"]["rng"],states["control"]["rng"]):
        raise ValueError("Final RNG states differ for matched continuation")
    if same(states["candidate"]["splats"]["means"],states["control"]["splats"]["means"]):
        raise ValueError("Both checkpoints retained identical positions")
    receipt.update(verified_initial_prefix_updates=first,final_rng_equal=True,topology_config_scheduler_equal_to_start=True)
    return receipt


def run(work, run_dir):
    repo=Path(__file__).resolve().parents[2]
    protocol=read(repo/"study/phase11/protocol.json")
    baseline=read(repo/"study/phase11/baseline.json")
    if run_dir!=(work/protocol["run"]).resolve():
        raise ValueError("Wrong review output root")
    outputs=repo/"study/phase11/pipeline_continuation_recompute.json"
    pair=run_dir/"model/M2_pair"
    old=work/Path(protocol["sources"]["split"]["path"]).parents[1]
    source=work/baseline["models"]["H2-50k"]["checkpoint"]["path"]
    print(f"inputs={pair}, {old}, {source}; output={outputs}",flush=True)
    torch.set_num_threads(2)
    recovery=checkpoints(pair,source,repo/"study/phase11/evidence/model/m2_sampling_plan.json")
    print("verified both 52k optimizer checkpoints and recovered 50k RNG sequence",flush=True)
    split_record=read(old/"audit/split.json")
    old_root=Path(split_record["historical_survey"]).parents[2]
    raw=work/Path(split_record["dataset_root"]).relative_to(old_root)
    folders={"H2":run_dir/"model/M1_checkpoint/classic","control":pair/"render_control","candidate":pair/"render_candidate"}
    receipts={arm:read(path/"render_receipt.json") for arm,path in folders.items()}
    for arm,r in receipts.items():
        if r["asset_sha256"]!=(recovery["start_sha256"] if arm=="H2" else recovery[arm]["checkpoint_sha256"]):
            raise ValueError(f"Render uses a different checkpoint at {arm}")
        if any(r[k]!=receipts["H2"][k] for k in ("gaussians","rasterize_mode","sh_degree","K_opencv","K_gsplat",
                  "camera_sha256","frames","c2w","near_plane","far_plane","eps2d","render_mode","resolution","background_rgb")):
            raise ValueError(f"Reference grid or render mode changed for {arm}")
    metric=LearnedPerceptualImagePatchSimilarity(net_type="alex",normalize=True).cpu().eval()
    per=defaultdict(list)
    pooled=defaultdict(dict)
    rois=defaultdict(list)
    for split in ("legacy","extra"):
        image_rows={int(r["frame_id"]):r["rgb"] for r in csv.DictReader((old/"audit"/f"{split}.csv").open())}
        ids=[i for block in protocol["data"]["dev_blocks"][split].values() for i in block]
        if set(ids)!=set(image_rows) or len(ids)!=91:
            raise ValueError("Evaluation population changed")
        arrays=defaultdict(list)
        for i in ids:
            label=f"{split}_{i:03d}"
            photo=np.asarray(Image.open(raw/image_rows[i]).convert("RGB"))
            with np.load(old/"training/dev_cache"/split/f"{i:03d}.npz") as z:
                np.testing.assert_array_equal(photo,z["rgb"])
                measured,depth=z["mask"],z["depth"]
            arm_data={a:get_arrays(folder,label,receipts[a]) for a,folder in folders.items()}
            valid={a:measured & (z>0) & np.isfinite(z) & (alpha>=.6) for a,(_,z,alpha) in arm_data.items()}
            for a,b in combinations(folders,2):
                mask=valid[a]&valid[b]
                for c in (a,b):
                    arrays[a,b,c].append(np.abs(arm_data[c][1][mask]-depth[mask]))
            truth=photo.astype("f4")/255
            images=torch.from_numpy(np.stack([v[0] for v in arm_data.values()])).permute(0,3,1,2)
            ref=torch.from_numpy(truth).permute(2,0,1)[None].expand_as(images)
            with torch.inference_mode():
                lpips=metric.net(images,ref,normalize=True).flatten().tolist()
                ssim=structural_similarity_index_measure(images,ref,data_range=1.,reduction="none").tolist()
                crops=protocol["diagnostic"]["regions_xyxy_320"].get(f"{i:03d}",{}).get("crops",[]) if split=="extra" else []
                for crop in crops:
                    x,y,r,b=[v*2 for v in crop["xyxy"]]
                    vals=metric.net(images[:,:,y:b,x:r],ref[:,:,y:b,x:r],normalize=True).flatten().tolist()
                    for a,v in zip(folders,vals):
                        rois[a].append(v)
            for j,(a,(rgb,_,_)) in enumerate(arm_data.items()):
                mse=np.mean((rgb.astype("f8")-truth)**2)
                per[a].append(dict(label=label,split=split,tail=i in protocol["diagnostic"]["model_tail_by_split"][split],
                                   psnr=float(-10*np.log10(mse)),lpips=lpips[j],ssim=ssim[j],
                                   sensor=int(measured.sum()),covered=int(valid[a].sum())))
        for key,values in arrays.items():
            z=np.concatenate(values);pooled[key][split]=[len(z), *np.percentile(z,[50,90]).tolist()]
        print(f"recomputed {split} 3 x 91, fixed color/ROI and three common-depth pairs",flush=True)
    metrics={}
    for a,rows in per.items():
        metrics[a]={k:float(np.mean([r[k] for r in rows])) for k in ("psnr","ssim","lpips")}
        metrics[a]["named_roi_lpips"]=float(np.mean(rois[a]))
        metrics[a]["tail_lpips"]=float(np.mean([r["lpips"] for r in rows if r["tail"]]))
        metrics[a]["coverage"]=float(np.mean([sum(r["covered"] for r in rows if r["split"]==split)/
                sum(r["sensor"] for r in rows if r["split"]==split) for split in ("legacy","extra")]))
    result={}
    for a,b in combinations(folders,2):
        ma,mb=metrics[a],metrics[b]
        da,db=[np.mean([v[1:] for v in pooled[a,b,c].values()],axis=0) for c in (a,b)]
        ds=mb["psnr"]-ma["psnr"];dl=mb["lpips"]/ma["lpips"]-1
        dr=mb["named_roi_lpips"]/ma["named_roi_lpips"]-1
        dc=(mb["coverage"]-ma["coverage"])*100
        result[f"{b}_vs_{a}"]=dict(psnr_delta_db=ds,lpips_relative_delta=dl,named_roi_relative_delta=dr,coverage_delta_pp=dc,
                                    common_pixels_by_split={s:v[0] for s,v in pooled[a,b,a].items()},
                                    common_m={a:da.tolist(),b:db.tolist()},common_relative_delta=(db/da-1).tolist(),
                                    appearance=((dl<=-.05 and ds>=-.2) or (ds>=.5 and dl<=.02)),
                                    local_constraint=dr<=.02,depth_constraints=(db/da-1<=.05).tolist(),coverage_constraint=dc>=-.2,
                                    lpips_lower_views=sum(v["lpips"]<u["lpips"] for u,v in zip(per[a],per[b])))
    outputs.write_text(json.dumps(dict(method="CPU reopens original 50k and both 52k saved checkpoints; checks history, optimizer configuration, topology, schedule, RNG and actual sampled IDs, then reads 546 render NPZ files and 182 photos. Appearance evaluated once per arm and camera. Geometry pooled separately on the sensor-valid intersection of each pair; legacy and extra receive equal weight.",
                          score_protocol_sha256=digest(repo/"study/phase11/protocol.json"),checkpoints=recovery,metrics=metrics,
                          paired=result,render_receipt_sha256={a:digest(f/"render_receipt.json") for a,f in folders.items()}),
                          indent=2,allow_nan=False)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work",type=Path,required=True)
    ap.add_argument("--run",type=Path,required=True)
    args=ap.parse_args()
    run(args.work.resolve(),args.run.resolve())
