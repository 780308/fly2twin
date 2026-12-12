"""Verify the independent M2 scores against all three primary reports and inspect Adam state on CPU."""
import argparse
import json
from pathlib import Path

import torch
import numpy as np

from recon.io.ply import read_ply

from .baseline_model_review import digest, get_arrays, read
from .baseline_continuation_review import same


def optimizer_receipts(paths):
    states={k:torch.load(p,map_location="cpu",mmap=True,weights_only=False) for k,p in paths.items()}
    output={}
    for field,original in states["H2"]["optimizers"].items():
        start=next(iter(original["state"].values()))
        step=int(start["step"].item())
        if step!=50000:
            raise ValueError(f"Unexpected initial Adam step: {field}")
        arms={}
        for name,model in states.items():
            opt=model["optimizers"][field]
            state=next(iter(opt["state"].values()))
            if not same(opt["param_groups"],original["param_groups"]) or int(state["step"].item())!=model["iteration"]:
                raise ValueError(f"Optimizer hyperparameters or iteration changed: {field}/{name}")
            if set(state)!={"step","exp_avg","exp_avg_sq"}:
                raise ValueError(f"Unexpected Adam state: {field}/{name}")
            for attr in ("exp_avg","exp_avg_sq"):
                t=state[attr]
                if t.shape!=model["splats"][field].shape or not torch.isfinite(t).all():
                    raise ValueError(f"Invalid Adam moments: {field}/{name}/{attr}")
            arms[name]=state
        for attr in ("exp_avg","exp_avg_sq"):
            if torch.equal(arms["candidate"][attr],arms["control"][attr]):
                raise ValueError(f"Equal final moments: {field}/{attr}")
        output[field]=dict(initial_step=step,control_step=52000,candidate_step=52000,lr=original["param_groups"][0]["lr"],
                           moment_shape=list(start["exp_avg"].shape),all_finite=True,final_pair_moments_differ=True)
    return output


def compare(root,work):
    protocol=read(root/"study/phase11/protocol.json")
    base=read(root/"study/phase11/baseline.json")
    own_file=root/"study/phase11/pipeline_continuation_recompute.json"
    own=read(own_file)
    pair=work/protocol["run"]/"model/M2_pair"
    counters=optimizer_receipts({"H2":work/base["models"]["H2-50k"]["checkpoint"]["path"],
                               **{k:pair/k/"restart.pt" for k in ("control","candidate")}})
    compared={}
    for a,b in (("H2","control"),("H2","candidate"),("control","candidate")):
        key=f"{b}_vs_{a}"
        primary=pair/f"score_{b}_vs_{'50k' if a=='H2' else a}"/"summary.json"
        ref=read(primary)
        if ref["pairs"]!=182 or ref["protocol_sha256"]!=own["score_protocol_sha256"]:
            raise ValueError(f"Report identity differs: {primary}")
        independent=own["paired"][key]
        errors={}
        for arm,tag in ((a,ref["baseline"]),(b,ref["candidate"])):
            values=ref["joint"][tag]
            actual=own["metrics"][arm]
            fields=(("psnr","psnr_db"),("ssim","ssim"),("lpips","lpips_alex"),("tail_lpips","fixed_tail_lpips"),("coverage","coverage"))
            for metric,other in fields:
                errors[metric]=max(errors.get(metric,0.),abs(actual[metric]-values[other]))
            roi_error=abs(actual["named_roi_lpips"]-ref["named_roi_mean_lpips"][tag])
            errors["named_roi_lpips"]=max(errors.get("named_roi_lpips",0.),roi_error)
            for i,name in enumerate(("common_z_p50_m","common_z_p90_m")):
                diff=abs(independent["common_m"][arm][i]-values[name])
                errors[name]=max(errors.get(name,0.),diff)
        flags={"color":independent["appearance"],"p50":independent["depth_constraints"][0],"p90":independent["depth_constraints"][1],
               "roi":independent["local_constraint"],"coverage":independent["coverage_constraint"]}
        if flags!=ref["numeric_gates"] or all(flags.values())!=ref["passes_numeric_gate"]:
            raise ValueError(f"Frozen gates disagree: {key}")
        if any(v>(1e-5 if m=="psnr" else 1e-6) for m,v in errors.items()):
            raise ValueError(f"Excess discrepancy: {key}: {errors}")
        compared[key]={"primary_score_sha256":digest(primary),"absolute_difference_max_over_arms":errors,"identical_frozen_gate_flags":flags}
    dest=root/"study/phase11/pipeline_continuation_receipts.json"
    dest.write_text(json.dumps({"independent_score_sha256":digest(own_file),"optimizer_checks":counters,"reports":compared},indent=2)+"\n")
    print(dest,flush=True)


def check_export_fields(path,checkpoint):
    points=read_ply(path)
    weights=torch.load(checkpoint,map_location="cpu",mmap=True,weights_only=False)["splats"]
    n=len(points)
    if n!=1497688 or n!=len(weights["means"]):
        raise ValueError("Unexpected PLY size")
    fields=set()
    for offset in range(0,n,32768):
        sl=slice(offset,offset+32768)
        values={k:v[sl].detach().numpy() for k,v in weights.items()}
        q=values["quats"]
        q=q/np.linalg.norm(q,axis=1,keepdims=True)
        columns={k:values["means"][:,i] for i,k in enumerate("xyz")}
        columns.update({f"rot_{i}":q[:,i] for i in range(4)})
        columns.update({f"scale_{i}":values["scales"][:,i] for i in range(3)})
        columns["opacity"]=values["opacities"]
        columns.update({f"f_dc_{i}":values["sh0"][:,0,i] for i in range(3)})
        columns.update({f"f_rest_{i}":values["shN"][:,i%15,i//15] for i in range(45)})
        for key,expected in columns.items():
            if not np.array_equal(points[key][sl],expected):
                raise ValueError(f"PLY column {key} differs from checkpoint at row block {offset}")
        fields.update(columns)
    return dict(vertices=n,exact_parameter_columns=len(fields),sh_coefficients_per_channel=16,
                orientation="Compared exported unit wxyz against checkpoint wxyz divided by its per-vertex norm")


def ply_readback(root,work):
    protocol=read(root/"study/phase11/protocol.json")
    workpair=work/protocol["run"]/"model/M2_pair"
    records={}
    for name in ("control","candidate"):
        source=workpair/name/"restart.pt"
        ex=workpair/f"{name}_export"
        identity=read(ex/"identity.json")
        ply=ex/"export/gaussians.ply"
        scene=read(ex/"export/scene.json")
        direct=workpair/f"render_{name}"
        rr=read(direct/"render_receipt.json")
        matching=[p for p in workpair.rglob("render_receipt.json")
                  if (r:=read(p))["representation"]=="ply" and r["model"]==rr["model"] and r["scope"]=="d1"]
        if len(matching)!=1:
            raise ValueError(f"Expected one six-view PLY receipt for {name}: {matching}")
        report=matching[0]
        reopen=read(report)
        if (digest(ply)!=identity["export_sha256"][ply.name] or digest(ex/"export/scene.json")!=identity["export_sha256"]["scene.json"]
                or digest(source)!=identity["checkpoint_sha256"] or reopen["asset_sha256"]!=identity["export_sha256"][ply.name]
                or rr["asset_sha256"]!=identity["checkpoint_sha256"] or reopen["continuation_checkpoint_sha256"]!=rr["asset_sha256"]
                or reopen["continuation_export_receipt_sha256"]!=digest(ex/"identity.json")
                or scene["world_from_normalized"]!={"center":[0.,0.,0.],"meters_per_unit":1.}
                or set(reopen["outputs"])!=set(protocol["diagnostic"]["default_views"])):
            raise ValueError(f"Wrong export identity or camera scope for {name}")
        for key in ("rasterize_mode","render_mode","K_opencv","K_gsplat","resolution","eps2d","sh_degree",
                    "near_plane","far_plane","background_rgb","gaussians"):
            if rr[key]!=reopen[key]:
                raise ValueError(f"Render condition {key} changed")
        rows={}
        for label in reopen["outputs"]:
            split,frame=label.split("_")
            frame=str(int(frame))
            if rr["c2w"][split][frame]!=reopen["c2w"][split][frame]:
                raise ValueError(f"Mismatched pose for {name}/{label}")
            a,b=get_arrays(direct,label,rr),get_arrays(report.parent,label,reopen)
            rows[label]={}
            for field,u,v in zip(("rgb","depth_m","alpha"),a,b):
                diff=np.abs(u-v)
                rows[label][field]=dict(mae=float(diff.mean(dtype=np.float64)),max=float(diff.max()))
        records[name]={"export_sha256":digest(ply),"checkpoint_sha256":rr["asset_sha256"],
                       "ply_render_receipt_sha256":digest(report),"checkpoint_render_receipt_sha256":digest(direct/"render_receipt.json"),
                       "fields":check_export_fields(ply,source),"paired_views":rows}
    output=root/"study/phase11/pipeline_continuation_ply.json"
    output.write_text(json.dumps(records,indent=2,allow_nan=False)+"\n")
    print(output,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--ply",action="store_true",help="audit both SH3 PLYs and the paired six-view renders")
    args=p.parse_args()
    torch.set_num_threads(2)
    entry=ply_readback if args.ply else compare
    entry(Path(__file__).resolve().parents[2],args.work.resolve())
