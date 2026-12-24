"""Check release diagnostics against the locked raw galleries, ranked trials and costs."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from math import isclose
import os
from pathlib import Path
import shlex
from statistics import mean
import subprocess
import sys

import numpy as np
from PIL import Image

from scripts.phase14.review.delivery import group, pose_errors
from scripts.phase14.review.main_table import REPO, rows, sha


def catalog(path):
    return {r["id"]:r for r in json.loads(path.read_text())["frames"]}


def counts(run, release):
    truth_root=run/"capture/gallery_low/data"
    cameras=catalog(truth_root/"manifest.json")
    gallery=group(rows(release/"gallery_trace/gallery_quality.csv"),"id")
    total=0
    for (name,),data in gallery.items():
        camera=cameras[name];z=np.load(truth_root/camera["z"])
        rgb=np.array(Image.open(truth_root/camera["rgb"]).convert("RGB"))
        refs=np.isfinite(z)&(z>0)
        for r in data:
            total+=1
            root=run/f"observe/dev/{r['asset']}/gallery"
            f=root/f"z/{name}.npy"
            if r["status"]=="ERROR":
                assert not r["prediction_sha256"]
                ok=np.zeros_like(refs); pred=np.zeros_like(z)
            else:
                assert sha(f)==r["prediction_sha256"] and r["source_sha256"]==camera["sha256"]["z"]
                pred=np.load(f)
                ok=(pred>0)&np.isfinite(pred)
                if r["asset"].startswith("C_"):
                    a=np.load(root/f"alpha/{name}.npy")
                    assert int((a<.6).sum())==int(r["alpha_rejected"])
                    ok&=a>=.6
                img=np.array(Image.open(root/f"rgb/{name}.png").convert("RGB"))
                psnr=-10*np.log10(max(1e-12,(((rgb.astype(np.float64)-img)/255.)**2).mean()))
                assert isclose(float(r["psnr_db"]),psnr,rel_tol=1e-10)
            d=abs(z[refs&ok].astype(float)-pred[refs&ok])
            vals=[int(refs.sum()),len(d),int(refs.sum())-len(d),int((d>.2).sum()),int((d<=.2).sum()),
                  int((d<=.1).sum()),int((d<=.05).sum()),int((refs&(z<.5)).sum())]
            assert vals==[int(r[k]) for k in ("reference","paired","missing","excess","good","good10","good05","under_05m")]
            if len(d):
                assert isclose(d.mean(),float(r["mae_m"])) and isclose(np.percentile(d,90),float(r["p90_m"]))
    return total


def ranks(run,release):
    cams=catalog(run/"lists/gallery_low.json");out={};n=0
    for (split,tag),data in group(rows(release/"gallery_trace/eligible_ranks.csv"),"split","asset").items():
        poses=catalog(run/f"lists/{split}_low.json")
        root=run/f"local/{split}/{tag}/results"
        sealed=json.loads((root/"unseal.json").read_text())
        with np.load(root/"ranking_opaque.npz") as paths:
            for r in data:
                key=r["id"]
                q=sealed["slot_ids"]["query"].index(key);g=sealed["slot_ids"]["gallery"]
                ids=[g[i] for i in paths["ranks"][q]]
                values=sealed["rankings"][key]
                legal={i for i,c in cams.items() if all(x<=m for x,m in zip(pose_errors(np.asarray(poses[key]["c2w"]),np.asarray(c["c2w"])),(.5,30.)))}
                available=[(i+1,x) for i,x in enumerate(ids) if x in legal]
                assert legal==set(r["eligible"].split()) and len(available)==int(r["available"])
                assert ids[0]==r["first"] and float(r["cosine"])==values[0]["cosine"]
                if available:
                    rank,eligible=available[0]
                    assert rank==int(r["eligible_rank"]) and eligible==r["best_eligible"] and float(r["eligible_cosine"])==values[rank-1]["cosine"]
                else: assert r["eligible_rank"]==r["best_eligible"]==r["eligible_cosine"]==""
                if key=="confirm3_06_h018": out[tag]={"first":ids[0],"eligible":available}
                n+=1
    return dict(queries=n,corner=out)


def parts(run,release):
    parts=group(rows(release/"corner/parts.csv"),"id","asset")
    full=group(rows(release/"tables/frames.csv"),"split","id","asset")
    galleries=group(rows(release/"gallery_trace/gallery_quality.csv"),"id","asset")
    result={}
    for (name,tag),values in parts.items():
        split="confirm" if name.startswith("confirm") else "gallery_low"
        visible=catalog(run/f"capture/{split}/data/manifest.json")[name]["visible_material_pixels"]
        assert {v["part"]:int(v["reference"]) for v in values}==visible
        target=(full[split,name,tag] if split=="confirm" else galleries[name,tag])[0]
        for k in ("reference","good","good05","good10","paired","missing","excess"):
            assert sum(int(v[k]) for v in values)==int(target[k])
        for v in values:
            if v["part"]=="foot_lamp2": result[name+"/"+tag]={k:int(v[k]) for k in ("reference","good","under_05m")}
    return result


def expenses_and_explore(run, release):
    records=rows(release/"tables/costs.csv");observed=defaultdict(list)
    groups=group(rows(release/"tables/inputs.csv"),"group")
    captures=catalog(run/"capture/build/data/manifest.json")
    for row in records:
        parts=row["stage"].split("/");kind=parts[0]
        if len(parts)>=3 and kind in {"local","observe","compare","score","reload","rescore"}: tag=parts[2]
        elif kind in {"inputs","package","build","validate"}: tag="A_"+parts[1]
        elif kind=="guide": tag="A_G36"
        elif "pilot" in row["stage"]: tag="pilot"
        elif kind in {"seed","train","witness"}: tag="C_"+parts[1]
        else: tag="shared"
        observed[tag].append(row)
    totals={}
    for r in rows(run.parent/"derived_visual_003/cost_by_stage.csv"):
        tag=r["asset"];items=observed[tag]
        total=sum(float(i["seconds"]) for i in items)
        assert len(items)==int(r["stages"]) and isclose(total,float(r["charged_s"]))
        assert isclose(sum(float(i["worker_cpu_s"]) for i in items),float(r["worker_cpu_s"]))
        assert isclose(max(float(i["peak_rss_kib"]) for i in items)/1024.,float(r["peak_rss_mib"]))
        if r["selected_sensor_s"]:
            cams=groups[tag[2:].removesuffix("_r"),]
            assert len(cams)==362
            assert isclose(sum(captures[c["id"]]["seconds"] for c in cams),float(r["selected_sensor_s"]))
            heights=[captures[c["id"]]["height_m"] for c in cams]
            assert sum(a!=b for a,b in zip(heights,heights[1:]))==int(r["ordered_height_changes"])
        totals[tag]=total
    staged=group(rows(release/"tables/frames.csv"),"split","asset","id")
    segs=group(rows(run.parent/"derived_visual_003/segments.csv"),"split","asset","segment","height_cm")
    metrics={}
    for tag in ("A_G36","A_M36"):
        raw=rows(run/f"score/explore/{tag}/frames.csv")
        assert len(raw)==20
        for r in raw:
            port,=staged["explore",tag,r["id"]]
            assert all(port[k]==v for k,v in r.items())
        metrics[tag]={}
        for (name,),rs in group(raw,"segment").items():
            assert len(rs)==10
            q=mean(int(r["good"])/int(r["reference"]) for r in rs)
            r,=segs["explore",tag,name,"18"]
            assert isclose(q,float(r["q20"]))
            metrics[tag][name]=q
    return dict(portable_stages=len(records),asset_charged_s=totals,summed_stage_wall_s=sum(totals.values()),
                exploration=metrics,exploration_equal_segment_delta=mean(metrics["A_G36"].values())-mean(metrics["A_M36"].values()))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);opts=p.parse_args()
    release=REPO/"study/phase14/evidence";run=REPO.parent/"fly2twin_work/phase14_robot_view/icl/main_001"
    report=dict(gallery_views=counts(run,release),traces=ranks(run,release),corner=parts(run,release),
                costs_and_exploration=expenses_and_explore(run,release),learning_commands={})
    for flag in ("--lesson","--visual-only"):
        call=["python3","-B","-m","scripts.phase14.recheck",flag]
        result=subprocess.run(call,cwd=REPO,check=True,capture_output=True,text=True)
        report["learning_commands"][flag]={"command":shlex.join(call),"exit":result.returncode,"stdout":result.stdout,"stderr":result.stderr}
    report.update(status="PASS",checked_utc=datetime.now(timezone.utc).isoformat(),cpu_only=os.environ["CUDA_VISIBLE_DEVICES"]=="",
                  command=shlex.join([sys.executable,"-B","-m","scripts.phase14.review.diagnostics",str(opts.out)]),
                  python=sys.version.split()[0],numpy=np.__version__,source_sha256=sha(Path(__file__)),cwd=str(REPO))
    opts.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report["gallery_views"],report["traces"]["queries"],report["costs_and_exploration"]["exploration_equal_segment_delta"])


if __name__=="__main__": main()
