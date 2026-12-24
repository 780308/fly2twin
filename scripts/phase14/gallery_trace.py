"""Explain the locked rankings with the already captured gallery. No new renders or task trials."""
import argparse
from pathlib import Path
import cv2
import numpy as np

from scripts.phase12.runtime import read, sha
from scripts.phase12.appearance import read_rgb
from .quality import prediction, depth_counts
from .task_table import cameras, error, rows, write
from .recheck import ARMS


def trace(run, tables, out):
    if (read(tables/"inventory.json")["stage"] != "complete" or
            not (run/"_state/rescore/confirm/C_M90.json").is_file()):
        raise ValueError("Complete the sealed evaluation first")
    out.mkdir(parents=True,exist_ok=False)
    poses = cameras(run/"lists/gallery_low.json")
    source = run/"capture/gallery_low/data"
    truth = cameras(source/"manifest.json")
    if list(poses) != list(truth):
        raise ValueError("Missing original world gallery")
    produced = {tag:run/"observe/dev"/tag/"gallery" for tag in ARMS}
    predictions = {tag:cameras(root/"manifest.json") for tag,root in produced.items()}
    measured, affected = [], []
    images = {(v["split"],v["asset"],v["id"]):v for v in rows(tables/"gallery.csv")}
    for key,p in poses.items():
        original = truth[key]
        if (p["c2w"]!=original["c2w"] or
                any(sha(source/original[k])!=original["sha256"][k] for k in ("rgb","z"))):
            raise ValueError("Changed original view")
        z = np.load(source/original["z"],allow_pickle=False)
        mask = np.isfinite(z)&(z>0)
        ref = read_rgb(source/original["rgb"])
        if mask.sum()!=original["reference_valid"]:
            raise ValueError("Reference validity drift")
        for tag,folder in produced.items():
            item = predictions[tag][key]
            for split in ("dev","confirm"):
                for t,digest in ((tag,item.get("rgb_sha256","")),("world",original["sha256"]["rgb"])):
                    if images[split,t,key]["sha256"]!=digest:
                        raise ValueError("Gallery pixel mismatch between observation and ranking")
            pred,valid,rgb,rejected = prediction(folder,item)
            counts = depth_counts(z,pred,valid,mask)
            if rgb is not None:
                squared = ((ref.astype("f8")-rgb)/255.)**2
                psnr = float(-10*np.log10(max(squared.mean(),1e-12)))
            else:
                psnr = None
            measured.append(dict(run=run.name,scene="icl",asset=tag,id=key,site=p["site"],height_cm=18,
                status=item["status"],**counts,under_05m=original["under_0_5_m"],alpha_rejected=rejected,
                psnr_db=psnr,source_sha256=original["sha256"]["z"],prediction_sha256=item.get("z_sha256")))
    write(out/"gallery_quality.csv",measured)
    for split in ("dev","confirm"):
        query = cameras(run/"lists"/(split+"_low.json"))
        ranked = {(v["asset"],v["id"]):v for v in rows(tables/"ranks.csv") if v["split"]==split}
        for tag in (*ARMS,"world"):
            record = read(run/"local"/split/tag/"results/unseal.json")
            for key,q in query.items():
                ranking = record["rankings"].get(key,[])
                names = [i["id"] for i in ranking]
                row = ranked[tag,key]
                if names != row["ranking"].split():
                    raise ValueError("Rank order changed")
                labels = set()
                for name,g in poses.items():
                    t,a = error(q["c2w"],g["c2w"])
                    if t<=.50 and a<=30:
                        labels.add(name)
                idx = next((i for i,k in enumerate(names) if k in labels),None)
                if (len(labels) != int(row["eligible"]) or sum(k in labels for k in names)!=int(row["available"])
                        or (idx == 0)!=bool(int(row["top1"]))
                        or (idx is not None and idx<5)!=bool(int(row["top5"]))):
                    raise ValueError("Different localization criteria")
                affected.append(dict(run=run.name,scene="icl",split=split,segment=q["segment"],
                    id=key,height_cm=18,asset=tag,eligible=" ".join(sorted(labels)),available=row["available"],
                    first=row["best"],cosine=ranking[0]["cosine"] if ranking else None,
                    best_eligible=names[idx] if idx is not None else None,
                    eligible_rank=idx+1 if idx is not None else None,
                    eligible_cosine=ranking[idx]["cosine"] if idx is not None else None))
    write(out/"eligible_ranks.csv",affected)
    print(len(measured),"gallery views and",len(affected),"fixed ranked queries")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("run","tables","out"):
        cli.add_argument(name,type=Path)
    cv2.setNumThreads(1)
    trace(**vars(cli.parse_args()))
