"""Compare runs on the very same requests. Repeated computations are not extra observations."""
import argparse
from pathlib import Path

from scripts.phase12.runtime import read,sha,write
from .counts import groupby,paired,read_rows,summary
from .recheck import ARMS,calculate
from .task_table import rows


def compare(a,b,split):
    views = {}
    for name,items in zip(("first","repeat"),(a,b)):
        selected = [r for r in read_rows(items/"frames.csv") if r["split"]==split]
        views[name] = groupby(selected,"asset")
    result={}
    for tag,left in views["first"].items():
        right = views["repeat"][tag]
        paired(left,right)
        differences={k:sum(r[k]!=s[k] for r,s in zip(left,right,strict=True)) for k in
                     ("id","reference","target_sha256","rgb_sha256","z_sha256","alpha_sha256","good","status")}
        heights={}
        for h,part in groupby(left,"height_cm").items():
            other=[r for r in right if r["height_cm"]==h]
            change=paired(part,other)
            f,g=summary(part),summary(other)
            heights[h]=dict(effect=change["effect"],before=f["q20"],after=g["q20"],
              max_q20=max(abs(x["q20"]-y["q20"]) for x,y in zip(part,other,strict=True) if x["reference"]),
              delta_psnr=g["psnr_db"]-f["psnr_db"],delta_lpips=g["lpips"]-f["lpips"])
        result[tag]=dict(frames=len(left),different=differences,heights=heights)
    return result


def independent(main,second,one,two):
    metrics=[calculate(p,False) for p in (one,two)]
    result=dict(base=str(main),repeated=str(second),software={},visual={},localization={})
    for group in ("build","dev","gallery_low","explore","confirm"):
        name=f"capture/{group}/data/manifest.json"
        def identities(run):
            source=read(run/name)
            return [(r["id"],r["c2w"],r["sha256"]) for r in source["frames"]]
        if identities(main) != identities(second):
            raise ValueError(f"RGB-D observation drift for {group}")
    for name in ("lists/groups.json","lists/gallery_low.json","lists/confirm.json",
                 "lists/dev.json","guide/groups.json","rig/motion.json"):
        if sha(main/name) != sha(second/name):
            raise ValueError(f"Different camera or roster {name}")
    result["acquisitions_and_assignments_equal"]=True
    lineage=[read(t/"lineage.json")["stages"] for t in (one,two)]
    if set(lineage[0]) != set(lineage[1]):
        raise ValueError("Cold attempt did not run the same stages")
    result["software"] = dict(stages=len(lineage[0]),different_opened_code=sorted(
        s for s in lineage[0] if lineage[0][s]["code"]!=lineage[1][s]["code"]))
    for split in ("dev","confirm","explore"):
        result["visual"][split]=compare(one,two,split)
        if split=="explore":
            continue
        result["localization"][split]={}
        for label in (*ARMS,"A_H_high","world"):
            views=[v["tasks"][split][label] for v in metrics]
            comparison={k:[m["all"][k] for m in views] for k in ("top1","top5","failures")}
            if "pnp" in views[0]:
                comparison["pnp"]=[m["pnp"]["hits"] for m in views]
            result["localization"][split][label]=comparison
    result["effects"]={}
    for name,v in zip(("first","repeat"),metrics):
        q=v["quality"]["confirm"]
        result["effects"][name]=dict(A=q["effect"],C=q["arms"]["C_M90"]["18"]["vs_base"]["effect"]["q20"],
                  A_alternate=q["alternate_effect"],A_noise=q["repeat_noise"],checks=v["quality_checks"],
                  task=v["task_change"]["confirm"],explore=v["explore"]["paired"]["effect"]["q20"])
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for field in ("tables","fresh_tables","out"):
        cli.add_argument(field,type=Path)
    args=cli.parse_args()
    if args.out.exists():
        raise ValueError("Use an independent receipt path")
    root,replica=[Path(read(t/"inventory.json")["root"]) for t in (args.tables,args.fresh_tables)]
    if root.resolve()==replica.resolve():
        raise ValueError("Cold test cannot refer to the same run")
    report=independent(root,replica,args.tables,args.fresh_tables)
    write(args.out,report)
    print(report["software"],report["effects"])


if __name__ == "__main__":
    main()
