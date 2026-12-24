"""Compare runs on the very same requests. Repeated computations are not extra observations."""
import argparse
from pathlib import Path

from scripts.phase12.runtime import fingerprint,read,sha,write
from .counts import groupby,paired,read_rows,summary
from .recheck import ARMS,ROOT,calculate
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


def verify_server(main, second):
    """This part needs the original runs. The numeric comparison below only needs the small tables."""
    record = {}
    for group in ("build","dev","gallery_low","explore","confirm"):
        name = f"capture/{group}/data/manifest.json"
        def identities(run):
            items = read(run/name)["frames"]
            for item in items:
                item.pop("seconds")
            return items
        first = identities(main)
        if first != identities(second):
            raise ValueError(f"RGB-D observation drift for {group}")
        record[group] = len(first)
    for name,digest in read(ROOT/"confirmation.json")["lists"].items():
        if not sha(main/"lists"/name) == digest == sha(second/"lists"/name):
            raise ValueError(f"Unrecognized allocation: {name}")
    for name in ("guide/groups.json","rig/motion.json"):
        if sha(main/name) != sha(second/name):
            raise ValueError(f"Different camera or roster {name}")
    for arm in ("H","M90"):
        def training(run):
            model = read(run/f"train/{arm}/training_spec.json")
            references = model["inputs"]
            cache_file = run/f"seed/{arm}/cache/receipt.json"
            init_file = run/f"seed/{arm}/H2.json"
            protocol = run/f"build/{arm}/survey/protocol.json"
            init,cache = read(init_file),read(cache_file)
            if not (references.pop("initializer_receipt_sha256") == sha(init_file)
                    and references.pop("cache_receipt_sha256") == sha(cache_file) == init.pop("cache_receipt_sha256")
                    and references.pop("survey_protocol_sha256") == sha(protocol) == cache.pop("survey_protocol_sha256")):
                raise ValueError(f"Broken initialization chain: {arm}")
            init.pop("seconds")
            cache.pop("seconds")
            return model,init,cache
        if training(main) != training(second):
            raise ValueError(f"Training parameters or initialization differ: {arm}")
    return dict(acquisitions_and_assignments_equal=True,frames=record,
                training_recipe_cache_and_initialization_equal=True)


def verify_reads(runs, lineage):
    """Compare the logged paths after substituting only the two run roots and their own drives."""
    drives = []
    for run in runs:
        parents = read(run/"_state/rig.json")["parents"]
        drive, = [Path(s) for s in parents if Path(s).parent == run.parent]
        drives.append(drive)
    reports = []
    for root,drive,stages in zip(runs,drives,lineage,strict=True):
        def normalized(name):
            path = Path(name)
            for folder,label in ((root,"@run"),(drive,"@drive")):
                if path.is_relative_to(folder):
                    return str(Path(label)/path.relative_to(folder))
            if any(path.is_relative_to(r) for r in runs):
                raise ValueError(f"Cross-run data opened: {name}")
            return name

        report = {}
        for stage,summary in stages.items():
            folder = root/"_attempts"/summary["attempt"]/stage
            file = folder/"reads.json"
            if sha(file)!=summary["paths"] or sha(folder/"receipt.json")!=summary["receipt"]:
                raise ValueError(f"Unexpected logged read set for {stage}")
            deps = summary["parents"]
            opened = read(file)
            if len(set(opened))!=len(opened) or len(opened)!=read(folder/"receipt.json")["read_count"]:
                raise ValueError(f"Bad read count for {stage}")
            report[stage] = dict(reads=sorted(map(normalized,opened)),parents=sorted(map(normalized,deps)),
                                 software={k:v for k,v in deps.items() if not Path(k).is_absolute()})
        reports.append(report)
    different = sorted(k for k in reports[0] if reports[0][k]!=reports[1][k])
    if different:
        raise ValueError(f"Changed parent, software or read set: {different}")
    return dict(drives=list(map(str,drives)),stages=len(reports[0]),normalized=fingerprint(reports[0]),
                stage_path_pairs=sum(len(r["reads"]) for r in reports[0].values()))


def paired_repetition(values):
    """From two (H, M90) pairs, expose arm drift as well as effect drift."""
    (h,m),(h2,m2) = values
    return dict(H=[h,h2],M90=[m,m2],effects=[m-h,m2-h2],
                repeat_noise=max(abs(h-h2),abs(m-m2),abs((m-h)-(m2-h2))))


def stability(metrics,split,method):
    h,m = method+"_H",method+"_M90"
    arms = [v["quality"][split]["arms"] for v in metrics]
    tasks = [v["tasks"][split] for v in metrics]
    out = {"q20":paired_repetition([(v[h]["18"]["q20"],v[m]["18"]["q20"]) for v in arms])}
    for field in ("top1_45","top1","top1_55","top5"):
        out[field] = paired_repetition([(task[h]["all"][field],task[m]["all"][field]) for task in tasks])
    for tag in ("hits50","five50"):
        changes = [task[m]["delta"][tag] for task in tasks]
        out[tag] = dict(shared_gains=sorted(set(changes[0]["gains"]) & set(changes[1]["gains"])),
                        shared_losses=sorted(set(changes[0]["losses"]) & set(changes[1]["losses"])),
                        distinct_galleries=[len(r["winning_gallery"]) for r in changes],
                        max_wins_from_one_image=[max(r["winning_gallery"].values(),default=0) for r in changes])
    for tag in ("top1","q20"):
        def segment(i,g):
            if tag=="top1":
                return {s:row["top1"] for s,row in tasks[i][g]["by_segment"].items()}
            return arms[i][g]["18"]["q20_by_segment"]
        ids = segment(0,h)
        out[tag]["segment_effects"] = {s:[segment(i,m)[s]-segment(i,h)[s] for i in (0,1)] for s in ids}
    return out


def same_sources(one,two):
    for filename,fields in (
        ("inputs",("group","id","site","rgb_sha256","depth_sha256","measured")),
        ("meshes",("asset","group","input_sha256","tsdf_voxel_m","tsdf_truncation_m","atlas_slots",
                   "physics","motion","trajectory","world")),
        ("gaussians",("asset","input_sha256","raw_manifest_sha256","seed","resolution","steps","sh")),
        ("ranks",("scene","asset","split","id","segment","query_status","query_sha256","eligible")),
        ("motion",("asset","backend","motion","id"))):
        def selected(folder):
            return [tuple(row[k] for k in fields) for row in rows(folder/(filename+".csv"))]
        if selected(one) != selected(two):
            raise ValueError(f"Unpaired comparison in {filename}")


def independent(main,second,one,two,*,tables_only=False):
    metrics = [calculate(p,False) for p in (one,two)]
    same_sources(one,two)
    result = dict(base=str(main),repeated=str(second),software={},visual={},localization={},stability={},
                  inventory=[sha(p/"inventory.json") for p in (one,two)])
    if not tables_only:
        result["server"] = verify_server(main, second)
    lineage = [read(t/"lineage.json")["stages"] for t in (one,two)]
    if set(lineage[0]) != set(lineage[1]):
        raise ValueError("Cold attempt did not run the same stages")
    if any(lineage[0][s]["receipt"]==lineage[1][s]["receipt"] for s in lineage[0]):
        raise ValueError("Unexpected reuse of a stage receipt")
    result["software"] = dict(stages=len(lineage[0]),different_opened_code=sorted(
        s for s in lineage[0] if lineage[0][s]["code"]!=lineage[1][s]["code"]))
    if not tables_only:
        result["server"]["reads"] = verify_reads((main,second),lineage)
    rank_tables = [rows(p/"ranks.csv") for p in (one,two)]
    for split in ("dev","confirm","explore"):
        result["visual"][split]=compare(one,two,split)
        if split=="explore":
            continue
        result["stability"][split] = {method:stability(metrics,split,method) for method in ("A","C")}
        result["localization"][split]={}
        for label in (*ARMS,"A_H_high","world"):
            views=[v["tasks"][split][label] for v in metrics]
            comparison={k:[m["all"][k] for m in views] for k in ("top1","top5","failures")}
            if "pnp" in views[0]:
                comparison["pnp"]=[m["pnp"]["hits"] for m in views]
            ranks = [[r for r in table if r["split"]==split and r["asset"]==label] for table in rank_tables]
            comparison["changed"] = {k:[a["id"] for a,b in zip(*ranks,strict=True) if a[k]!=b[k]]
                                     for k in ("best","top1","top5")}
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
    cli.add_argument("--tables-only",action="store_true",help="Recount the two releases without the server assets")
    args=cli.parse_args()
    if args.out.exists():
        raise ValueError("Use an independent receipt path")
    root,replica=[Path(read(t/"inventory.json")["root"]) for t in (args.tables,args.fresh_tables)]
    if root.resolve()==replica.resolve():
        raise ValueError("Cold test cannot refer to the same run")
    report=independent(root,replica,args.tables,args.fresh_tables,tables_only=args.tables_only)
    write(args.out,report)
    print("Server source manifests", "NOT CHECKED" if args.tables_only else "verified")
    print(report["software"])
    for method,row in report["stability"]["confirm"].items():
        print(method,"Q20 effects (pp)",[round(100*x,4) for x in row["q20"]["effects"]],
              "repeat noise (pp)",round(100*row["q20"]["repeat_noise"],4),
              "Top1 gains",row["top1"]["effects"],"repeat noise",row["top1"]["repeat_noise"])


if __name__ == "__main__":
    main()
