"""Recount the pre-registered endpoints, localization gates and safety denominators without a GPU."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .counts import (REQUIRED, TOTALS, acceptance, assess, groupby, paired,
                     read_rows, summary)
from .task_table import cameras, read, recheck_tasks, rows, write

ROOT = Path(__file__).resolve().parents[2]/"study/phase14"
EVIDENCE = ROOT/"evidence"
BANDS = ("lt05","mid","ge1","sensor","long","obstacle")
ARMS = (*REQUIRED, "C_H", "C_M90")
EXTRA = ("A_H_high", "world")


def hashfile(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_inventory(folder):
    listing = read(folder/"inventory.json")
    if listing["stage"] not in ("mesh","gaussian","complete"):
        raise ValueError("Unknown evidence stage")
    complete = listing["stage"] == "complete"
    expected = {"inputs","meshes","motion","frames","bands","gallery","controls","ranks",
                "attempts","pnp","distances"}
    if listing["stage"] != "mesh":
        expected.add("gaussians")
    if complete:
        expected.update(("costs","rescore"))
    required = {name+".csv" for name in expected} | ({"lineage.json"} if complete else set())
    if set(listing["rows"]) != expected or set(listing["tables"]) != required:
        raise ValueError("Incomplete table inventory")
    for key,digest in listing["tables"].items():
        if Path(key).name != key or hashfile(folder/key) != digest:
            raise ValueError(f"Invalid evidence: {key}")
    run = Path(listing["root"]).name
    for key,n in listing["rows"].items():
        data = rows(folder/(key+".csv"))
        if len(data) != n or any(row["run"] != run for row in data):
            raise ValueError(f"Incorrect run or row count in {key}")
    poses = read(ROOT/"lists/lock.json")
    if hashfile(ROOT/"protocol.md") != poses["protocol_sha256"]:
        raise ValueError("Protocol changed")
    for key,digest in poses["products"].items():
        if hashfile(ROOT/"lists"/key) != digest:
            raise ValueError(f"Frozen camera/assignment data changed: {key}")
    if listing["stage"] == "complete":
        seal = read(ROOT/"confirmation.json")
        lineage = read(folder/"lineage.json")
        if (seal["lists"] != poses["products"] or seal["protocol"] != poses["protocol_sha256"]
                or seal["arms"] != list(ARMS) or seal["labels_released_before_lock"]):
            raise ValueError("Second lock disagrees with data")
        if (lineage["root"] != listing["root"] or lineage["run"] != run or
                lineage["protocol"] != seal["protocol"]):
            raise ValueError("Inconsistent run provenance")
        costs = rows(folder/"costs.csv")
        if sorted(c["stage"] for c in costs) != sorted(lineage["stages"]):
            raise ValueError("Missing stage or duplicate cost")
        for record in costs:
            stage = lineage["stages"][record["stage"]]
            if (record["exit"] != "0" or record["attempt"] != stage["attempt"] or
                    record["source"] != stage["head"] or record["product"] != stage["product"]):
                raise ValueError("Unverified worker provenance")
        if lineage["root"] == seal["development_root"]:
            for key,digest in seal["parents"].items():
                if lineage["stages"][key]["product"] != digest:
                    raise ValueError(f"Changed development parent: {key}")
        for key,value in seal["code"].items():
            if hashfile(ROOT.parents[1]/key) != value:
                raise ValueError(f"Locked code changed: {key}")
    return listing


def verify_inputs(path, stage):
    groups = read(ROOT/"lists/groups.json")
    records = groupby(rows(path/"inputs.csv"),"group")
    if stage == "complete":
        groups.update(read(ROOT/"evidence/explore/groups.json"))
    if set(records) != set(groups):
        raise ValueError("Input group missing")
    seen = {}
    for key, expected in groups.items():
        if ([r["id"] for r in records[key]] != expected or len(expected) != 362 or
                len({r["site"] for r in records[key]}) != 362):
            raise ValueError("Build selection drift")
        for r in records[key]:
            sig = (r["rgb_sha256"],r["depth_sha256"])
            if seen.setdefault(r["id"],sig) != sig:
                raise ValueError("A shared frame changed")
    if len(seen) != 724 or len(set(groups["M90"]) & set(groups["H"])) != 272:
        raise ValueError("Invalid paired roster")
    low = {key:{s for s in ids if s.endswith("_h018")} for key,ids in groups.items()}
    if (not low["M36"] <= low["M90"] or ("G36" in low and len(low["G36"]) != 36) or
            any(len(low[k]) != n for k,n in [("M36",36),("M90",90),("H",0),("L",362),("M90_b",90)])):
        raise ValueError("Low membership drift")
    meshes = rows(path/"meshes.csv")
    expected = (*REQUIRED,"A_G36") if stage == "complete" else REQUIRED
    if sorted(m["asset"] for m in meshes) != sorted(expected):
        raise ValueError("Missing or duplicate mesh")
    inputs = {m["asset"]:m["input_sha256"] for m in meshes}
    for m in meshes:
        if (int(m["input_frames"]) != 362 or m["group"] != m["asset"][2:].removesuffix("_r")
                or inputs["A_"+m["group"]] != m["input_sha256"]):
            raise ValueError("Changed mesh inputs")
    if stage != "mesh":
        gs = rows(path/"gaussians.csv")
        if (sorted(item["asset"] for item in gs) != ["C_H","C_M90"] or
                any(row["input_sha256"] != inputs["A_"+row["asset"][2:]] or
                    (row["steps"],row["sh"],row["resolution"]) != ("50000","3","640x480") for row in gs)):
            raise ValueError("Incomplete Gaussian pair or mismatched inputs")
    for key in ("rig","physics","motion","trajectory","world","tsdf_voxel_m","tsdf_truncation_m","atlas_slots"):
        if len({m[key] for m in meshes}) != 1:
            raise ValueError(f"Uncontrolled {key}")
    replay = groupby(rows(path/"motion.csv"),"asset")
    if set(replay) != set(REQUIRED if stage == "mesh" else ARMS):
        raise ValueError("Incomplete motion replay")
    ids = [r["id"] for r in replay["A_H"]]
    for arm,requests in replay.items():
        if (len(set(ids)) != 9 or [r["id"] for r in requests] != ids
                or any(r["motion"] != meshes[0]["motion"] for r in requests)):
            raise ValueError(f"{arm} used a different route")
    return dict(budget=362,distinct_frames=len(seen),shared=len(set(groups["M90"]) & set(groups["H"])),
                second_overlap=len(low["M90"] & low["M90_b"]))


def validate_frames(views, bands, split, tags):
    roster = cameras(ROOT/"lists"/f"{split}.json")
    arms = groupby(views,"asset")
    if set(arms) != set(tags):
        raise ValueError("Unexpected scored asset or missing arm")
    zones = {}
    for item in bands:
        key = (item["asset"],item["id"])
        if item["band"] in zones.setdefault(key,{}):
            raise ValueError("Duplicate band")
        zones[key][item["band"]] = item
    if len(zones) != len(views):
        raise ValueError("Frame and band tables do not cover the same views")
    shared = {}
    for label, frames in arms.items():
        if [f["id"] for f in frames] != list(roster):
            raise ValueError("Missing or reordered frame")
        for row in frames:
            p = roster[row["id"]]
            if (row["segment"] != p["segment"] or row["height_cm"] != round(p["height_m"]*100)
                    or row["site"] != p["site"] or row["scene"] != "icl" or row["split"] != split):
                raise ValueError("Wrong pose or scene association")
            block = zones[label,row["id"]]
            if set(block) != set(BANDS):
                raise ValueError("Incomplete spatial attribution")
            signature = (row["reference"],row["target_sha256"],*[block[b]["reference"] for b in BANDS])
            if shared.setdefault(row["id"],signature) != signature:
                raise ValueError("Different target or regional denominator across representations")
            for item in block.values():
                if any(row[k] != item[k] for k in ("height_cm","site","segment","run","scene","split")):
                    raise ValueError("Band belongs to another pose")
            for key in TOTALS:
                if any(row[key] != sum(block[b][key] for b in section) for section in
                       (("lt05","mid","ge1"), ("lt05","sensor","long"))):
                    raise ValueError("Depth bins do not partition the primary denominator")
                if row[key] < block["obstacle"][key]:
                    raise ValueError("Obstacle is not a subset")
    return arms


def repeats(arms):
    checks = {}
    for tag in ("A_H","A_M90"):
        pairs = list(zip(arms[tag],arms[tag+"_r"],strict=True))
        checks[tag] = {k:sum(a[k] != b[k] for a,b in pairs) for k in ("z_sha256","rgb_sha256",*TOTALS)}
    return checks


def task_decision(results):
    evidence = {}
    for key, part in results.items():
        h,m,h2,m2 = (part[g]["all"] for g in ("A_H","A_M90","A_H_r","A_M90_r"))
        delta = m["top1"]-h["top1"]
        noise = max(abs(h["top1"]-h2["top1"]),abs(m["top1"]-m2["top1"]),abs(delta-m2["top1"]+h2["top1"]))
        segments = {s:v["top1"]-part["A_H"]["by_segment"][s]["top1"]
                    for s,v in part["A_M90"]["by_segment"].items()}
        changes = part["A_M90"]["delta"]
        galleries = changes["hits50"]["winning_gallery"]
        evidence[key] = dict(delta=delta,repeat_noise=noise,segments=segments,
            low=changes["hits45"]["net"],high=changes["hits55"]["net"],distinct_gainers=len(galleries),
            max_single_gains=max(galleries.values(),default=0),net_without_largest=delta-max(galleries.values(),default=0))
    return evidence


def physical_check(path):
    outcomes = []
    for split in ("dev","confirm","regression"):
        table = path/(split+"_paths.csv")
        summary = read(path/(split+"_summary.json"))
        items = rows(table)
        if (hashfile(table) != summary["table_sha256"] or len(items) != summary["path_count"]
                or summary["split"] != split or any(r["split"] != split for r in items)
                or {r["kind"] for r in items} != set(summary["metrics"])
                or len({r["id"] for r in items}) != len(items)):
            raise ValueError("Physical evidence drift")
        for kind,block in groupby(items,"kind").items():
            for radius in ("body","with_margin"):
                truth = "reference_"+radius
                counts = Counter(r[truth] for r in block)
                reported = summary["metrics"][kind][radius]["combined"]
                labels = {"PASS","BLOCKED","UNKNOWN"}
                if set(counts) - labels or any(counts[k] != reported["reference"][k] for k in labels):
                    raise ValueError("Physical reference denominator changed")
                for arm in ("H","M90"):
                    key = arm+"_combined_"+radius
                    for r in block:
                        pair = {r[arm+"_"+k+"_"+radius] for k in ("grid","loaded_collision")}
                        expected = "BLOCKED" if "BLOCKED" in pair else ("PASS" if pair == {"PASS"} else "UNKNOWN")
                        if pair - labels or r[key] != expected:
                            raise ValueError("Physical conjunction failed")
                    misses = [r["id"] for r in block if r[truth] == "BLOCKED" and r[key] == "PASS"]
                    stops = [r["id"] for r in block if r[truth] == "PASS" and r[key] == "BLOCKED"]
                    unknown = sum(r[key] == "UNKNOWN" for r in block)
                    for field,num,n in (("false_pass",len(misses),counts["BLOCKED"]),
                                        ("false_blocked",len(stops),counts["PASS"]),
                                        ("unknown_all",unknown,len(block))):
                        check = reported["arms"][arm][field]
                        if (num,n) != (check["numerator"],check["denominator"]):
                            raise ValueError("Physical outcome differs from table")
                    outcomes.append(dict(split=split,kind=kind,radius=radius,arm=arm,n=len(block),
                        clear=counts["PASS"],obstructed=counts["BLOCKED"],unlabelled=counts["UNKNOWN"],
                        false_pass=len(misses),false_block=len(stops),unknown=unknown,
                        newly_allowed_errors=" ".join(r["id"] for r in block
                            if arm=="M90" and r["id"] in misses and r["H_combined_"+radius] != "PASS"),
                        false_pass_ids=" ".join(misses),false_block_ids=" ".join(stops)))
    return outcomes


def calculate(folder, with_physics=True):
    meta = verify_inventory(folder)
    stage = meta["stage"]
    full = stage=="complete"
    if full and with_physics and meta["root"] != read(ROOT/"confirmation.json")["development_root"]:
        raise ValueError("Use --visual-only for an independent run and compare its physical replay separately")
    labels = ARMS if stage != "mesh" else REQUIRED
    by_split = groupby(read_rows(folder/"frames.csv"),"split")
    bands = groupby(read_rows(folder/"bands.csv"),"split")
    expected = {"dev","confirm","explore"} if full else {"dev"}
    if set(by_split) != expected or set(bands) != expected:
        raise ValueError("Missing or unexpected split")
    result = dict(data=verify_inputs(folder,stage), quality={}, repeats={}, tasks={})
    for split,items in by_split.items():
        tags = ("A_M36","A_G36") if split == "explore" else labels
        arms = validate_frames(items,bands[split],split,tags)
        if split == "explore":
            result["explore"] = dict(
                by_arm={tag:summary(block) for tag,block in arms.items()},
                paired=paired(arms["A_M36"],arms["A_G36"]))
            continue
        result["quality"][split] = assess(items,labels)
        result["repeats"][split] = repeats(arms)
        result["tasks"][split] = recheck_tasks(folder,ROOT/"lists",split,(*labels,*EXTRA))
    result["task_change"] = task_decision(result["tasks"])
    if full:
        qa = result["quality"]
        result["quality_checks"] = acceptance(qa["dev"],qa["confirm"])
        results = groupby(read_rows(folder/"rescore.csv"),"asset")
        if set(results) != {"A_H","A_M90","C_H","C_M90"}:
            raise ValueError("Independent re-opening missing")
        again = {}
        saved = groupby(by_split["confirm"],"asset")
        for tag,items in results.items():
            scores = paired(saved[tag],items)
            again[tag] = dict(n=scores["n"],score_delta=scores["effect"]["q20"],
                max_q20=max(abs(a["q20"]-b["q20"]) for a,b in zip(saved[tag],items) if b["reference"]),
                **{k:sum(r[k]=="True" for r in items)
                   for k in ("identical","rgb_identical","z_identical")})
            if tag.startswith("C_"):
                again[tag]["alpha_identical"] = sum(r["alpha_identical"]=="True" for r in items)
        result["independent_reload"] = again
        if with_physics:
            result["paths"] = physical_check(EVIDENCE/"physical")
    return result


def derive(folder, out, result):
    out.mkdir(parents=True,exist_ok=False)
    data = read_rows(folder/"frames.csv")
    quality, segments, regional, tasks, changes = [],[],[],[],[]
    for split,group in groupby(data,"split").items():
        by_tag = groupby(group,"asset")
        for tag,items in by_tag.items():
            anchor = "A_M36" if split=="explore" else tag[:2]+"H"
            for height,part in groupby(items,"height_cm").items():
                key = dict(split=split,asset=tag,height_cm=height,anchor=anchor)
                base = [r for r in by_tag[anchor] if r["height_cm"] == height]
                quality.append(dict(**key,**summary(part),delta_q20=paired(base,part)["effect"]["q20"]))
                for segment,points in groupby(part,"segment").items():
                    b = [r for r in base if r["segment"]==segment]
                    segments.append(dict(**key,segment=segment,**summary(points),delta_q20=paired(b,points)["effect"]["q20"]))
    for split,group in groupby(read_rows(folder/"bands.csv"),"split").items():
        for tag,items in groupby(group,"asset").items():
            for height,part in groupby(items,"height_cm").items():
                for band,region in groupby(part,"band").items():
                    regional.append(dict(split=split,asset=tag,height_cm=height,band=band,**summary(region)))
    for split,groups in result["tasks"].items():
        for tag,metrics in groups.items():
            for key in ("all","matchable","available_matchable"):
                tasks.append(dict(split=split,asset=tag,subset=key,**metrics[key]))
            for seg,part in metrics["by_segment"].items():
                tasks.append(dict(split=split,asset=tag,subset=seg,**part))
            if "common" in metrics:
                for key in ("common","common_matchable"):
                    for name,item in zip(("base","arm"),metrics[key]):
                        tasks.append(dict(split=split,asset=tag,subset=key+"_"+name,**item))
                for k,entry in metrics["delta"].items():
                    changes.append(dict(split=split,asset=tag,gate=k,net=entry["net"],
                                    gains=" ".join(entry["gains"]),losses=" ".join(entry["losses"])))
    for key,items in (("heights",quality),("segments",segments),("zones",regional),("tasks",tasks),
                      ("changes",changes),("safety",result.get("paths"))):
        if items:
            write(out/(key+".csv"),items)
    if "quality_checks" in result:
        from .expenses import costs
        costs(folder,out)
    (out/"recount.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def lesson(folder):
    key = "dev0_00_h018"
    data = [row for row in read_rows(folder/"frames.csv") if row["id"]==key]
    rank = {r["asset"]:r for r in rows(folder/"ranks.csv") if r["id"]==key}
    pnp = {r["asset"]:r for r in rows(folder/"pnp.csv") if r["id"]==key}
    for name in ("A_H","A_M90"):
        row, = [r for r in data if r["asset"]==name]
        print(f"{key} {name}  Q20 = ({row['paired']:,} - {row['excess']:,}) / {row['reference']:,}"
              f" = {row['q20']:.2%}  missing={row['missing']:,}  top1={rank[name]['top1']}"
              f"  PnP={pnp[name]['status']}  max_matches={pnp[name]['max_matches']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables",type=Path,default=EVIDENCE/"tables")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--lesson",action="store_true")
    parser.add_argument("--visual-only",action="store_true")
    args = parser.parse_args()
    if args.lesson:
        verify_inventory(args.tables)
        lesson(args.tables)
        return
    result = calculate(args.tables,not args.visual_only)
    for key in ("dev","confirm"):
        if key not in result["quality"]:
            continue
        q = result["quality"][key]
        print(f"{key:7}  A@18cm  Q20 H {q['H']:.4%}  M90 {q['M90']:.4%}  delta {100*q['effect']:+.4f} pp"
              f"  repeat {100*q['repeat_noise']:.4f} pp  alternate {100*q['alternate_effect']:+.4f} pp")
        task = result["tasks"][key]
        for tag in ("A_H","A_M90","C_H","C_M90"):
            if tag not in task:
                continue
            block, t = q["arms"][tag]["18"],task[tag]["all"]
            print(f"  {tag:5}  pooled Q20 {block['good']:,}/{block['reference']:,} = {block['pixel_q20']:.4%}"
                  f"  segment-mean Q20 {block['q20']:.4%}"
                  f"  Top1 {t['top1']}/{t['n']}  Top5 {t['top5']}/{t['n']}")
    if "quality_checks" in result:
        print("A visual quality gate", "PASS" if all(result["quality_checks"].values()) else "REVIEW")
        if "paths" in result:
            misses = {radius:sorted(f"{r['split']}/{p}" for r in result["paths"] if r["radius"]==radius
                                     for p in r["newly_allowed_errors"].split()) for radius in ("with_margin","body")}
            print("No-new-static-false-pass gate", "FAIL" if any(misses.values()) else "PASS",
                  "| added false passes",misses)
        else:
            print("Static false-pass gate NOT CHECKED")
        print("Independent rescore ΔQ20", {k:v["score_delta"] for k,v in result["independent_reload"].items()})
    if args.out:
        derive(args.tables,args.out,result)
    print("Evidence integrity checks PASS")


if __name__ == "__main__":
    main()
