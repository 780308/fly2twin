"""Recalculate Phase XV outcomes and selections from the exported audit tables."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_bytes())


def table(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        yield from csv.DictReader(stream)


def key(row, columns):
    return tuple(row[column] for column in columns.split())


def camera_rows(directory, name):
    return {r["id"]: r for r in read(directory / (name + ".json"))["frames"]}


def shift(a, b):
    return math.dist([row[3] for row in a[:3]], [row[3] for row in b[:3]])


def angle(a, b):
    # Use trace and skew components of R_a^T R_b, for conditioning near zero.
    relative = [[sum(a[k][i]*b[k][j] for k in range(3))
                 for j in range(3)] for i in range(3)]
    sine = math.hypot(relative[2][1]-relative[1][2], relative[0][2]-relative[2][0],
                      relative[1][0]-relative[0][1]) / 2
    cosine = (sum(relative[i][i] for i in range(3))-1)/2
    return math.degrees(math.atan2(sine, cosine))


def classify(estimate, truth):
    if not estimate:
        return "NO_POSE", False, False
    translation = shift(estimate, truth)
    rotation = angle(estimate, truth)
    return ("CORRECT" if translation <= .5 and rotation <= 30 else "WRONG",
            translation <= .05 and rotation <= 5, translation > 1 or rotation > 60)


def audit(archive):
    study = archive / "study/phase15"
    tables = study / "evidence/tables"
    setups = {("icl", s): archive / "study/phase14/lists" for s in ("dev", "confirm")}
    setups["room", "confirm"] = study / "room/lists"
    cameras = {k: camera_rows(d, k[1]+"_low") for k, d in setups.items()}
    galleries = {k: camera_rows(d, "gallery_low") for k, d in setups.items()}
    rank = {key(r, "scene run split asset id"): r["ranking"].split()
            for r in table(tables / "ranks.csv.gz")}
    candidates = defaultdict(dict)
    for row in table(tables / "attempts.csv.gz"):
        scene, run, split, tag, mode, q = group = key(row, "scene run split tag mode id")
        truth = cameras[scene, split][q]["c2w"]
        j = int(row["rank"])
        assert 1 <= j <= 5 and j not in candidates[group]
        estimate = json.loads(row["estimate_c2w"]) if row["estimate_c2w"] else None
        state, strict, severe = classify(estimate, truth)
        assert (row["state"], int(row["strict"]), int(row["severe"])) == (state, strict, severe)
        assert (row["status"]=="SOLVED") == bool(estimate)
        gallery = galleries[scene, split][row["g"]]["c2w"]
        assert int(row["eligible"]) == (shift(gallery, truth) <= .5 and angle(gallery, truth) <= 30)
        assert int(row["matches"]) >= int(row["depth"])
        unknown = sum(int(row[k]) for k in ("border","missing","edge","outside","occluded","conflict"))
        assert int(row["matches"]) == int(row["judged"]) + unknown
        candidates[group][j] = row
    selections = {}; sufficiency = {}; failures = Counter(); refgroup = defaultdict(set)
    row_count = 0
    for r in table(tables / "queries.csv.gz"):
        scene, run, split, tag, mode, q = group = key(r, "scene run split tag mode id")
        attempts = candidates.pop(group)
        assert set(attempts)==set(range(1,6))
        parent_run, arm = run, r["ordering"]
        if arm=="fixed":
            if scene=="room":
                parent_run = "formal_001"
            else:
                parent_run = "replay_001"
            arm="M90"
        ordered = rank[scene,parent_run,split,arm,q][:5]
        assert ordered == [attempts[j]["g"] for j in range(1,6)]
        answers = [a for a in attempts.values() if a["status"]=="SOLVED"]
        winner = min(answers,key=lambda a:(-int(a["inliers"]),float(a["median_px"]),int(a["rank"])),default=None)
        expected = json.loads(winner["estimate_c2w"]) if winner else None
        assert int(r["rank"]) == (int(winner["rank"]) if winner else 0)
        assert (json.loads(r["estimate"]) if r["estimate"] else None) == expected
        state, strict, severe = classify(expected,cameras[scene,split][q]["c2w"])
        assert (state,strict,severe) == (r["state"],bool(int(r["strict"])),bool(int(r["severe"])))
        enough = any(int(a["correct"])>=12 and int(a["q_cells"])>=4 for a in attempts.values())
        assert enough == bool(int(r["enough"])) and q not in refgroup[group[:-1]]
        refgroup[group[:-1]].add(q)
        selections[group] = state
        sufficiency[group] = enough
        failures[state] += 1
        row_count += 1
    assert not candidates
    assert all(n==set(cameras[scene,split]) for (scene,run,split,tag,mode),n in refgroup.items())
    assert all(Counter(q.split("_")[0] for q in n)=={s+str(i):10 for i in range(4)}
               for (_,_,s,_,_),n in refgroup.items())
    print("Full export",len(refgroup),"40-query conditions;",row_count,"queries;",row_count*5,
          "ranked attempts; status counts",dict(failures))

    def sample(scene,run,split,tag):
        k=(scene,run,split,tag,"native")
        return {q: selections[(*k,q)] for q in refgroup[k]}

    diagnostic = ["Wfix_SIFT","M90_SIFT","Wfix_X","M90_X"]
    responses={}
    for scene,run,split,tags in [
            ("icl","replay_001","dev",diagnostic),("icl","replay_001","confirm",diagnostic),
            ("room","formal_001","confirm",diagnostic),("room","repeat_001","confirm",diagnostic[2:])]:
        rows = [sample(scene, run, split, tag) for tag in tags]
        counts = [Counter(r.values()) for r in rows]
        responses[scene,run,split]=[c["CORRECT"] for c in counts]
        print(scene,run,split,"(correct,wrong,no pose)",[(c["CORRECT"],c["WRONG"],c["NO_POSE"]) for c in counts])

    def members(group, subset):
        names = refgroup[group]
        if subset == "all":
            return names
        remove = subset.startswith("drop_")
        prefix = subset.removeprefix("drop_")+"_"
        return {q for q in names if q.startswith(prefix) != remove}

    families = defaultdict(set)
    paired_rows = 0
    for r in table(tables/"effects.csv"):
        scene, run, split, left, lm, right, rm = family = key(
            r, "scene run split left left_mode right right_mode")
        rr, tag = right.split("/") if "/" in right else (run,right)
        lhs = (scene,run,split,left,lm)
        rhs = (scene,rr,split,tag,rm)
        vals = members(lhs,r["subset"])
        assert vals == members(rhs,r["subset"]) and len(vals)==int(r["n"])
        a = {q for q in vals if selections[(*lhs,q)]=="CORRECT"}
        b = {q for q in vals if selections[(*rhs,q)]=="CORRECT"}
        assert a-b == set(r["gained"].split()) and b-a == set(r["lost"].split())
        assert len(a)-len(b)==int(r["delta"])
        assert math.isclose((len(a)-len(b))*100/len(vals),float(r["pp"]),abs_tol=1e-10)
        assert r["subset"] not in families[family]
        families[family].add(r["subset"])
        paired_rows += 1
    assert all(len(v)==9 for v in families.values())
    interactions = list(table(tables/"interactions.csv"))
    for row in interactions:
        base = key(row,"scene run split")
        interaction_members = members(base+(diagnostic[0],"native"),row["subset"])
        counts = [sum(selections[base+(tag,"native",q)]=="CORRECT" for q in interaction_members)
                  for tag in diagnostic]
        assert counts[3]-counts[1]-counts[2]+counts[0]==int(row["delta"])
    print("Paired comparisons",len(families),"families, nine subsets each;",
          paired_rows,"paired rows and",len(interactions),"interaction rows")

    primary=read(study/"evidence/locks/primary.json")["selected"]
    def dev(tag):
        return sample("icl","replay_001","dev",tag)
    cx,cs=[Counter(dev(tag).values()) for tag in ("M90_X","M90_SIFT")]
    assert primary == ("X" if cx["CORRECT"]>cs["CORRECT"] and cx["WRONG"]<=cs["WRONG"] else "SIFT")
    btags = ["M36","G36","T36","R36_13","R36_37","R36_73"]
    acq={a:sample("icl","acquisition_001","dev",a+"_"+primary) for a in btags}
    cc={a:Counter(v.values()) for a,v in acq.items()}
    g,t=acq["G36"],acq["T36"]
    recovered = [q for q in dev("Wfix_"+primary) if dev("Wfix_"+primary)[q]=="CORRECT"
                 and dev("M90_"+primary)[q]!="CORRECT"]
    delta_by_segment=[]
    for i in range(4):
        def enough(arm):
            return sum(sufficiency[("icl","acquisition_001","dev",arm+"_"+primary,"native",q)]
                       for q in g if q.startswith("dev"+str(i)+"_"))
        delta_by_segment.append(enough("T36")-enough("G36"))
    first=cc["T36"]["CORRECT"]>cc["G36"]["CORRECT"] and cc["T36"]["WRONG"]<=cc["G36"]["WRONG"]
    second=len({q.split("_")[0] for q in recovered})>=2 and sum(x>0 for x in delta_by_segment)>=2
    assert [first,second]==read(study/"evidence/locks/confirmation.json")["gates"]==[False,False]
    print("Acquisition own ranking (correct,wrong)",{k:(c["CORRECT"],c["WRONG"]) for k,c in cc.items()},
          "W-exclusive",recovered,"sufficient gain by segment",delta_by_segment)

    x,y=responses["room","formal_001","confirm"][-2:]
    u,v=responses["room","repeat_001","confirm"]
    delta=x-y;noise=max(abs(x-u),abs(y-v),abs(delta-(u-v)))
    per=[]
    for i in range(4):
        es=[sample("room","formal_001","confirm",tag) for tag in diagnostic[2:]]
        per.append(sum((es[0][q]=="CORRECT")-(es[1][q]=="CORRECT")
                       for q in es[0] if q.startswith("confirm"+str(i)+"_")))
    print("Room E3-E4 points",2.5*delta,"repeat",2.5*(u-v),"repeat envelope",2.5*noise,"segments",per)

    group_dir=study/"evidence/selection/icl"
    choices=read(group_dir/"groups.json")
    scout={r["id"] for r in read(tables/"selector_input.json")["scouts"]}
    order=read(group_dir/"acquisition_order.json")
    low={}
    for arm,ids in choices.items():
        assert len(set(x[:4] for x in ids))==len(ids)==362 and set(order[arm])==set(ids)
        assert scout==set(order[arm][:72]) and all(x.endswith("_h140") for x in scout)
        low[arm]={x for x in ids if x.endswith("_h018")}
        assert len(low[arm])==36 and len(set(ids)-low[arm]-scout)==254
    print("Acquisition groups",len(choices),"budget 72+254+36; G/T changed",len(low["T36"]-low["G36"]))
    qr=cameras["room","confirm"];gr=galleries["room","confirm"];br=camera_rows(study/"room/lists","build")
    distances=[min(math.dist([r["c2w"][0][3],r["c2w"][1][3]], [v["c2w"][0][3],v["c2w"][1][3]])
                   for v in br.values()) for r in qr.values()]
    elig=[sum(shift(r["c2w"],p["c2w"])<=.5 and angle(r["c2w"],p["c2w"])<=30 for p in gr.values())
          for r in qr.values()]
    print("Room nearest build optical XY min median max",min(distances),median(distances),max(distances),
          "eligible gallery histogram",dict(Counter(elig)))

    b={r["run"]:r for r in table(tables/"builds.csv") if r["scene"]=="room" and r["asset"]=="M90"}
    assert set(b)=={"build_001","rebuild_001"}
    for prop in ("input_manifest","mesh","atlas","layout"):
        assert b["build_001"][prop]==b["rebuild_001"][prop]
    print("Original and rebuilt M90", {f:b["build_001"][f] for f in ("input_manifest","mesh","atlas","layout")})
    return row_count


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    audit(parser.parse_args().archive)
