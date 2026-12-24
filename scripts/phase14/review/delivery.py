"""Independent release checks on images, task ranks, negative controls, budget and the learning example."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime, timezone
import json
from math import comb
from pathlib import Path
import re
import shlex
import sys
from time import monotonic

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from scripts.phase14.review.main_table import rows,ARMS,REPO
from scripts.phase14.review.gaussian import sha,read


def group(records,*fields):
    answer=defaultdict(list)
    for r in records: answer[tuple(r[f] for f in fields)].append(r)
    return answer


def pose_errors(a,b):
    return np.linalg.norm(a[:3,3]-b[:3,3]),np.rad2deg(Rotation.from_matrix(a[:3,:3].T@b[:3,:3]).magnitude())


def tasks(folder,run):
    controls=group(rows(folder/"controls.csv"),"split","asset")
    pnp=group(rows(folder/"pnp.csv"),"split","asset")
    attempts=group(rows(folder/"attempts.csv"),"split","asset","id")
    ranks=group(rows(folder/"ranks.csv"),"split","asset")
    gallery_tables=group(rows(folder/"gallery.csv"),"split","asset")
    perm=np.random.default_rng(13).permutation(96)
    result=defaultdict(dict);pointwise={}
    for (split,tag),ranking in ranks.items():
        qtab=read(run/f"lists/{split}_low.json")["frames"]
        gtab=read(run/f"lists/gallery_{'high' if tag=='A_H_high' else 'low'}.json")["frames"]
        qposes={r["id"]:np.array(r["c2w"]) for r in qtab}
        gcams={r["id"]:np.array(r["c2w"]) for r in gtab}
        ids=list(gcams);index={key:i for i,key in enumerate(ids)}
        eligible_count=[];data=[]
        cat=run/f"local/{split}/{tag}/results"
        unseal=read(cat/"unseal.json")
        cols={r["id"] for r in gallery_tables[split,tag] if r["status"]=="PASS"}
        with np.load(cat/"ranking_opaque.npz") as arr:
            gs,qs=[unseal["slot_ids"][k] for k in ("gallery","query")]
            recomposed={key:[gs[j] for j in vec] for key,vec in zip(qs,arr["ranks"],strict=True)}
            self_hits,self_n=arr["self_query"].tolist()
        for r in ranking:
            key=r["id"];ranking_ids=r["ranking"].split()
            candidates=[index[k] for k in ranking_ids]
            assert ranking_ids==recomposed[key] and set(ranking_ids)==cols
            dist,angle=np.array([pose_errors(qposes[key],g) for g in gcams.values()]).T
            sel=(dist<=.5)&(angle<=30.)
            top={f"t{m}":bool(((dist[candidates[:1]]<=m)&(angle[candidates[:1]]<=30.)).any()) for m in (.45,.50,.55)}
            true_ids=set(np.flatnonzero(sel))
            full=dict(top1=int(top["t0.5"]),top5=int(bool(true_ids.intersection(candidates[:5]))),
                      random1=int(bool(true_ids.intersection(perm[candidates[:1]]))),
                      random5=int(bool(true_ids.intersection(perm[candidates[:5]]))),
                      top1_45=int(top["t0.45"]),top1_55=int(top["t0.55"]),eligible=int(sel.sum()),
                      available=sum(bool(sel[ix]) for ix in candidates))
            assert full=={k:int(r[k]) for k in full}
            assert r["best"]==ranking_ids[0]
            assert abs(float(r["t_m"])-dist[candidates[0]])<1e-8 and abs(float(r["r_deg"])-angle[candidates[0]])<2e-6
            data.append(dict(id=key,segment=r["segment"],t=dist[candidates[0]],deg=angle[candidates[0]],**full))
            eligible_count.append(int(sel.sum()))
        entry,=controls[split,tag]
        assert (int(entry["self_hits"]),int(entry["self_n"]))==(self_hits,self_n)==(len(cols),len(cols))
        assert int(entry["random_hits"])==sum(r["random1"] for r in data) and int(entry["random_hits5"])==sum(r["random5"] for r in data)
        assert abs(sum(eligible_count)/96.-float(entry["expected_hits"]))<1e-10
        assert abs(sum(1-comb(96-k,5)/comb(96,5) for k in eligible_count)-float(entry["expected_hits5"]))<1e-10
        label=dict(n=len(data),matchable=sum(v>0 for v in eligible_count),self_query=[self_hits,self_n],
                   top1=sum(r["top1"] for r in data),top5=sum(r["top5"] for r in data),
                   sensitivity=[sum(r[k] for r in data) for k in ("top1_45","top1","top1_55")],
                   shuffled_top1_top5=[sum(r["random1"] for r in data),sum(r["random5"] for r in data)],
                   top1_translation_p50_p90=np.percentile([r["t"] for r in data],[50,90]).tolist(),
                   top1_rotation_p50_p90=np.percentile([r["deg"] for r in data],[50,90]).tolist())
        solved={}
        hits=set()
        for r in pnp.get((split,tag),[]):
            key=r["id"]
            choices=attempts[split,tag,key]
            assert [a["gallery"] for a in choices]==recomposed[key][:5]
            success=[a for a in choices if a["status"]=="SOLVED"]
            pick=min(success,key=lambda a:(-int(a["inliers"]),float(a["median_px"]),int(a["rank"])),default=None)
            assert r["selected"]==(pick["gallery"] if pick else "")
            if pick:
                pose=np.array(json.loads(r["estimated_c2w"]))
                t,a=pose_errors(qposes[key],pose)
                assert abs(t-float(r["t_m"]))<1e-8 and abs(a-float(r["r_deg"]))<2e-6
                assert int(r["hit"])==int(t<=.5 and a<=30.)
                if int(r["hit"]): hits.add(key)
                solved[key]=[float(t),float(a)]
            else: assert r["status"]!="SOLVED" and int(r["hit"])==0
        if (split,tag) in pnp: label["local"]=dict(solved=len(solved),hits=len(hits),total=len(pnp[split,tag]))
        result[split][tag]=label;pointwise[split,tag]=(solved,hits,data)
    for split in result:
        h,m=pointwise[split,"A_H"],pointwise[split,"A_M90"]
        common=sorted(h[0].keys()&m[0].keys())
        result[split]["H_M90_both_local_solutions"]=dict(ids=common,n=len(common),hits=[len(set(common)&a[1]) for a in (h,m)])
    return result


def replicas(folder,run):
    info={}
    for row in rows(folder/"rescore.csv"):
        tag,key=row["asset"],row["id"]
        found=info.setdefault(tag,Counter())
        for name,suffix in (("rgb","png"),("z","npy"),("alpha","npy")):
            if name=="alpha" and tag.startswith("A_"):continue
            rel=f"confirm/{tag}/confirm/{name}/{key}.{suffix}"
            initial=run/"observe"/rel
            again=run/"reload"/rel
            assert row[f"{name}_identical"]=="True" and sha(initial)==sha(again)
            found[name]+=1
    for tag,checks in info.items():
        for v in checks.values(): assert v==160
        a,b=[(run/f"{d}/confirm/{tag}/frames.csv").read_bytes() for d in ("score","rescore")]
        assert a==b
    builds={}
    for arm in ("H","M90"):
        first=run/f"build/{arm}"
        second=run/f"build/{arm}_r"
        independent=[read(run/f"_state/build/{g}.json") for g in (arm,arm+"_r")]
        assert independent[0]["wrapper_pid"]!=independent[1]["wrapper_pid"] and independent[0]["log"]!=independent[1]["log"]
        assert independent[0]["parents"]==independent[1]["parents"]
        equal={}
        for field in ("survey/registered_rgbd_tsdf.ply","survey/contributions.csv","layout/rgb.png","layout/layout.npz","sources.csv"):
            equal[field]=sha(first/field)==sha(second/field)
        builds[arm]=dict(inputs=independent[0]["parents"],workers=[x["wrapper_pid"] for x in independent],equals=equal)
    return dict(inputs_to_independent_rebuilds=builds,checked_rerender_files=info)


def selection(folder,run):
    assignments=read(run/"lists/groups.json")|read(run/"guide/groups.json")
    delivered=group(rows(folder/"inputs.csv"),"group")
    signatures={}
    for g,ids in assignments.items():
        observed=delivered[g,]
        assert [r["id"] for r in observed]==ids and len(set(ids))==362
        manifest=read(run/f"inputs/{g}/manifest.json")
        for r,real in zip(observed,manifest["frames"],strict=True):
            assert all(r[k+"_sha256"]==real["sha256"][k] for k in ("rgb","depth"))
            sig=tuple(r[k+"_sha256"] for k in ("rgb","depth"))
            assert sig==signatures.setdefault(r["id"],sig)
    return dict(groups=len(assignments),positions_each=362,unique_height_pairs=len(signatures),
                low_counts={g:sum(k.endswith("h018") for k in a) for g,a in assignments.items()})


def lesson(study,folder):
    contents=(study/"LEARN.md").read_text()
    refs={}
    for location in re.findall(r'\]\(([^)]+)\)',contents):
        path,_,mark=location.partition("#L")
        f=(study/path).resolve(strict=True)
        refs[location]=f.read_text().splitlines()[int(mark)-1].strip() if mark else sha(f)
        if mark:assert refs[location].startswith("def ")
    f=group(rows(folder/"frames.csv"),"split","asset","id")
    g={a:f["dev",a,"dev0_00_h018"][0] for a in ("A_H","A_M90")}
    assert tuple(int(g["A_H"][k]) for k in ("reference","paired","missing","excess","good"))==(307200,36540,270660,28152,8388)
    assert int(g["A_M90"]["good"])==303404
    high=f["dev","A_H","dev0_00_h140"][0]
    assert round(int(high["good"])/int(high["reference"])*100,2)==99.28
    witness=read(study/"evidence/mechanism/sites.json")["observations"]["dev0_00_h018"]
    support=group(rows(study/"evidence/mechanism/support.csv"),"asset","id")
    hs,ms=[support[a,"dev0_00_h018"][0] for a in ("A_H","A_M90")]
    assert [int(hs[k]) for k in ("points","behind_only","multi")]==[4800,4589,80]
    assert int(ms["multi"])==int(ms["multi_and_near"])==4776
    assert witness["inputs"]["H"]["votes"]["outside_fov"]==360 and witness["inputs"]["H"]["votes"]["occluded"]==2
    assert witness["inputs"]["M90"]["votes"]["supported_low"]==15 and round(witness["reference_z_m"],3)==.695
    figures={}
    for path in sorted((study/"figures").glob("*.png")):
        with Image.open(path) as im: im.verify()
        figures[path.name]=sha(path)
    assert len(figures)==3
    return dict(file_sha256=sha(study/"LEARN.md"),chinese_characters=len(re.findall(r"[\u4e00-\u9fff]",contents)),
                link_targets=refs,lesson_id=witness["id"],figures_sha256=figures)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("out",type=Path);opts=parser.parse_args()
    root=REPO.parent/"fly2twin_work/phase14_robot_view/icl"
    study=REPO/"study/phase14";folder=study/"evidence/tables";run=root/"main_001"
    start=monotonic()
    files=[p for p in folder.iterdir() if p.is_file()]
    assert all(sha(p)==sha(root/"tables_002"/p.name) for p in files)
    result=dict(status="PASS",identical_portable_files=len(files),tasks=tasks(folder,run),replicas=replicas(folder,run),
                input_groups=selection(folder,run),lesson=lesson(study,folder),cpu_seconds_wall=monotonic()-start,
                checked_utc=datetime.now(timezone.utc).isoformat(),python=sys.version.split()[0],reviewer_sha256=sha(Path(__file__)),
                command=shlex.join([sys.executable,"-B","-m","scripts.phase14.review.delivery",str(opts.out)]),cwd=str(REPO))
    opts.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["tasks"]["confirm"]["H_M90_both_local_solutions"],result["lesson"]["chinese_characters"])


if __name__=="__main__": main()
