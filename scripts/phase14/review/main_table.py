"""Independently compare portable frame rows with originals; check repeats and segment-weighted endpoints."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
from statistics import mean
import sys

ARMS=("A_H","A_M90","A_M36","A_L","A_H_r","A_M90_r","A_M90_b","C_H","C_M90")
REPO=Path(__file__).resolve().parents[3]


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def endpoint(tables,run):
    port=defaultdict(dict)
    for row in rows(tables/"frames.csv"):
        if row["split"] not in ("dev","confirm"): continue
        group=port[row["split"],row["asset"]]
        assert row["id"] not in group
        group[row["id"]]=row
    assert len(port)==18
    results={}
    for split in ("dev","confirm"):
        baseline=port[split,"A_H"]
        metrics={}
        for arm in ARMS:
            data=port[split,arm]
            source=rows(run/f"score/{split}/{arm}/frames.csv")
            assert len(data)==len(source)==160 and data.keys()==baseline.keys()
            segs=defaultdict(lambda: defaultdict(list));sums=defaultdict(lambda: [0,0,0])
            for original in source:
                key=original["id"]
                r=data[key];height=r["height_cm"];segment=r["segment"]
                n=int(r["reference"])
                assert r["target_sha256"]==baseline[key]["target_sha256"] and n==int(baseline[key]["reference"])
                assert all(r[k]==v for k,v in original.items())
                assert n==int(r["missing"])+int(r["excess"])+int(r["good"]) and n>0
                segs[height][segment].append((int(r["good"])/n,int(r["paired"])/n))
                sums[height][0]+=int(r["good"]);sums[height][1]+=int(r["paired"]);sums[height][2]+=n
            curve={}
            for height,segments in segs.items():
                assert len(segments)==4 and all(len(v)==10 for v in segments.values())
                per={name:mean(t[0] for t in matches) for name,matches in segments.items()}
                c=mean(mean(t[1] for t in matches) for matches in segments.values())
                curve[height]=dict(q20=mean(per.values()),coverage=c,by_segment_q20=per,
                                   pooled_q20=sums[height][0]/sums[height][2],pooled_coverage=sums[height][1]/sums[height][2])
            metrics[arm]=curve

        def delta(a,b,h="18"):
            return metrics[a][h]["q20"]-metrics[b][h]["q20"]

        primary=delta("A_M90","A_H")
        repeat=delta("A_M90_r","A_H_r")
        noise=max(abs(delta("A_M90","A_M90_r")),abs(delta("A_H","A_H_r")),abs(primary-repeat))
        both=defaultdict(list)
        for k,r in port[split,"A_H"].items():
            s=port[split,"A_M90"][k]
            if r["height_cm"]=="18": both[r["segment"]].append((int(s["good"])-int(r["good"]))/int(r["reference"]))
        segment={name:mean(values) for name,values in both.items()}
        assert abs(mean(segment.values())-primary)<1e-12
        results[split]=dict(arms=metrics,low_effect=primary,high_effect=delta("A_M90","A_H","140"),low_by_segment=segment,
                            low_input_repeat_effect=repeat,low_input_repeat_noise=noise,alternate=delta("A_M90_b","A_H"),
                            C_effect=delta("C_M90","C_H"),C_high_effect=delta("C_M90","C_H","140"))
    c=results["confirm"]
    results["visual_low_gate"]=all([c["low_effect"]>=.05,c["low_effect"]>c["low_input_repeat_noise"],results["dev"]["low_effect"]>0,
                                   c["alternate"]>0,sum(v>0 for v in c["low_by_segment"].values())>2])
    results["high_retention_gate"]=c["high_effect"]>=-.05
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tables",type=Path);p.add_argument("run",type=Path);p.add_argument("out",type=Path);args=p.parse_args()
    report=endpoint(args.tables,args.run)
    costs=rows(args.tables/"costs.csv")
    for r in costs:
        state=json.loads((args.run/f"_state/{r['stage']}.json").read_text())
        for name in ("seconds","peak_rss_kib","worker_cpu_s"):
            assert float(r[name])==float(state[name])
    report.update(status="PASS",checked_utc=datetime.now(timezone.utc).isoformat(),costs_checked=len(costs),frames_sha256=sha(args.tables/"frames.csv"),
                  cwd=str(REPO),reviewer_sha256=sha(Path(__file__)),command=shlex.join([sys.executable,"-B","-m","scripts.phase14.review.main_table",
                                                                                     str(args.tables),str(args.run),str(args.out)]))
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report["confirm"]["low_effect"],report["confirm"]["high_effect"],report["confirm"]["low_input_repeat_noise"],report["confirm"]["C_effect"])


if __name__=="__main__": main()
