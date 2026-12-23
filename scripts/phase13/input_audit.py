"""Recompute raw RGB/depth set intersections from kernel return paths and frozen rosters."""
import argparse
from collections import Counter
import csv
from pathlib import Path

from scripts.phase12.runner import opened_files
from scripts.phase12.runtime import fingerprint, read, sha, write

BUILD = ("survey", "navigation", "layout", "A", "queries", "seed", "train", "sources", "B")


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def names(rows):
    return {r[k] for r in rows for k in ("rgb", "depth")}


def audit(run):
    info = read(run/"run.json")
    raw = Path(info["raw"])
    folder = run/"survey"
    fr1 = info["scene"]=="fr1"
    roster = table(folder/"frames.csv")
    train = [r for r in roster if r["training"]=="True"]
    trainset = names(train)
    mapping = {r["depth_file"] for r in table(run/"navigation/strict/input_depth_manifest.csv")}
    report = dict(run=str(run),scene=info["scene"],training=len(train),mapping=len(mapping),
                  mapping_train_depth_overlap=len(mapping & trainset),stages={},traces={})
    if len(trainset)!=724:
        raise ValueError("Expected disjoint training frame pairs")
    if fr1:
        dev = [r for r in roster if r["training"]=="False"]
        extra = table(folder/"extra/frames.csv")
        native = read(run/"poses_dev/views.json")["frames"]
        held = names(dev+extra)
        if (len(dev),len(extra),len(mapping),len(held),len(mapping & names(native)))!=(91,91,1268,364,12):
            raise ValueError("Historical data overlap changed")
        report["historical_overlaps"] = {k:dict(rows=len(v),training_files=len(names(v)&trainset),
                                                   engineering_depth=len(names(v)&mapping))
                                          for k,v in (("legacy",dev),("extra",extra),("native20",native))}
        allowed_survey = trainset | held
    else:
        pairs = table(folder/"associations.csv")
        build = [r for r in pairs if r["group"]=="build"]
        held = names([r for r in pairs if r["group"]!="build"])
        if (names(build)&held or not trainset <= names(build)
                or mapping!={r["depth"] for r in build} or len(names(pairs))!=2*len(pairs)):
            raise ValueError("Split or 1:1 association invariant failed")
        report["groups"] = dict(Counter(r["group"] for r in pairs))
        report["metadata"] = read(folder/"split.json")
        report["frozen_rosters_sha256"] = {p.name:sha(p) for p in
                                          (folder/"frames.csv",folder/"dev.csv",folder/"confirm.csv")}
        allowed_survey = trainset
    if trainset & held:
        raise ValueError("Held images in training set")
    for name in BUILD:
        state_file = run/"state"/(name+".json")
        if not state_file.is_file():
            continue
        state = read(state_file)
        if state["status"]!="complete":
            raise RuntimeError(f"Unfinished {name}")
        allowed = dict(survey=allowed_survey,navigation=mapping,layout=trainset,
                       A={r["rgb"] for r in train},queries=set(),seed=trainset,train=set(),
                       sources=trainset,B=set())[name]
        traces = sorted(run.glob("logs/*/"+name+".opens"))
        current = (run/state["log"]).with_suffix(".opens")
        if current not in traces:
            raise ValueError("Missing current open trace")
        for trace in traces:
            actual = opened_files(trace,run,raw,info["config"])
            paths = {s for s in actual["raw"] if s.endswith(".png")}
            forbidden = paths - allowed
            read_truth = False
            with trace.open(errors="replace") as stream:
                for line in stream:
                    if "reference_001/" in line or "living_room.obj" in line or "/physical/run_" in line:
                        read_truth = True
                        break
            if forbidden or read_truth:
                raise ValueError(f"Contaminated stage {name}, {trace}, {sorted(forbidden)[:3]}")
            if name!="survey" and not fr1 and any(
                    p.startswith(("survey/confirm.","survey/dev.")) for p in actual["run"]):
                raise ValueError(f"Access to query metadata in {name}")
            counts = dict(rgb=sum(s.startswith("rgb/") for s in paths),
                          depth=sum(s.startswith("depth/") for s in paths),
                          held_or_buffer_files=len(paths & held),outside_allowed=0,reference_open=read_truth,
                          raw_set_sha256=fingerprint(sorted(paths)),trace_sha256=sha(trace))
            report["traces"][str(trace.relative_to(run))] = counts
            if trace == current:
                if name in ("survey", "navigation", "layout", "seed") and paths != allowed:
                    raise ValueError(f"Missing expected opens for {name}: {len(paths)} / {len(allowed)}")
                if actual != read(trace.with_suffix(".inputs.json")):
                    raise ValueError(f"Open record not reproducible for {name}")
                report["stages"][name] = counts
    report["photo_checks"] = {}
    for f in sorted(run.glob("logs/*/*.isolation.json")):
        record = read(f)
        if record["forbidden_reads"] or record["trace_sha256"]!=sha(f.with_name(f.name.replace(".isolation.json",".opens"))):
            raise ValueError(f"Inconsistent stripped run: {f}")
        report["photo_checks"][str(f.relative_to(run))] = record
    report["status"]="PASS"
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",type=Path,nargs="+")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    results=[audit(p.resolve()) for p in args.runs]
    write(args.out,results)
    for d in results:
        print(d["scene"],d["status"],"training",d["training"],"mapping",d["mapping"],
              "train depth in map",d["mapping_train_depth_overlap"],"traces",len(d["traces"]),
              "held opens",{k:v["held_or_buffer_files"] for k,v in d["stages"].items()})
