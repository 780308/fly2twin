"""Re-read the recorded low views to count missing, out-of-tolerance and good pixels across repeats."""
import argparse
from pathlib import Path

import numpy as np

from scripts.phase12.runtime import read, sha
from .task_table import rows, write

STATES = ("missing","excess","good")
ASSETS = ("A_H","A_M90","C_H","C_M90")


def index(path):
    return {r["id"]:r for r in read(path/"manifest.json")["frames"] if r["id"].endswith("_h018")}


def checked(path, digest):
    if sha(path)!=digest:
        raise ValueError(f"Unexpected array {path}")
    a = np.load(path,allow_pickle=False)
    if a.shape!=(480,640):
        raise ValueError("Grid mismatch")
    return a


def labels(path, manifest, frame, truth, mask):
    key = frame["id"]
    if manifest["status"]!=frame["status"]:
        raise ValueError("Inconsistent frame status")
    state = np.zeros(int(mask.sum()),dtype="u1")
    if frame["status"] != "ERROR":
        pred = checked(path/"z"/(key+".npy"),manifest["z_sha256"])
        valid = np.isfinite(pred) & (pred>0.)
        if frame["asset"].startswith("C_"):
            alpha = checked(path/"alpha"/(key+".npy"),manifest["alpha_sha256"])
            valid &= alpha>=.6
        if int(valid.sum()) != manifest["valid"]:
            raise ValueError(f"Invalid alpha or z mask for {key}")
        state[valid[mask]] = 1
        state[valid[mask] & (np.abs(truth[mask].astype("f8")-pred[mask])<=.2)] = 2
    if (np.bincount(state,minlength=3).tolist() != [int(frame[s]) for s in STATES]
            or len(state) != int(frame["reference"])):
        raise ValueError(f"Raw pixels do not reproduce the frozen score for {key}")
    return state


def transitions(first,second,split,arm):
    roots = (first,second)
    folders = [r/f"observe/{split}/{arm}/{split}" for r in roots]
    truth = [r/f"capture/{split}/data" for r in roots]
    targets = [index(t) for t in truth]
    observations = [index(d) for d in folders]
    scores = [{r["id"]:r for r in rows(root/f"score/{split}/{arm}/frames.csv") if r["height_cm"]=="18"}
              for root in roots]
    if len(targets[0])!=40 or any(v.keys()!=targets[0].keys() for v in targets+observations+scores):
        raise ValueError("Unexpected low view requests")
    table = []
    for key in targets[0]:
        refs = [v[key] for v in targets]
        digest = refs[0]["sha256"]["z"]
        if any(r["sha256"]["z"]!=digest or s[key]["target_sha256"]!=digest for r,s in zip(refs,scores)):
            raise ValueError("Unpaired reference")
        z = checked(truth[0]/refs[0]["z"],digest)
        if sha(truth[1]/refs[1]["z"])!=digest:
            raise ValueError("Repeated truth changed")
        mask = np.isfinite(z) & (z>0)
        a,b = [labels(d,o[key],s[key],z,mask) for d,o,s in zip(folders,observations,scores)]
        counts = np.bincount(3*a+b,minlength=9).reshape(3,3)
        table.append(dict(first=first.name,repeat=second.name,asset=arm,split=split,segment=refs[0]["segment"],
                          id=key,reference=len(a),target_sha256=digest,
                          **{s+"_to_"+t:int(counts[i,j]) for i,s in enumerate(STATES) for j,t in enumerate(STATES)}))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("first","second","out"):
        parser.add_argument(k,type=Path)
    args = parser.parse_args()
    if args.first.samefile(args.second) or args.out.exists():
        raise ValueError("Use independent runs and a fresh output")
    table = []
    for split in ("dev","confirm"):
        for arm in ASSETS:
            data = transitions(args.first,args.second,split,arm)
            table.extend(data)
            print(split,arm,"changes",{k:sum(r[k] for r in data) for k in data[0]
                                        if "_to_" in k and len(set(k.split("_to_")))==2})
    write(args.out,table)
