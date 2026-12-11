"""Compare candidate arm and vendor on identical accepted pixels and frames."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from audit_clock import json_save
from structure import pct


def compare(path):
    pairs = defaultdict(dict)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["depth_status"] == "ok":
                pairs[row["split"],row["arm"]][row["sample"],row["landmark"]] = (
                    float(row["depth_abs_m"]),float(row["candidate_px"]))
    out = defaultdict(dict)
    for (split,arm), records in pairs.items():
        if arm=="vendor_zero":
            continue
        reference = pairs[split,"vendor_zero"]
        ids = records.keys() & reference.keys()
        combined = defaultdict(list)
        for key in sorted(ids):
            combined[key[0]].append((*reference[key],*records[key]))
        common = np.array([np.median(v,axis=0) for v in combined.values() if len(v)>=20])
        out[split][arm] = {
            "common_accepted_pixels":len(ids),
            "common_frames_ge20":len(common),
            "vendor_then_candidate_depth_m_p50_p90": [pct(common[:,i]) for i in (0,2)] if len(common) else None,
            "vendor_then_candidate_reprojection_px_p50_p90":[pct(common[:,i]) for i in (1,3)] if len(common) else None}
    return out


def extremal(arms):
    rot = [Rotation.from_matrix(a["R_imu_from_cam"]) for a in arms]
    t = [np.array(a["translation_imu_m"]) for a in arms]
    ij = [(i,j) for i in range(len(arms)) for j in range(i+1,len(arms))]
    dt = [a["dt_s"] for a in arms]
    return {"max_translation_m":float(max(np.linalg.norm(t[i]-t[j]) for i,j in ij)),
            "max_rotation_deg":float(max(np.degrees((rot[i].inv()*rot[j]).magnitude()) for i,j in ij)),
            "clock_range_s":[min(dt),max(dt)]}


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    fit = json.loads(args.fit.read_text())
    blocks = [b for w in fit.values() for b in w.values()]
    fit_evidence = {"all_best_free_time": extremal([b["best"]["True"] for b in blocks]),
                    "all_best_zero_time": extremal([b["best"]["False"] for b in blocks]),
                    "each_block_free_time_all_starts":{
                        name:{k:extremal([a for a in b["all_starts"] if a["free_dt"]])
                              for k,b in w.items()} for name,w in fit.items()}}
    json_save(args.out/"fit_spread.json",fit_evidence)
    for name in ("high","low"):
        json_save(args.out/(name+"_common_pixels.json"),
                  compare(args.heldout/name/"heldout_pixels.csv"))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit",required=True,type=Path)
    p.add_argument("--heldout",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    main(p.parse_args())
