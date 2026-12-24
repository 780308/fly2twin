"""Phase XIII input regression. Standard library only, no server assets needed."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

HISTORY = Path(__file__).resolve().parents[2] / "study/phase13"


def distances(a, b):
    xy = sum((a[i][3] - b[i][3]) ** 2 for i in range(2))
    trace = sum(a[i][j] * b[i][j] for i in range(3) for j in range(3))
    return (math.sqrt(xy + (a[2][3] - b[2][3]) ** 2), math.sqrt(xy),
            math.degrees(math.acos(min(1., max(-1., (trace - 1) / 2)))))


def check():
    gallery, motion, low, table = files = [HISTORY / x for x in (
        "visual/cameras_fr3_gallery.json", "evidence/wheel_fr3_cameras.json",
        "evidence/low_views.json", "visual/fr3_confirm.csv")]
    data = list(csv.DictReader(table.read_text().splitlines()))
    top = {arm: [sum(r["top1"] == "True" for r in data if r["arm"] == arm),
                 sum(r["arm"] == arm for r in data)] for arm in "ABC"}
    rows = json.loads(low.read_text())["icl"]
    assert len(rows) == 9 and all(r["reference"] == r["paired"] + r["missing"] for r in rows)
    n, paired, over = (sum(r[k] for r in rows) for k in ("reference", "paired", "z_abs_gt_20cm"))
    assert top["A"] == [34, 40] and top["C"] == [37, 40] and (n, paired, over) == (2687406, 1323028, 228472)
    g = json.loads(gallery.read_text())["frames"]
    q = json.loads(motion.read_text())["frames"]
    assert len(q) == 9 and len(g) == 96
    candidates = []
    for s in q:
        pairs = [distances(s["c2w"], t["c2w"]) for t in g]
        counts = dict(zip(("xyz", "xy", "rotation", "xyz_and_rotation", "xy_and_rotation"),
                          map(sum, zip(*[(d <= .5, e <= .5, a <= 30, d <= .5 and a <= 30, e <= .5 and a <= 30)
                                          for d, e, a in pairs]))))
        candidates.append(dict(id=s["id"], candidates=counts, min_xyz_xy_rotation=[min(l) for l in zip(*pairs)]))
    return dict(inputs={str(p.relative_to(HISTORY)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                fr3_confirm_top1=top, icl_old_9=dict(reference=n, paired=paired, excess_20cm=over,
                good=paired-over, Q20=(paired-over)/n), fr3_pose_only_9_of_96=candidates,
                queries_with_candidate={k: sum(r["candidates"][k] > 0 for r in candidates) for k in counts})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    report = check()
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(report["fr3_confirm_top1"], report["icl_old_9"], report["queries_with_candidate"])
