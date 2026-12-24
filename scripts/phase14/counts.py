"""Recompute the paired endpoint from small frame tables with only the Python standard library."""
import csv
from collections import defaultdict
import math
from statistics import fmean

DENOMINATORS = {"q5":"good05", "q10":"good10", "q20":"good", "coverage":"paired",
                "missing_rate":"missing", "excess_rate":"excess"}
TOTALS = ("reference","good","good05","good10","paired","missing","excess")
ORDER = (140,80,40,18)
REQUIRED = ("A_H","A_M90","A_M36","A_L","A_H_r","A_M90_r","A_M90_b")
APPEARANCE = ("psnr_db","lpips","common_psnr","common_lpips","anchor_psnr","anchor_lpips")


def groupby(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return dict(sorted(groups.items()))


def count_frame(item):
    row = dict(item)
    for key in (*TOTALS,"height_cm"):
        row[key] = int(row[key])
    n = row["reference"]
    if (not 0 <= row["good05"] <= row["good10"] <= row["good"] <= row["paired"] <= n <= 640*480
            or row["paired"]+row["missing"] != n or row["excess"]+row["good"] != row["paired"]):
        raise ValueError(f"Wrong error decomposition at {row['id']}")
    for metric, field in DENOMINATORS.items():
        row[metric] = row[field]/n if n else None
    for key in ("mae_m","p90_m",*APPEARANCE):
        row[key] = float(row[key]) if row.get(key) not in ("",None) else None
        if row[key] is not None and not math.isfinite(row[key]):
            raise ValueError(f"Nonfinite metric at {row['id']}")
    if (row["paired"] == 0) != (row["mae_m"] is None) or (row["paired"] == 0) != (row["p90_m"] is None):
        raise ValueError("Paired error cannot discard empty frames implicitly")
    if "status" in row:
        if row["status"] not in ("PASS","EMPTY","ERROR") or (row["status"] != "PASS" and row["paired"]):
            raise ValueError("Failed predictions counted as successful")
        for key, target in (("unsupported","unsupported_fraction"),("alpha_rejected","alpha_rejected_fraction"),
                            ("common_pixels","common_fraction")):
            row[target] = int(row[key])/(640*480) if row.get(key) not in ("",None) else None
    return row


def average(items):
    valid = [x for x in items if x is not None]
    return fmean(valid) if valid else None


def summary(rows):
    # Conditional errors with no pairs are undefined. They never alter the Q denominator.
    groups = groupby(rows,"segment")
    keys = [*DENOMINATORS,"mae_m","p90_m"]
    if "status" in rows[0]:
        keys.extend((*APPEARANCE,"unsupported_fraction","alpha_rejected_fraction","common_fraction"))
    metrics = {k:average(average(r[k] for r in segment) for segment in groups.values()) for k in keys}
    totals = {key:sum(r[key] for r in rows) for key in TOTALS}
    metrics.update(frames=len(rows), segments=len(groups), zero_reference=sum(not r["reference"] for r in rows),
                   empty_pairs=sum(not r["paired"] for r in rows), **totals,
                   pixel_q20=totals["good"]/totals["reference"] if totals["reference"] else None)
    if "status" in rows[0]:
        ok = [r for r in rows if r["status"] == "PASS"]
        metrics.update(success=len(ok), errors=sum(r["status"] == "ERROR" for r in rows),
                       empty=sum(r["status"] == "EMPTY" for r in rows),
                       success_q20=average(average(r["q20"] for r in segment)
                                           for segment in groupby(ok,"segment").values()))
    return metrics


def paired(left, right):
    key = lambda r:(r["segment"],r["site"],r["height_cm"],r["id"],r["reference"],r.get("target_sha256"))
    base = {key(r):r for r in left}
    if len(base) != len(left) or len(right) != len(left) or set(base) != {key(r) for r in right}:
        raise ValueError("Unpaired requests or changed reference")
    changes = []
    for r in right:
        b = base[key(r)]
        vals = {}
        for field in DENOMINATORS:
            vals[field] = r[field]-b[field] if r["reference"] else None
        changes.append(dict(id=r["id"],segment=r["segment"],**vals))
    segments = {seg:{field:average(r[field] for r in local) for field in DENOMINATORS}
                for seg,local in groupby(changes,"segment").items()}
    effects = {k:average(r[k] for r in segments.values()) for k in DENOMINATORS}
    return dict(effect=effects, segments=segments, n=len(left), zero_reference=sum(not r["reference"] for r in left))


def assess(rows, expected=REQUIRED):
    labels = groupby(rows,"asset")
    if not set(expected) <= set(labels):
        raise ValueError("Missing arms")
    by_height = {name:groupby(items,"height_cm") for name,items in labels.items()}
    result = {}
    for tag, subset in by_height.items():
        if set(subset) != set(ORDER):
            raise ValueError("Incomplete height curve")
        baseline = tag[:2]+"H"
        heights = {}
        for height in ORDER:
            block = subset[height]
            parts = groupby(block,"segment")
            if len(parts) != 4 or any(len(seg) != 10 for seg in parts.values()):
                raise ValueError("Unexpected number or length of evaluation clips")
            heights[str(height)] = dict(summary(block), vs_base=paired(by_height[baseline][height],block),
                                        q20_by_segment={s:summary(part)["q20"] for s,part in parts.items()})
        result[tag] = heights
    low = {name:row["18"] for name,row in result.items()}
    diff = low["A_M90"]["vs_base"]
    h, m = low["A_H"]["q20"],low["A_M90"]["q20"]
    h2, m2 = low["A_H_r"]["q20"],low["A_M90_r"]["q20"]
    effect = diff["effect"]["q20"]
    repeat = max(abs(h2-h),abs(m2-m),abs((m2-h2)-(m-h)))
    if not math.isclose(m-h,effect,abs_tol=1e-14):
        raise ValueError("Pair-first endpoint and group means disagree")
    return dict(arms=result, H=h, M90=m, effect=effect, repeat_noise=repeat, repeat_effect=m2-h2,
                alternate_effect=low["A_M90_b"]["q20"]-h,
                high_effect=result["A_M90"]["140"]["vs_base"]["effect"]["q20"],
                segments={k:v["q20"] for k,v in diff["segments"].items()},
                positive_segments=sum(s["q20"] > 0 for s in diff["segments"].values()))


def read_rows(path):
    with path.open(newline="") as stream:
        return [count_frame(r) for r in csv.DictReader(stream)]


def acceptance(dev, confirm):
    return dict(at_least_5pp=confirm["effect"] >= .05, above_repeat=confirm["effect"] > confirm["repeat_noise"],
                development_agrees=dev["effect"] > 0, majority=confirm["positive_segments"] > len(confirm["segments"])/2,
                other_selection=confirm["alternate_effect"] > 0, high_loss_within_5pp=confirm["high_effect"] >= -.05)
