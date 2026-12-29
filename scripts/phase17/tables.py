"""Paired analysis from decisions reconstructed by the portable evaluator."""

from collections import defaultdict
import csv
import gzip
import io
import json
from statistics import mean

from .portable import E, MAIN, VIS, CHECKS, measure, require

NA = "NA"


def flag(result, key):
    return int(bool(result and result[key]))


def ratio(a, b):
    return a / b if b else NA


def upstream():
    path = E.parents[1] / "phase16/evidence/tables/queries.csv.gz"
    with gzip.open(path, "rt") as f:
        return {
            (r["run"][:-4], r["tag"].replace("_A_", "_"), r["q"]): r
            for r in csv.DictReader(f)
            if r["run"] in ("dev_001", "confirm_001") and r["rgb"] == r["z"] == "A"
        }


def upper(rows, key):
    return int(any(flag(r, key) for r in rows))


def case(batch, tag, q, frame, record, other, reference):
    base = record["methods"]["B0"]
    candidates = record["candidates"]
    r = upper(candidates, "correct")
    rs = upper(candidates, "strict")
    n = sum(x is not None for x in candidates)
    names = tag.split("_")
    prefix = dict(
        batch=batch,
        segment=q.split("_")[0],
        query=q,
        tag=tag,
        retriever=names[0],
        variant=names[1],
        tool=names[2],
        run=frame["five"][0]["source"],
    )
    chosen = frame["plans"]["B0"]["rank"]
    rb, bs, bv = (flag(base, k) for k in ("correct", "strict", "severe"))
    if reference:
        require(
            [r, rs, rb, bs, bv, n, chosen]
            == [
                int(reference[k])
                for k in ("R", "R_strict", "C", "strict", "severe", "solved5", "chosen")
            ],
            "XVI counts changed",
        )
    origin = dict(
        **prefix,
        solved=n,
        zero=int(n == 0),
        single=int(n == 1),
        multi=int(n > 1),
        U=int(reference["U"]) if reference else NA,
        U_strict=int(reference["U_strict"]) if reference else NA,
        R=r,
        R_strict=rs,
        no_strict=1 - rs,
        regular_only=r - rs,
        strict_opportunity=rs - bs,
        multi_no_strict=int(n > 1 and not rs),
        multi_no_correct=int(n > 1 and not r),
        b0_correct=rb,
        b0_strict=bs,
        b0_severe=bv,
        b0_rank=chosen,
        correct_single=rb * int(n == 1),
        severe_single=bv * int(n == 1),
    )
    shared = (
        all(frame["plans"][m]["reason"] == "VERIFIED" for m in VIS)
        if "V-held" in frame["plans"]
        else False
    )
    pair = None
    if other:
        s = other["methods"]["B0"]
        same = record["methods"]["C/same"]
        union = other["candidates"] + candidates
        pair = dict(
            **prefix,
            x=rb,
            sift=flag(s, "correct"),
            strict_x=bs,
            strict_sift=flag(s, "strict"),
            x_rank=chosen,
            same_solved=int(bool(same)),
            same_strict=flag(same, "strict"),
            same_correct=flag(same, "correct"),
            union_R=upper(union, "correct"),
            union_R_strict=upper(union, "strict"),
            same_union_R=max(rb, flag(same, "correct")),
            same_union_R_strict=max(bs, flag(same, "strict")),
        )
    output = []
    for strategy, result in record["methods"].items():
        plan = frame["plans"][strategy]
        strict, correct, severe = (
            flag(result, k) for k in ("strict", "correct", "severe")
        )
        returned = int(result is not None)
        wrong = returned - correct
        rejected = int(plan["rejected"])
        is_b = strategy.startswith(("B/", "all/")) or strategy == "10m/B"
        if is_b:
            require(
                not returned or (plan["rank"] == chosen and result == base),
                "B changed the pose",
            )
            require(
                correct <= rb and strict <= bs and returned + rejected == int(bool(n)),
                "B changed original coverage",
            )
        elif not strategy.startswith("C/"):
            require(
                returned == int(bool(n))
                and (n != 1 or plan["rank"] == chosen)
                and strict <= rs
                and correct <= r
                and not rejected,
                "reranking invariant",
            )
        actual_r, actual_rs = r, rs
        if strategy.startswith("C/"):
            opts = [base, record["methods"]["C/same"]]
            if strategy == "C/same":
                opts = opts[1:]
            elif strategy == "C/fallback":
                opts = candidates if n else other["candidates"]
            actual_r, actual_rs = upper(opts, "correct"), upper(opts, "strict")
        require(strict <= actual_rs and correct <= actual_r, "changed-pool upper bound")
        output.append(
            dict(
                **prefix,
                strategy=strategy,
                solved=n,
                R=actual_r,
                R_strict=actual_rs,
                b0_rank=chosen,
                rank=plan["rank"],
                selected_tool=plan["tool"] or names[2],
                returned=returned,
                correct=correct,
                wrong=wrong,
                strict=strict,
                severe=severe,
                no_pose=1 - returned - rejected,
                rejected=rejected,
                failed=0,
                b0_correct=rb,
                b0_strict=bs,
                b0_severe=bv,
                correct_single=origin["correct_single"],
                severe_single=origin["severe_single"],
                retained_correct_single=int(correct and n == 1 and rb),
                retained_wrong_single=int(wrong and n == 1),
                hit_severe=rejected * bv,
                hit_other=rejected * (1 - bv - rb),
                false_reject=rejected * rb,
                false_strict=rejected * bs,
                insufficient=int(plan["reason"] == "INSUFFICIENT_EVIDENCE"),
                unverified_wrong=int(
                    plan["reason"] == "INSUFFICIENT_EVIDENCE" and wrong
                ),
                comparable=int(shared),
                gain=strict * (1 - bs),
                loss=(1 - strict) * bs,
                both=strict * bs,
                neither=(1 - strict) * (1 - bs),
                gain_regular=correct * (1 - rb),
                loss_regular=(1 - correct) * rb,
                both_regular=rb * correct,
                neither_regular=(1 - rb) * (1 - correct),
                added_severe=severe * (1 - bv),
                removed_severe=(1 - severe) * bv,
                t=result["t"] if result else NA,
                angle=result["r"] if result else NA,
                reason=plan["reason"],
                score=plan["d"],
                threshold=plan["tau"],
                gap=plan["gap"],
            )
        )
    return origin, pair, output


def agreement(packet, results, tag, q, pair):
    s_tag = tag[:-1] + "SIFT"
    frame = packet["groups"][tag][q]
    other = packet["groups"][s_tag][q]
    source = frame["plans"]["B0"]["rank"]
    for name, j in [("independent", other["plans"]["B0"]["rank"]), ("same", source)]:
        ok = source and j and other["five"][j - 1]["status"] == "SOLVED"
        delta = (
            measure(
                frame["five"][source - 1]["estimate_c2w"],
                other["five"][j - 1]["estimate_c2w"],
            )
            if ok
            else None
        )
        pair[name + "_m"] = delta["t"] if delta else NA
        pair[name + "_deg"] = delta["r"] if delta else NA
        state = (
            ("agree" if delta["strict"] else "disagree")
            if delta
            else ("no_x" if not source else "no_sift")
        )
        pair[name + "_state"] = state
        pair[name + "_truth"] = ("X" if pair["x"] else "-") + (
            "S" if pair["sift" if name == "independent" else "same_correct"] else "-"
        )


TOTALS = (
    "R R_strict returned correct wrong strict severe no_pose rejected failed b0_correct b0_strict b0_severe "
    "correct_single severe_single retained_correct_single retained_wrong_single hit_severe hit_other false_reject "
    "false_strict insufficient unverified_wrong gain loss both neither gain_regular loss_regular both_regular "
    "neither_regular added_severe removed_severe"
).split()


def summarize(rows):
    s = {k: sum(v[k] for v in rows) for k in TOTALS}
    n = len(rows)
    require(
        sum(s[k] for k in ("correct", "wrong", "no_pose", "rejected", "failed")) == n
        and s["gain"] + s["loss"] + s["both"] + s["neither"] == n,
        "conservation",
    )
    if rows and not rows[0]["strategy"].startswith("C/"):
        require(s["gain"] <= s["R_strict"] - s["b0_strict"], "rescues exceed ceiling")
    s.update(
        N=n,
        strict_net=s["gain"] - s["loss"],
        net_pp=ratio((s["gain"] - s["loss"]) * 100, n),
        return_rate=ratio(s["returned"], n),
        risk=ratio(s["wrong"], s["returned"]),
        severe_per_return=ratio(s["severe"], s["returned"]),
        severe_per_query=ratio(s["severe"], n),
        single_retention=ratio(s["retained_correct_single"], s["correct_single"]),
        strict_rate=ratio(s["strict"], n),
        correct_rate=ratio(s["correct"], n),
        lost_R=s["R"] - s["correct"],
        lost_strict_R=s["R_strict"] - s["strict"],
    )
    return s


def subsets(rows):
    yield "all", rows
    yield "single", [r for r in rows if r["solved"] == 1]
    yield "comparable", [r for r in rows if r["comparable"]]
    for seg in sorted({r["segment"] for r in rows}):
        part = [r for r in rows if r["segment"] == seg]
        require(len(part) == 10, "segment length")
        yield seg, part
        yield "except_" + seg, [r for r in rows if r["segment"] != seg]


def group_summary(batch, tag, method, rows):
    pieces = {label: summarize(part) for label, part in subsets(rows)}
    group = [
        s
        for label, s in pieces.items()
        if label not in ("all", "single", "comparable")
        and not label.startswith("except_")
    ]
    leave = [
        s["strict_net"] for label, s in pieces.items() if label.startswith("except_")
    ]
    require(len(group) == 4 and len(leave) == 4, "segments")
    for label, s in pieces.items():
        yield dict(
            batch=batch,
            tag=tag,
            strategy=method,
            subset=label,
            **s,
            positive_segments=sum(r["strict_net"] > 0 for r in group),
            leave_min=min(leave),
            leave_max=max(leave),
            equal_segment_delta_pp=mean(r["net_pp"] for r in group),
        )


def curves(batch, tag, rows):
    """Reject whole score ties. Unscorable estimates remain returned."""
    by_strategy = defaultdict(list)
    for row in rows:
        by_strategy[row["strategy"]].append(row)
    for scope in ("B", "all"):
        focus = by_strategy[scope + "/V-held"]
        target = sum(r["returned"] for r in focus)
        for method in CHECKS:
            group = by_strategy[scope + "/" + method]
            scores = sorted({r["score"] for r in group if r["score"] is not None})
            for tau in [None] + scores:
                kept = [
                    r
                    for r in group
                    if r["b0_rank"]
                    and (r["score"] is None or (tau is not None and r["score"] <= tau))
                ]
                n = len(kept)
                wrong = n - sum(r["b0_correct"] for r in kept)
                severe = sum(r["b0_severe"] for r in kept)
                yield dict(
                    batch=batch,
                    tag=tag,
                    scope=scope,
                    method=method,
                    threshold="below_min" if tau is None else tau,
                    returned=n,
                    return_rate=n / 40,
                    wrong=wrong,
                    risk=ratio(wrong, n),
                    severe=severe,
                    severe_per_return=ratio(severe, n),
                    severe_per_query=severe / 40,
                    strict=sum(r["b0_strict"] for r in kept),
                    held_target=target,
                    equal=int(target == n),
                )


def checker_row(packet, results, batch, tag, q):
    old = packet["groups"][MAIN][q]
    new = packet["groups"][tag][q]
    solved = [
        (a, b)
        for a, b in zip(old["five"], new["five"])
        if a["status"] == b["status"] == "SOLVED"
    ]
    moved = [measure(a["estimate_c2w"], b["estimate_c2w"]) for a, b in solved]
    return dict(
        batch=batch,
        tag=tag,
        query=q,
        segment=q.split("_")[0],
        before=sum(a["status"] == "SOLVED" for a in old["five"]),
        after=sum(b["status"] == "SOLVED" for b in new["five"]),
        shared=len(solved),
        lost=sum(
            a["status"] == "SOLVED" and b["status"] != "SOLVED"
            for a, b in zip(old["five"], new["five"])
        ),
        added=sum(
            a["status"] != "SOLVED" and b["status"] == "SOLVED"
            for a, b in zip(old["five"], new["five"])
        ),
        shifts_m=[d["t"] for d in moved],
        shifts_deg=[d["r"] for d in moved],
        verified=int(new["plans"]["checker"]["verified"] is True),
        base=flag(results[tag][q]["methods"]["B0"], "strict"),
        held=flag(results[tag][q]["methods"]["checker"], "strict"),
    )


def tables(data):
    old = upstream()
    result = defaultdict(list)
    for batch, (packet, records) in data.items():
        for tag, group in packet["groups"].items():
            paired = []
            for q, frame in group.items():
                other = records[tag[:-1] + "SIFT"][q] if tag.endswith("_X") else None
                origin, cross, lines = case(
                    batch,
                    tag,
                    q,
                    frame,
                    records[tag][q],
                    other,
                    old.get((batch, tag, q)),
                )
                result["opportunities"].append(origin)
                if cross:
                    agreement(packet, records, tag, q, cross)
                    result["cross"].append(cross)
                if "_half" in tag:
                    result["checker"].append(
                        checker_row(packet, records, batch, tag, q)
                    )
                paired.extend(lines)
            result["paired"].extend(paired)
            groups = defaultdict(list)
            for line in paired:
                groups[line["strategy"]].append(line)
            for method, rows in groups.items():
                result["summary"].extend(group_summary(batch, tag, method, rows))
            if "_half" not in tag:
                result["risk"].extend(curves(batch, tag, paired))
    return result


def csv_bytes(rows):
    f = io.StringIO(newline="")
    out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    for row in rows:
        out.writerow(
            {
                k: NA
                if v is None
                else json.dumps(v, separators=(",", ":"))
                if isinstance(v, list)
                else v
                for k, v in row.items()
            }
        )
    return f.getvalue().encode()


def store(tables, write=False):
    root = E / "tables"
    if write:
        root.mkdir(exist_ok=True)
    for name, rows in tables.items():
        path = root / (name + ".csv.gz")
        blob = csv_bytes(rows)
        if write and not path.exists():
            path.write_bytes(gzip.compress(blob, compresslevel=6, mtime=0))
        require(gzip.decompress(path.read_bytes()) == blob, "table mismatch: " + name)
