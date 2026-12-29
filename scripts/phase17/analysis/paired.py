"""Post-score summaries. This module has no access to the inference workers."""

from collections import defaultdict
import csv
from statistics import mean, median
from ..portable import E, MAIN, BATCHES, VIS, GEOM, require, load


def changes(records, reference, treatment, section="all"):
    a, b = records[reference], records[treatment]
    require(set(a) == set(b) and len(a) == 40, "unpaired comparator")
    ids = sorted(q for q in a if section == "all" or b[q]["comparable"])

    def positives(group, key):
        return {q for q in ids if group[q][key]}

    def changed(key):
        x, y = positives(a, key), positives(b, key)
        return {
            key + "_both": len(x & y),
            key + "_gain": len(y - x),
            key + "_loss": len(x - y),
            key + "_neither": len(ids) - len(x | y),
            key + "_added_ids": sorted(y - x),
            key + "_removed_ids": sorted(x - y),
        }

    return dict(
        batch=reference[0],
        base=reference[1],
        control=reference[2],
        tag=treatment[1],
        tested=treatment[2],
        subset=section,
        N=len(ids),
        **changed("strict"),
        **changed("correct"),
        **changed("severe"),
    )


def contrasted(records):
    single = load(E / "baseline.json")["selected"].split("_", 1)
    for b, t, m in records:
        if m != "V-held":
            continue
        for baseline in GEOM + VIS + ("10m/A",):
            if baseline != "V-held":
                for scope in ("all", "comparable"):
                    yield changes(records, (b, t, baseline), (b, t, m), scope)
        if t.endswith("_X"):
            prefix = t.rsplit("_", 1)[0] + "_"
            for second in ("C/fallback", "C/compare", "C/same"):
                for tool, plan in (("X", "B0"), ("SIFT", "B0"), single):
                    yield changes(records, (b, prefix + tool, plan), (b, t, second))


def equal_coverage(records, risk):
    # The rank cut is descriptive. Keep entire ties, showing both sides if
    # equally close to the target. A frozen operating point never changes.
    reachable = defaultdict(list)
    for row in risk:
        reachable[row["batch"], row["tag"], row["scope"], row["method"]].append(row)
    for (b, t, scope, name), curve in reachable.items():
        target = records[b, t, scope + "/V-held"]
        policy = records[b, t, scope + "/" + name]
        shown = {q for q, r in target.items() if r["returned"]}
        delta = min(abs(len(shown) - r["returned"]) for r in curve)
        for row in curve:
            if abs(row["returned"] - len(shown)) != delta:
                continue
            cut = row["threshold"]
            actual = {
                q
                for q, r in policy.items()
                if r["b0_rank"]
                and (r["score"] is None or (cut != "below_min" and r["score"] <= cut))
            }
            error = sorted(q for q in actual if not policy[q]["b0_correct"])
            severe = sorted(q for q in actual if policy[q]["b0_severe"])
            require(
                (len(actual), len(error), len(severe))
                == (row["returned"], row["wrong"], row["severe"]),
                "inconsistent fixed coverage",
            )
            yield dict(
                **row,
                kept_by_method_only=sorted(actual - shown),
                kept_by_held_only=sorted(shown - actual),
                error_ids=error,
                severe_ids=severe,
            )


def severe_ids(records):
    distinct = defaultdict(dict)
    for (batch, tag, method), rows in records.items():
        if method != "B/V-held":
            continue
        for q, r in rows.items():
            if r["severe_single"]:
                distinct[batch, q][tag] = r
    for (batch, q), arms in sorted(distinct.items()):
        order = sorted(arms)
        yield dict(
            batch=batch,
            query=q,
            segment=q.split("_")[0],
            tags=order,
            scores=[arms[tag]["score"] for tag in order],
            rejected=[tag for tag in order if arms[tag]["rejected"]],
            retained=[tag for tag in order if arms[tag]["returned"]],
            insufficient=[tag for tag in order if arms[tag]["insufficient"]],
        )


def ratio(num, den):
    return num / den if den else None


def asset_frames(data, records):
    names = dict(
        zip(BATCHES, ("hall_dev", "hall_confirm", "icl_old", "room17", "route17"))
    )
    for batch in BATCHES:
        with (E / "scene" / (names[batch] + "_pixels.csv")).open(newline="") as stream:
            metrics = {r["id"]: r for r in csv.DictReader(stream)}
        frames = data[batch][0]["groups"][MAIN]
        require(set(frames) == set(metrics), "wrong asset coverage")
        for q, r in sorted(metrics.items()):
            frame = frames[q]
            a = records[batch, MAIN, "V-held"][q]
            b = records[batch, MAIN, "B/V-held"][q]
            base = records[batch, MAIN, "B0"][q]
            clip = records[batch, MAIN, "10m/A"][q]
            clip_b = records[batch, MAIN, "10m/B"][q]
            w = int(r["w_valid"])
            q5, q20 = int(r["q5_good"]), int(r["q20_good"])
            require(
                0 <= q5 <= q20 <= int(r["shared"]) <= w
                and w > 0
                and abs(q5 / w - float(r["q5"])) < 1e-12
                and abs(q20 / w - float(r["q20"])) < 1e-12,
                "bad Q ratios",
            )
            visible = (
                frame["five"][base["rank"] - 1]["render"][0] if base["rank"] else {}
            )
            common = frame["A"][0]["scores"]["V-common"][0] if frame["A"] else {}
            held = frame["A"][0]["scores"]["V-held"][0] if frame["A"] else {}
            short = frame["A"][1]["scores"]["V-held"][0] if frame["A"] else {}
            cn, hn = common.get("n"), held.get("n")
            yield dict(
                batch=batch,
                query=q,
                segment=r["segment"],
                distance_band=r["distance_band"],
                same_heading_m=float(r["nearest_same_heading_m"])
                if r["nearest_same_heading_m"]
                else None,
                w_valid=w,
                q5_good=q5,
                q20_good=q20,
                q5=q5 / w,
                q20=q20 / w,
                shared=int(r["shared"]),
                shared_rgb_mae=float(r["rgb_mae_shared"])
                if r["rgb_mae_shared"]
                else None,
                b0_hits=visible.get("pixels"),
                b0_far=visible.get("far"),
                boundary=visible.get("boundary"),
                b0_hit_fraction=ratio(visible.get("pixels"), 640 * 480)
                if visible
                else None,
                b0_far_fraction=ratio(visible.get("far"), visible.get("pixels")),
                texture=visible.get("texture"),
                common=cn,
                held=hn,
                cells=held.get("cells"),
                gap=a["gap"],
                common_fraction=ratio(cn, visible.get("texture")),
                fraction_removed=ratio(cn - hn, cn) if cn else None,
                solved=base["solved"],
                strict_available=base["R_strict"],
                b0=base["rank"],
                a=a["rank"],
                strict=a["strict"],
                missed=int(a["R_strict"] and not a["strict"]),
                gain=a["gain"],
                loss=a["loss"],
                a_insufficient=a["insufficient"],
                b_rejected=b["rejected"],
                b_insufficient=b["insufficient"],
                b_false_reject=b["false_reject"],
                b_retained_wrong=b["retained_wrong_single"],
                clip=clip["rank"],
                clip_n=short.get("n"),
                full_extra=hn - short["n"] if held else None,
                full_changes_winner=int(a["rank"] != clip["rank"]),
                full_strict_delta=a["strict"] - clip["strict"],
                full_changes_rejection=int(b["rejected"] != clip_b["rejected"]),
            )


def block(rows, batch, field, key):
    def values(name):
        return [r[name] for r in rows if r[name] is not None]

    def pooled(name):
        return ratio(sum(values(name)), sum(values("w_valid")))

    def summary(name, op=median):
        v = values(name)
        return op(v) if v else None

    c = sum(values("shared"))
    return dict(
        batch=batch,
        field=field,
        subset=key,
        N=len(rows),
        solved=sum(n > 0 for n in values("solved")),
        q5_frame=summary("q5", mean),
        q20_frame=summary("q20", mean),
        q5_pixel=pooled("q5_good"),
        q20_pixel=pooled("q20_good"),
        hit=pooled("shared"),
        color_frames=len(values("shared_rgb_mae")),
        rgb_mae_frame=summary("shared_rgb_mae", mean),
        rgb_mae_pixel=ratio(
            sum((r["shared_rgb_mae"] or 0.0) * r["shared"] for r in rows), c
        ),
        **{
            "median_" + name: summary(name)
            for name in (
                "same_heading_m",
                "b0_hit_fraction",
                "b0_far_fraction",
                "boundary",
                "texture",
                "common",
                "held",
                "cells",
                "common_fraction",
                "fraction_removed",
                "gap",
            )
        },
        **{
            name: sum(values(name))
            for name in (
                "strict_available",
                "strict",
                "missed",
                "gain",
                "loss",
                "a_insufficient",
                "b_rejected",
                "b_insufficient",
                "b_false_reject",
                "b_retained_wrong",
                "full_changes_winner",
                "full_strict_delta",
                "full_changes_rejection",
            )
        },
    )


def grouped(assets):
    for batch in BATCHES:
        rows = [r for r in assets if r["batch"] == batch]
        yield block(rows, batch, "all", "all")
        for field in (
            "segment",
            "distance_band",
            "missed",
            "gain",
            "loss",
            "a_insufficient",
            "b_false_reject",
            "b_retained_wrong",
        ):
            for key in sorted({r[field] for r in rows}):
                pool = [r for r in rows if r[field] == key]
                yield block(pool, batch, field, key)
        # The comparison of missed versus won frames should also be shown
        # among queries that actually have a strict candidate to choose.
        for key in (0, 1):
            pool = [r for r in rows if r["strict_available"] and r["missed"] == key]
            yield block(pool, batch, "missed_given_strict_available", key)


def extra(data, ts):
    records = defaultdict(dict)
    for r in ts["paired"]:
        records[r["batch"], r["tag"], r["strategy"]][r["query"]] = r
    frames = list(asset_frames(data, records))
    return dict(
        contrasts=list(contrasted(records)),
        matched_return=list(equal_coverage(records, ts["risk"])),
        severe_events=list(severe_ids(records)),
        assets=frames,
        asset_strata=list(grouped(frames)),
    )
