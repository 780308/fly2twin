"""Rebuild from Git with Python 3.10+, independently of the inference and scoring entry points."""

import argparse
import json
from .portable import (
    E,
    BATCHES,
    MAIN,
    VIS,
    GEOM,
    CHECKS,
    load,
    batch_data,
    validate_batch,
    require,
    sha,
    criterion,
    solutions,
)
from .seals import verify_trials, supplementary
from .analysis.paired import extra
from .analysis.trials import trials
from .analysis.priced import accounting
from .tables import tables, store, flag


def calibrate(data):
    samples = {k: {} for k in CHECKS}
    for batch in ("dev", "icl"):
        bank, results = data[batch]
        for method in CHECKS:
            values = {}
            for q, frame in bank["groups"][MAIN].items():
                solved = solutions(frame["five"])
                if len(solved) == 1 and flag(
                    results[MAIN][q]["methods"]["B0"], "correct"
                ):
                    values[q] = (
                        frame["B"][0]["scores"][method][0]["d"]
                        if method in VIS
                        else criterion(solved[0], method)
                    )
            samples[method][batch] = values
    require(
        samples == load(E / "calibration.json")["samples"], "calibration provenance"
    )
    tau = {
        k: max(
            (d for part in group.values() for d in part.values() if d is not None),
            default=None,
        )
        for k, group in samples.items()
    }
    require(tau == load(E / "tau.json")["tau"], "calibration maxima")
    return tau


def summary_index(ts):
    return {
        (v["batch"], v["tag"], v["strategy"], v["subset"]): v for v in ts["summary"]
    }


def comparator(index):
    scores = {}
    for tool in ("X", "SIFT"):
        for method in GEOM + VIS:
            row = [index[b, "AlexNet_V11_" + tool, method, "all"] for b in BATCHES[:3]]
            scores[tool + "_" + method] = [
                sum(r[k] for r in row) for k in ("correct", "severe", "strict")
            ]
    key = min(scores, key=lambda k: (-scores[k][0], scores[k][1], -scores[k][2], k))
    require(
        dict(totals=scores, selected=key) == load(E / "baseline.json"),
        "seen comparator changed",
    )
    return key


def gates(ts, tau):
    idx = summary_index(ts)
    chosen = comparator(idx)
    tool, method = chosen.split("_", 1)
    out = {"comparator": chosen, "batches": {}}
    for batch in BATCHES:

        def row(k, tag=MAIN):
            return idx[batch, tag, k, "all"]

        base, held, refused = row("B0"), row("V-held"), row("B/V-held")
        opp = [
            v for v in ts["opportunities"] if v["batch"] == batch and v["tag"] == MAIN
        ]
        b = [
            v
            for v in ts["paired"]
            if v["batch"] == batch and v["tag"] == MAIN and v["strategy"] == "B/V-held"
        ]
        pairs = [
            v
            for v in ts["paired"]
            if v["batch"] == batch and v["tag"] == MAIN and v["strategy"] == "V-held"
        ]
        different = [v for v in pairs if v["solved"] == 1 and v["rank"] != v["b0_rank"]]
        ga = dict(
            net=held["strict_net"],
            opportunity=base["lost_strict_R"],
            opportunity_segments=len(
                {v["segment"] for v in opp if v["strict_opportunity"]}
            ),
            positive_segments=held["positive_segments"],
            regular_delta=held["correct"] - base["correct"],
            added_severe=held["added_severe"],
            same_return=held["returned"] == base["returned"],
            singles_changed=len(different),
            ablation_delta={
                m: held["strict"] - row(m)["strict"]
                for m in ("B-geo", "MeshLoc", "V-base", "V-common", "V-random", "InLoc")
            },
        )
        gb = dict(
            severe_single=base["severe_single"],
            correct_single=base["correct_single"],
            exposed_segments=len({r["segment"] for r in b if r["severe_single"]}),
            blocked_segments=len({r["segment"] for r in b if r["hit_severe"]}),
            blocked=refused["hit_severe"],
            false_reject=refused["false_reject"],
            inconclusive=refused["insufficient"],
            returned=refused["returned"],
        )
        actual = {
            r["method"]: dict(wrong=r["wrong"], severe=r["severe"])
            for r in ts["risk"]
            if r["batch"] == batch
            and r["tag"] == MAIN
            and r["scope"] == "B"
            and r["equal"]
        }
        require(
            actual["V-held"] == dict(wrong=refused["wrong"], severe=refused["severe"]),
            "unattainable point",
        )
        gb["equal_return_errors"] = actual
        gc = {}
        for strategy in ("C/fallback", "C/compare"):
            m = row(strategy)
            comparisons = {}
            for name, tag, plan in (
                ("X", MAIN, "B0"),
                ("SIFT", "AlexNet_V11_SIFT", "B0"),
                (chosen, "AlexNet_V11_" + tool, method),
            ):
                other = row(plan, tag)
                rows = {
                    v["query"]: v
                    for v in ts["paired"]
                    if v["batch"] == batch and v["tag"] == tag and v["strategy"] == plan
                }
                changes = [
                    v
                    for v in ts["paired"]
                    if v["batch"] == batch
                    and v["tag"] == MAIN
                    and v["strategy"] == strategy
                ]
                comparisons[name] = dict(
                    strict=m["strict"] - other["strict"],
                    correct=m["correct"] - other["correct"],
                    new_severe=[
                        r["query"]
                        for r in changes
                        if r["severe"] and not rows[r["query"]]["severe"]
                    ],
                )
            gc[strategy] = dict(
                deltas=comparisons,
                passes=all(
                    (v["strict"] > 0 or v["correct"] > 0) and not v["new_severe"]
                    for v in comparisons.values()
                ),
            )
        out["batches"][batch] = dict(A=ga, B=gb, C=gc)
    primary, route = [out["batches"][b] for b in BATCHES[-2:]]
    a = primary["A"]
    b = primary["B"]
    ok = (
        a["net"] >= 2
        and a["positive_segments"] >= 3
        and a["regular_delta"] >= 0
        and not a["added_severe"]
        and a["same_return"]
        and not a["singles_changed"]
        and route["A"]["net"] >= 0
    )
    sufficient = (
        b["severe_single"] >= 3
        and b["exposed_segments"] >= 2
        and b["correct_single"] >= 5
        and tau["V-held"] is not None
    )
    good = b["blocked"] >= 2 and b["blocked_segments"] >= 2 and not b["false_reject"]
    out.update(
        A="PASS"
        if ok
        else ("INSUFFICIENT_OPPORTUNITY" if a["opportunity_segments"] < 3 else "FAIL"),
        attribution=ok and min(a["ablation_delta"].values()) > 0,
        B=("PASS" if good else "FAIL") if sufficient else "INSUFFICIENT_EVIDENCE",
        route_false_reject=route["B"]["false_reject"],
        C={k: v["passes"] for k, v in primary["C"].items()},
    )
    return out


def explain(data, q, batch=None, tag=MAIN):
    matches = [
        name
        for name, (bank, res) in data.items()
        if (not batch or name == batch)
        and tag in bank["groups"]
        and q in bank["groups"][tag]
    ]
    require(matches, ("unknown query", batch, q, tag))
    for name in matches:
        bank, res = data[name]
        frame = bank["groups"][tag][q]
        print(
            name,
            tag,
            q,
            "rank ref status matches/depth/initial/final median_px geo held_n,d error_cm,deg",
        )
        held = iter(
            frame["A"][0]["scores"]["V-held" if "_half" not in tag else "V-common"]
            if frame["A"]
            else []
        )
        for r, x in zip(frame["five"], res[tag][q]["candidates"]):
            counts = "/".join(
                str(r.get(k, "-"))
                for k in ("matches", "depth", "ransac_inliers", "inliers")
            )
            metric = next(held) if x else None
            print(
                r["rank"],
                r["g"],
                r["status"],
                counts,
                round(r.get("median_px", 0), 5) if x else "-",
                r.get("geo", "-"),
                (metric["n"], metric["d"]) if x else "-",
                (round(x["t"] * 100, 3), round(x["r"], 3)) if x else "-",
            )
        for k in (
            "B0",
            "B-geo",
            "MeshLoc",
            "InLoc",
            "V-base",
            "V-common",
            "V-held",
            "V-random",
            "checker",
            "B/V-held",
            "C/compare",
        ):
            if k not in frame["plans"]:
                continue
            p = frame["plans"][k]
            print(
                k,
                p["rank"],
                p["tool"] or tag.split("_")[2],
                p["reason"],
                "d",
                p["d"],
                "tau",
                p["tau"],
            )


def inventory():
    return {
        p.relative_to(E).as_posix(): sha(p.read_bytes())
        for p in sorted(E.rglob("*"))
        if p.is_file() and p != E / "inventory.json"
    }


def reconstruct():
    lock = load(E / "locks/confirmation.json")
    supplementary(lock)
    require(
        lock["tau"] == load(E / "tau.json")
        and lock["tau"]["protocol"] == sha((E / "development.json").read_bytes()),
        "protocol or threshold identity",
    )
    for rel, h in lock["constants"].items():
        require(sha((E.parents[2] / rel).read_bytes()) == h, rel)
    data = {}
    for b in BATCHES:
        blind, labels = batch_data(b)
        data[b] = (blind, validate_batch(b, blind, labels, lock["tau"]["tau"]))
    require(verify_trials(data, lock) == 880, "trial count")
    tau = calibrate(data)
    ts = tables(data)
    ts.update(extra(data, ts))
    ts["trials"] = list(trials(ts["summary"]))
    ts["priced"] = list(accounting(ts["summary"]))
    return data, ts, gates(ts, tau)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--query")
    ap.add_argument("--batch", choices=BATCHES)
    ap.add_argument("--tag", default=MAIN)
    ap.add_argument(
        "--publish",
        action="store_true",
        help="Create new derived tables from verified records",
    )
    args = ap.parse_args()
    if not args.publish:
        require(
            load(E / "inventory.json") == inventory(),
            "missing, untracked or modified evidence",
        )
    data, ts, decision = reconstruct()
    store(ts, args.publish)
    path = E / "tables/gates.json"
    if args.publish:
        path.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n")
        (E / "inventory.json").write_text(
            json.dumps(inventory(), indent=2, sort_keys=True) + "\n"
        )
    require(load(path) == decision, "changed decision")
    if args.query:
        explain(data, args.query, args.batch, args.tag)
    print(
        "PASS",
        len(ts["opportunities"]),
        "condition queries,",
        5 * len(ts["opportunities"]),
        "candidate slots,",
        len(ts["paired"]),
        "policies,",
        len(ts["summary"]),
        "summary rows",
    )
    for b, r in decision["batches"].items():
        print(
            b,
            "strict opportunity/net",
            r["A"]["opportunity"],
            r["A"]["net"],
            "severe singles/blocked/false rejects",
            r["B"]["severe_single"],
            r["B"]["blocked"],
            r["B"]["false_reject"],
        )
    print(
        "A",
        decision["A"],
        "attribution",
        decision["attribution"],
        "B",
        decision["B"],
        "C",
        decision["C"],
    )


if __name__ == "__main__":
    main()
