"""Fixed candidate operations, free of I/O, labels, calibration data and image identifiers."""

import math
from time import perf_counter

GEOMETRY = ("B0", "rank", "median", "fraction", "B-geo", "MeshLoc")
VISION = ("V-base", "V-common", "V-held", "V-all", "V-random", "InLoc")
REJECT = ("count", "median", "fraction", "B-geo", *VISION)


def solved(five):
    if (
        len(five) != 5
        or sorted(r["rank"] for r in five) != [1, 2, 3, 4, 5]
        or len({r["g"] for r in five}) != 5
    ):
        raise ValueError("Expected five distinct ranked records")
    return sorted((r for r in five if r["status"] == "SOLVED"), key=lambda r: r["rank"])


def tie(r):
    return (-r["inliers"], r["median_px"], r["rank"])


def metric(r, name):
    return {
        "B0": 0,
        "rank": r["rank"],
        "count": -r["inliers"],
        "median": r["median_px"],
        "fraction": -r["inlier_fraction"],
        "B-geo": -r["geo"],
        "MeshLoc": -r["mesh"],
    }[name]


def output(
    original,
    final,
    reason,
    d=None,
    threshold=None,
    gap=None,
    *,
    reject=False,
    verified=None,
    tool=None,
):
    return dict(
        original=original["rank"] if original else 0,
        rank=final["rank"] if final and not reject else 0,
        tool=tool,
        reason=reason,
        d=d,
        tau=threshold,
        gap=gap,
        verified=verified,
        rejected=reject,
    )


def rerank(frame, name, clip=0):
    ordered = solved(frame["five"])
    best = min(ordered, key=tie, default=None)
    if not best:
        return output(None, None, "NO_POSE")
    if name in GEOMETRY:
        scores = [metric(r, name) for r in ordered]
    else:
        scores = [r["d"] for r in frame["A"][clip]["scores"][name]]
        if any(d is None for d in scores):
            return output(best, best, "INSUFFICIENT_EVIDENCE", verified=False)
    if not all(math.isfinite(d) for d in scores):
        raise ValueError(f"Non-finite {name} score")
    order = sorted(zip(scores, ordered, strict=True), key=lambda a: (a[0], tie(a[1])))
    d, chosen = order[0]
    gap = order[1][0] - d if len(order) > 1 else None
    return output(
        best,
        chosen,
        "SELECTED" if name in GEOMETRY else "VERIFIED",
        d,
        gap=gap,
        verified=True if name not in GEOMETRY else None,
    )


def value(frame, best, name, clip=0):
    if name in VISION:
        return frame["B"][clip]["scores"][name][0]["d"]
    return metric(best, name)


def refuse(frame, name, tau, scope="single", clip=0):
    candidates = solved(frame["five"])
    best = min(candidates, key=tie, default=None)
    threshold = tau.get(name)
    if not best:
        return output(None, None, "NO_POSE", threshold=threshold)
    if scope != "all" and len(candidates) != 1:
        return output(best, best, "NOT_TRIGGERED", threshold=threshold)
    if name == "always":
        return output(best, None, "REJECT_SINGLE", reject=True)
    d = value(frame, best, name, clip)
    if d is None:
        return output(
            best,
            best,
            "INSUFFICIENT_EVIDENCE",
            threshold=threshold,
            reject=scope == "missing",
            verified=False,
        )
    if not math.isfinite(d):
        raise ValueError("Invalid metric")
    if threshold is None:
        return output(best, best, "UNCALIBRATED", d, verified=False)
    if not math.isfinite(threshold):
        raise ValueError("Invalid threshold or metric")
    reject = d > threshold
    return output(
        best,
        best,
        "ABOVE_THRESHOLD" if reject else "VERIFIED",
        d,
        threshold,
        reject=reject,
        verified=True,
    )


def second(x, s, name):
    first = min(solved(x["five"]), key=tie, default=None)
    other = solved(s["five"]) if s else []
    if name == "fallback":
        chosen = first or min(other, key=tie, default=None)
        return output(
            first,
            chosen,
            ("X_SOLVED" if first else "FALLBACK") if chosen else "NO_POSE",
            tool="X" if first else "SIFT",
        )
    if not first:
        return output(None, None, "NO_POSE", tool="X")
    candidate = next((r for r in other if r["g"] == first["g"]), None)
    if name == "same":
        return output(
            first, candidate, "SAME_REFERENCE" if candidate else "NO_POSE", tool="SIFT"
        )
    if not candidate:
        return output(first, first, "SIFT_UNSOLVED", tool="X")
    a, b = [r["d"] for r in x["C"][0]["scores"]["V-held"]]
    if a is None or b is None:
        return output(first, first, "INSUFFICIENT_EVIDENCE", verified=False, tool="X")
    if not all(map(math.isfinite, (a, b))):
        raise ValueError("Invalid comparison score")
    swap = b < a
    return output(
        first,
        candidate if swap else first,
        "SWAP" if swap else "KEEP",
        min(a, b),
        gap=abs(a - b),
        verified=True,
        tool="SIFT" if swap else "X",
    )


def policies(frame, other, tau):
    if frame["five"][0]["half"] >= 0:
        return {"B0": rerank(frame, "B0"), "checker": rerank(frame, "V-common")}
    ans = {name: rerank(frame, name) for name in GEOMETRY + VISION}
    ans["B/always"] = refuse(frame, "always", tau)
    for name in REJECT:
        ans["B/" + name] = refuse(frame, name, tau)
        ans["all/" + name] = refuse(frame, name, tau, "all")
    ans["B/missing"] = refuse(frame, "V-held", tau, "missing")
    ans["10m/A"] = rerank(frame, "V-held", 1)
    ans["10m/B"] = refuse(frame, "V-held", tau, clip=1)
    if other:
        ans.update(
            {"C/" + k: second(frame, other, k) for k in ("same", "fallback", "compare")}
        )
    return ans


def apply(features, tau):
    result = {}
    for tag, queries in features.items():
        other = features.get(tag[:-1] + "SIFT") if tag.endswith("_X") else None
        result[tag] = {}
        for q, frame in queries.items():
            start = perf_counter()
            plans = policies(frame, other[q] if other else None, tau)
            result[tag][q] = dict(plans=plans, selection_s=perf_counter() - start)
    return result


def response_fields(plan, strategy):
    """Interpret an archived plan without changing its selected rank or rejection.

    'verified' in the archive signals a computed comparison. Only a decision
    with a threshold or an explicit refusal can have a gate outcome.
    """
    reason = plan["reason"]
    allowed = bool(plan["rank"])
    rejected = plan["rejected"]
    if allowed and rejected:
        raise ValueError("A rejected estimate cannot be returned")
    tested = reason in ("VERIFIED", "ABOVE_THRESHOLD") and plan["tau"] is not None
    if tested and (plan["d"] is None or (plan["d"] > plan["tau"]) != rejected):
        raise ValueError("Inconsistent gate result")
    executed = tested or rejected
    # B0 uses a constant zero only to apply the original tie-break key.
    scored = plan["d"] is not None and not (reason == "SELECTED" and strategy == "B0")
    evidence = False if reason == "INSUFFICIENT_EVIDENCE" else True if scored else None
    if rejected:
        status = legacy = "REJECTED"
    elif not allowed:
        status = legacy = "NO_POSE"
    else:
        legacy = "VERIFIED_RETURN" if plan["verified"] else "UNVERIFIED_RETURN"
        status = "GATE_PASSED_RETURN" if tested else (
            "SCORED_RETURN" if scored else "UNVERIFIED_RETURN"
        )
    return dict(
        schema_version=2,
        status=status,
        legacy_status=legacy,
        has_solution=bool(plan["original"] or allowed),
        evidence_sufficient=evidence,
        scored=scored,
        gate_executed=executed,
        gate_passed=not rejected if executed else None,
        return_allowed=allowed,
    )
