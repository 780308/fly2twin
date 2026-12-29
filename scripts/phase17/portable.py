"""Independent reconstruction of all policies from sealed numeric data. Standard library only."""

import gzip
import hashlib
import json
import math
from pathlib import Path
import struct

E = Path(__file__).resolve().parents[2] / "study/phase17/evidence"
BATCHES = ("dev", "confirm", "icl", "room17", "route17")
MAIN = "AlexNet_V11_X"
VIS = ("InLoc", "V-base", "V-common", "V-held", "V-random", "V-all")
GEOM = ("B0", "rank", "median", "fraction", "B-geo", "MeshLoc")
CHECKS = ("count", "median", "fraction", "B-geo") + VIS
CAM = [[420.0, 0.0, 319.5], [0.0, 420.0, 239.5], [0.0, 0.0, 1.0]]


def load(path):
    return json.loads(
        gzip.decompress(path.read_bytes())
        if path.suffix == ".gz"
        else path.read_bytes()
    )


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def fp(data):
    return sha(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    )


def require(ok, context):
    if not ok:
        raise ValueError(context)


def pose(matrix):
    require(
        len(matrix) == 4
        and all(len(row) == 4 and all(map(math.isfinite, row)) for row in matrix)
        and matrix[3] == [0, 0, 0, 1],
        "invalid c2w",
    )
    a, b, c = [v[:3] for v in matrix[:3]]
    det = sum(
        a[i] * (b[(i + 1) % 3] * c[(i + 2) % 3] - b[(i + 2) % 3] * c[(i + 1) % 3])
        for i in range(3)
    )
    require(
        abs(det - 1) < 1e-8
        and all(
            abs(sum(x * y for x, y in zip(u, v)) - (i == j)) < 1e-8
            for i, u in enumerate((a, b, c))
            for j, v in enumerate((a, b, c))
        ),
        "not SO(3)",
    )


def measure(a, b):
    translation = math.sqrt(sum((a[i][3] - b[i][3]) ** 2 for i in range(3)))
    cosine = (sum(a[i][j] * b[i][j] for i in range(3) for j in range(3)) - 1) * 0.5
    angle = math.acos(max(-1.0, min(1.0, cosine))) * 180 / math.pi
    return dict(
        t=translation,
        r=angle,
        strict=translation <= 0.05 and angle <= 5,
        correct=translation <= 0.5 and angle <= 30,
        severe=translation > 1 or angle > 60,
    )


def match_error(computed, saved):
    if computed is None:
        require(saved is None, "unexpected scored return")
        return
    require(
        saved is not None
        and all(computed[k] == saved[k] for k in ("correct", "strict", "severe"))
        and abs(computed["r"] - saved["r"]) < 1e-8
        and abs(computed["t"] - saved["t"]) < 1e-10,
        "error mismatch",
    )


def validate_fit(r, ref, query_sha, original):
    v, i, f = r["indices"]
    require(
        fp(r["indices"]) == r["indices_digest"]
        and sha(struct.pack("<%di" % len(v), *v)) == r["index_sha"],
        "changed support indices",
    )
    require(
        v == sorted(set(v))
        and (not v or 0 <= v[0] <= v[-1] < original["matches"])
        and len(set(i)) == len(i)
        and len(set(f)) == len(f)
        and set(i + f) <= set(v),
        "invalid support",
    )
    require(
        len(v) == r["depth"] <= r["matches"]
        and len(i) == r.get("ransac_inliers", 0)
        and len(f) == r.get("inliers", 0),
        "inconsistent counts",
    )
    if r["half"] < 0:
        require(
            r["matches"] <= r["raw"]
            and r["K_sha"] == fp(CAM)
            and r["local_rgb"] == r["depth_id"] == "A"
            and r["q_sha"] == query_sha
            and r["pose_sha"] == ref["pose"]
            and r["z_sha"] == ref["z"]
            and r["g_sha"] == ref["rgb"]
            and ref["allowed"],
            "camera/depth/RGB contamination",
        )
    else:
        require(
            r["slot"] == original["slot"]
            and r["matches"] <= original["matches"]
            and set(v) <= set(original["indices"][0]),
            "checker mismatch",
        )
    limit = max(12, len(v) / 4)
    if r["matches"] < 12:
        status = "INSUFFICIENT_MATCHES"
    elif len(v) < 12:
        status = "INSUFFICIENT_DEPTH_MATCHES"
    elif not i:
        status = "RANSAC_FAILED"
    elif len(i) < limit:
        status = "INSUFFICIENT_RANSAC_INLIERS"
    elif len(f) < limit:
        status = "INSUFFICIENT_REFINED_INLIERS"
    else:
        status = "SOLVED"
    require(
        status == r["status"]
        and (status == "SOLVED") == ("estimate_c2w" in r) == ("render" in r),
        "status",
    )
    if "inlier_fraction" in r:
        require(r["inlier_fraction"] == len(f) / len(v), "wrong ratio")
    if status == "SOLVED":
        pose(r["estimate_c2w"])
        require(
            0 <= r["median_px"] <= 3
            and 0 <= r["geo"] <= len(f)
            and 0 <= r["mesh"] <= len(f),
            "fit statistic",
        )
        for m in r["render"]:
            require(
                0
                <= m["all_out"]
                <= m["held"]
                <= m["safe"]
                <= m["base"]
                <= min(m["texture"], m["geometric"])
                <= 4389
                and 0 <= m["far"] <= m["pixels"] <= 640 * 480,
                "invalid visibility accounting",
            )


def check_scope(scope, rows, clip):
    if not rows:
        require(scope is None, "unexpected evidence")
        return
    scores = scope[clip]["scores"]
    require(
        set(scores) == ({"V-common"} if rows[0]["half"] >= 0 else set(VIS)),
        "missing ablation",
    )
    for method, parts in scores.items():
        require(len(rows) == len(parts), "missing score")
        for r, p in zip(rows, parts):
            measured = r["render"][clip]
            n, c, d = p["n"], p["cells"], p["d"]
            require(
                0 <= c <= min(16, n)
                and (d is not None) == (n >= 32 and c >= 4)
                and (d is None or math.isfinite(d) and d >= 0),
                "coverage gate",
            )
            if method == "V-base":
                require(n == measured["base"], "base count")
            elif method != "InLoc":
                require(
                    n <= measured["safe"]
                    and p["mask"] == parts[0]["mask"]
                    and n == parts[0]["n"]
                    and c == parts[0]["cells"],
                    "unequal support",
                )
    if "V-held" in scores:
        for j, r in enumerate(rows):
            a, b, c, d = [
                scores[k][j] for k in ("V-common", "V-held", "V-all", "V-random")
            ]
            require(
                c["n"] <= b["n"] <= a["n"]
                and (d["n"], d["cells"]) == (b["n"], b["cells"])
                and b["n"] <= r["render"][clip]["held"],
                "exclusion mismatch",
            )


def criterion(r, name):
    return {
        "rank": r["rank"],
        "B0": 0,
        "count": -r["inliers"],
        "median": r["median_px"],
        "fraction": -r["inlier_fraction"],
        "MeshLoc": -r["mesh"],
        "B-geo": -r["geo"],
    }[name]


def tie(r):
    return (-r["inliers"], r["median_px"], r["rank"])


def solutions(five):
    require(
        len(five) == 5
        and len(set(r["g"] for r in five)) == 5
        and sorted(r["rank"] for r in five) == [1, 2, 3, 4, 5],
        "incomplete five",
    )
    return sorted((r for r in five if r["status"] == "SOLVED"), key=lambda r: r["rank"])


def compute(frame, other, tau):
    rows = solutions(frame["five"])
    first = min(rows, key=tie, default=None)
    base = first["rank"] if first else 0
    plans = {}

    def put(
        name,
        rank,
        reason,
        *,
        d=None,
        gap=None,
        tool=None,
        verified=None,
        rejected=False,
        threshold=None,
    ):
        plans[name] = dict(
            original=base,
            rank=rank,
            reason=reason,
            d=d,
            tau=threshold,
            gap=gap,
            tool=tool,
            verified=verified,
            rejected=rejected,
        )

    checker = frame["five"][0]["half"] >= 0
    if other:
        sift = solutions(other["five"])
        same = next((r for r in sift if first and r["g"] == first["g"]), None)
    for clip in (0, 1):
        check_scope(frame["A"], rows, clip)
        check_scope(frame["B"], [] if checker or not first else [first], clip)
        check_scope(frame["C"], [first, same] if other and same else [], clip)
    for key in ("B0", "checker") if checker else GEOM + VIS + ("10m/A",):
        if not rows:
            put(key, 0, "NO_POSE")
            continue
        method = {"10m/A": "V-held", "checker": "V-common"}.get(key, key)
        if method in GEOM:
            ds = [criterion(r, method) for r in rows]
        else:
            ds = [
                entry["d"]
                for entry in frame["A"][int(key == "10m/A")]["scores"][method]
            ]
        if None in ds:
            put(key, base, "INSUFFICIENT_EVIDENCE", verified=False)
        else:
            ordered = sorted((d, tie(r)) for d, r in zip(ds, rows))
            best, choice = ordered[0]
            put(
                key,
                choice[2],
                "SELECTED" if method in GEOM else "VERIFIED",
                d=best,
                gap=ordered[1][0] - best if len(ordered) > 1 else None,
                verified=None if method in GEOM else True,
            )
    if checker:
        return plans
    for key in ["B/always", "B/missing", "10m/B"] + [
        scope + "/" + k for k in CHECKS for scope in ("B", "all")
    ]:
        scope, method = key.split("/")
        if key in ("B/missing", "10m/B"):
            method = "V-held"
        threshold = tau.get(method)
        if not first:
            put(key, 0, "NO_POSE", threshold=threshold)
        elif scope != "all" and len(rows) > 1:
            put(key, base, "NOT_TRIGGERED", threshold=threshold)
        elif method == "always":
            put(key, 0, "REJECT_SINGLE", rejected=True)
        else:
            d = (
                frame["B"][int(key == "10m/B")]["scores"][method][0]["d"]
                if method in VIS
                else criterion(first, method)
            )
            if d is None:
                drop = key == "B/missing"
                put(
                    key,
                    0 if drop else base,
                    "INSUFFICIENT_EVIDENCE",
                    rejected=drop,
                    verified=False,
                    threshold=threshold,
                )
            elif threshold is None:
                put(key, base, "UNCALIBRATED", d=d, verified=False)
            elif d > threshold:
                put(
                    key,
                    0,
                    "ABOVE_THRESHOLD",
                    d=d,
                    threshold=threshold,
                    rejected=True,
                    verified=True,
                )
            else:
                put(key, base, "VERIFIED", d=d, threshold=threshold, verified=True)
    if other:
        s = min(sift, key=tie, default=None)
        put(
            "C/fallback",
            base or (s["rank"] if s else 0),
            "X_SOLVED" if base else ("FALLBACK" if s else "NO_POSE"),
            tool="X" if base else "SIFT",
        )
        put(
            "C/same",
            base if same else 0,
            "SAME_REFERENCE" if same else "NO_POSE",
            tool="SIFT" if base else "X",
        )
        if not same:
            put("C/compare", base, "SIFT_UNSOLVED" if base else "NO_POSE", tool="X")
        else:
            x, y = (p["d"] for p in frame["C"][0]["scores"]["V-held"])
            if x is None or y is None:
                put(
                    "C/compare", base, "INSUFFICIENT_EVIDENCE", tool="X", verified=False
                )
            else:
                put(
                    "C/compare",
                    base,
                    "SWAP" if y < x else "KEEP",
                    d=min(x, y),
                    gap=abs(y - x),
                    tool="SIFT" if y < x else "X",
                    verified=True,
                )
    return plans


def batch_data(batch):
    blind = load(E / "blind" / (batch + ".json.gz"))
    labels = load(E / "truth" / (batch + ".json.gz"))
    return blind, labels


def validate_batch(batch, blind, labels, tau):
    gt = labels["gt"]
    bank = blind["groups"]
    expected = {
        d + "_" + v + "_" + t
        for d, v in load(E / "development.json")["conditions"][batch]
        for t in ["X", "SIFT"]
    }
    if batch in ("dev", "icl"):
        expected.update({MAIN + "_half0", MAIN + "_half1"})
    require(
        blind["batch"] == batch and set(bank) == set(labels["results"]) == expected,
        "wrong batch or conditions",
    )
    require(
        len(gt) == 40 and len(blind["refs"]) == 96 and set(gt) == set(blind["queries"]),
        "roster",
    )
    allowed = {g for g, r in blind["refs"].items() if r["allowed"]}
    for matrix in gt.values():
        pose(matrix)
    results = {}
    for tag, group in bank.items():
        desc, var, tool, *suffix = tag.split("_")
        other = (
            bank.get(desc + "_" + var + "_SIFT") if tool == "X" and not suffix else None
        )
        rk = blind["rankings"][desc + "_" + var]
        require(
            set(rk["active"]) == allowed
            and set(group) == set(gt) == set(rk["data"]) == set(labels["results"][tag]),
            "wrong retrieval population",
        )
        results[tag] = {}
        for q, frame in group.items():
            top = rk["data"][q]
            require(
                len(top) == 5
                and all(g in allowed and math.isfinite(score) for g, score in top)
                and top == sorted(top, key=lambda row: -row[1]),
                "invalid ranking",
            )
            estimates = {}
            for r in frame["five"]:
                rank = r["rank"]
                g = r["g"]
                require(
                    r["q"] == q
                    and r["tool"] == tool
                    and top[rank - 1] == [g, r["similarity"]]
                    and r["half"] == (int(suffix[0][-1]) if suffix else -1),
                    "rank binding",
                )
                original = bank[MAIN][q]["five"][rank - 1] if suffix else r
                validate_fit(r, blind["refs"][g], blind["queries"][q], original)
                estimates[rank] = r.get("estimate_c2w")
            plans = compute(frame, other[q] if other else None, tau)
            require(
                plans == frame["plans"],
                (
                    "false policy",
                    batch,
                    tag,
                    q,
                    [k for k, v in plans.items() if frame["plans"].get(k) != v],
                ),
            )
            saved = labels["results"][tag][q]
            candidates = [
                measure(estimates[j], gt[q]) if estimates[j] else None
                for j in range(1, 6)
            ]
            for a, b in zip(candidates, saved["candidates"], strict=True):
                match_error(a, b)
            methods = {}
            require(set(plans) == set(saved["methods"]), "method roster")
            for method, plan in plans.items():
                index = plan["rank"]
                chosen = (
                    next(r for r in other[q]["five"] if r["rank"] == index)[
                        "estimate_c2w"
                    ]
                    if index and plan["tool"] == "SIFT"
                    else estimates.get(index)
                )
                require(
                    bool(index) == bool(chosen) and not (index and plan["rejected"]),
                    "invalid pose",
                )
                result = measure(chosen, gt[q]) if index else None
                match_error(result, saved["methods"][method])
                methods[method] = result
            results[tag][q] = dict(candidates=candidates, methods=methods)
    return results
