"""Real CPU second-tool calls after historical X. No precomputed SIFT at inference."""

import gzip
import json

from scripts.phase12.runtime import read, write, sha, files, now
from .paths import R, OLD, conditions, inputs, old_root
from .deploy import trigger
from .verify import validate
from .recover import expect


def trial(out, batch, desc, var):
    tag = desc + "_" + var
    folder = R / "restore_001" / batch / (tag if batch == "icl" else "hall")
    validate(folder)
    data = read(folder / "candidates.json")[tag + "_X"]
    source = out / "X"
    (source / "pnp").mkdir(parents=True)
    x = {}
    with gzip.open(folder / "pnp/support.jsonl.gz", "rt") as raw:
        supports = [json.loads(line)[0] for line in raw]
    with gzip.open(source / "pnp/support.jsonl.gz", "wt") as dest:
        for q, five in sorted(data.items()):
            for r in five:
                dest.write(
                    json.dumps(
                        [supports[r["slot"]]], separators=(",", ":"), allow_nan=False
                    )
                    + "\n"
                )
                r["slot"] = len(x)
                x[q, r["g"]] = r
    parent = old_root(batch, desc, var)
    rank = parent / "rank" if batch == "icl" else parent / "rank" / desc / var
    ranks = read(rank / "ranks.json")
    write(source / "selected.json", data)
    decisions = {}
    for rule in ("fallback", "compare"):
        actual, _ = trigger(out, rule, inputs(batch), ranks, tag, data, (source, x))
        decisions[rule] = actual
    write(
        out / "seal.json",
        dict(
            time=now(),
            files=files(out),
            rank=sha(rank / "ranks.json"),
            x=sha(folder / "receipt.json"),
        ),
    )
    return decisions


def check(out, batch, tag):
    sealed = read(out / "seal.json")
    expect(
        all(sha(out / k) == v for k, v in sealed["files"].items()),
        "trigger output drift",
    )
    old = read(R / "old_blind_001" / (batch + ".json"))["decisions"][tag + "_X"]
    ref = read(
        R
        / "restore_001"
        / batch
        / (tag if batch == "icl" else "hall")
        / "candidates.json"
    )[tag + "_SIFT"]
    result = {}
    for rule in ("fallback", "compare"):
        d = out / ("trigger_" + rule)
        actual = read(d / "result.json")
        expect(set(actual["decisions"]) == set(old), "trigger coverage")
        for q, item in actual["decisions"].items():
            expect(
                item["plan"] == old[q]["plans"]["C/" + rule], ("trigger mismatch", q)
            )
        if actual["pairs"]:
            for pair, item in zip(
                actual["pairs"], read(d / "SIFT/pairs.json"), strict=True
            ):
                q, g = pair
                candidate = next(r for r in ref[q] if r["g"] == g)
                expect(
                    all(
                        item.get(k) == candidate.get(k)
                        for k in (
                            "q",
                            "g",
                            "points_sha",
                            "support_sha",
                            "status",
                            "estimate_c2w",
                            "ransac_inliers",
                            "inliers",
                            "median_px",
                        )
                    ),
                    "different solver",
                )
        else:
            expect(
                read(d / "SIFT/empty.json")["status"] == "NOT_TRIGGERED",
                "unrecorded empty trigger",
            )
        result[rule] = dict(
            seconds=actual["seconds"],
            local_s=actual["local_s"],
            triggered=actual["triggered"],
            pairs=len(actual["pairs"]),
            sha=sha(d / "result.json"),
        )
    return result


if __name__ == "__main__":
    import sys

    root = R / sys.argv[1]
    for batch in OLD:
        for desc, var in conditions(batch):
            out = root / batch / (desc + "_" + var)
            if not out.exists():
                trial(out, batch, desc, var)
            print(batch, desc, var, check(out, batch, desc + "_" + var), flush=True)
