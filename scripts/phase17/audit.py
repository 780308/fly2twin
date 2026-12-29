"""Truth-free direct/replay equivalence and blind-batch authorization."""

from scripts.phase12.runtime import read, sha, files, fingerprint
from scripts.phase16.ledger import verify
from .paths import R, E
from .policy import apply
from .verify import validate
from .recover import expect


def invariant(frame):
    def drop_times(v):
        if isinstance(v, dict):
            return {
                k: drop_times(a)
                for k, a in v.items()
                if not k.endswith("_s") and k != "seconds"
            }
        if isinstance(v, list):
            return [drop_times(a) for a in v]
        return v

    fields = (
        "rank",
        "q",
        "g",
        "tool",
        "similarity",
        "points_sha",
        "index_sha",
        "support_sha",
        "matches",
        "depth",
        "status",
        "inliers",
        "ransac_inliers",
        "inlier_fraction",
        "median_px",
        "estimate_c2w",
        "geo",
        "mesh",
        "render",
        "raw",
        "z_sha",
        "pose_sha",
        "q_sha",
        "g_sha",
    )
    return drop_times(
        dict(
            five=[{k: r.get(k) for k in fields} for r in frame["five"]],
            A=frame["A"],
            B=frame["B"],
            C=frame["C"],
        )
    )


def signatures(features, decisions):
    return {
        tag: {
            q: fingerprint([invariant(frame), decisions[tag][q]["plans"]])
            for q, frame in group.items()
        }
        for tag, group in features.items()
    }


def direct(root):
    doc = root.with_suffix(".launch.json")
    report = read(doc)
    expect(
        report["status"] == "complete"
        and report["exit"] == 0
        and files(root) == report["products"],
        root,
    )
    parents = report["parents"]
    params = parents["parameters"]
    expect(params["research"] and params["tool"] == "X", "incomplete protocol")
    tag = params["descriptor"] + "_" + params["variant"]
    rank = read(root / "rank/ranks.json")
    meta = verify(root / "rank")["parents"]["params"]
    gallery = read(root / "gallery/receipt.json")
    expect(
        rank["active"] == gallery["candidate_gallery_ids"]
        and len(rank["ranking"]) == 40
        and gallery["total"] == 96
        and gallery["status"] == "PASS"
        and (rank["descriptor"], rank["variant"])
        == (params["descriptor"], params["variant"]),
        "wrong rank identity",
    )
    for folder in ("pool", "visual", "X", "SIFT"):
        validate(root / folder)
    features = read(root / "visual/features.json")
    decisions = read(root / "decisions.json")
    expect(
        set(features) == set(decisions) == {tag + "_X", tag + "_SIFT"},
        "incomplete arms",
    )
    for tool in ("X", "SIFT"):
        key = tag + "_" + tool
        verify(root / tool / "match")
        rows = read(root / tool / "pairs.json")
        by_pair = {(r["q"], r["g"]): r for r in rows}
        expect(len(by_pair) == len(rows) == 200, "incomplete local fits")
        expect(set(features[key]) == set(rank["ranking"]), "query drift")
        for q, f in features[key].items():
            five = f["five"]
            expect(
                [r["g"] for r in five] == rank["ranking"][q][:5]
                and [r["similarity"] for r in five] == rank["scores"][q][:5],
                "top changed",
            )
            for r in five:
                g = r["g"]
                orig = by_pair[q, g]
                expect(
                    r["status"] != "NOT_REQUESTED"
                    and r["tool"] == tool
                    and r["q_sha"]
                    == meta["q"][q]
                    == parents["data"][f"/input/query/rgb/{q}.png"]
                    and r["g_sha"] == parents["data"][f"/input/local/rgb/{g}.png"]
                    and r["z_sha"] == parents["data"][f"/input/local/z/{g}.npy"]
                    and all(r[k] == v for k, v in orig.items() if k != "slot"),
                    "unbound record",
                )
                expect(
                    ("render" in r) == (r["status"] == "SOLVED"), "unrendered solution"
                )
    tau = read(E / "tau.json")["tau"]
    replay = apply(features, tau)
    for key, group in replay.items():
        for q, item in group.items():
            expect(item["plans"] == decisions[key][q]["plans"], "policy drift")
    for name in ("fallback", "compare"):
        tr = read(root / ("trigger_" + name) / "result.json")
        expected = []
        for q, frame in features[tag + "_X"].items():
            plans = decisions[tag + "_X"][q]["plans"]
            expect(
                tr["decisions"][q]["plan"] == plans["C/" + name],
                "trigger decision drift",
            )
            j = plans["B0"]["rank"]
            if j and name == "compare":
                expected.append([q, frame["five"][j - 1]["g"]])
            if not j and name == "fallback":
                expected.extend([[q, r["g"]] for r in frame["five"]])
        expect(tr["pairs"] == expected, "trigger roster")
        d = root / ("trigger_" + name) / "SIFT"
        if expected:
            validate(d)
            for pair, r in zip(expected, read(d / "pairs.json"), strict=True):
                q, g = pair
                other = next(
                    v for v in features[tag + "_SIFT"][q]["five"] if v["g"] == g
                )
                expect(
                    all(
                        r.get(k) == other.get(k)
                        for k in (
                            "q",
                            "g",
                            "points_sha",
                            "index_sha",
                            "support_sha",
                            "status",
                            "estimate_c2w",
                            "median_px",
                            "inliers",
                        )
                    ),
                    "trigger mismatch",
                )
        else:
            expect(
                read(d / "empty.json")["status"] == "NOT_TRIGGERED",
                "missing trigger receipt",
            )
    return dict(
        launch=sha(doc),
        blind=sha(root / "blind.json"),
        decision=sha(root / "decisions.json"),
        signatures=signatures(features, decisions),
        rank=fingerprint(rank["ranking"]),
        scores=fingerprint(rank["scores"]),
        inputs=fingerprint(parents["data"]),
    )


def history(batch, run):
    root = R / "deploy" / run
    audited = direct(root)
    keys = audited["signatures"]
    old = {}
    for folder in (R / "visual_001" / batch).iterdir():
        old.update(
            {k: v for k, v in read(folder / "features.json").items() if k in keys}
        )
    reference = read(R / "old_blind_001" / (batch + ".json"))["decisions"]
    expect(signatures(old, reference) == keys, "Difference from frozen replay")
    print(run, "EXACT", len(keys) * 40, "query arms,", len(keys) * 200, "candidates")
    return audited


if __name__ == "__main__":
    import sys
    from scripts.phase12.runtime import write

    batch, run = sys.argv[1:]
    result = history(batch, run)
    write(R / "audits" / (run + ".json"), result)
