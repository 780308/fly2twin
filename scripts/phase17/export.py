"""Publish small, separately sealed numeric records after truth-side scoring."""

import argparse
import gzip
import json
from scripts.phase12.runtime import sha, read, fingerprint
from .paths import E, R, OLD, NEW, conditions, old_root, inputs
from .verify import validate
from .recover import expect, DETAIL
from .confirm import EVALUATED, SEALED


def save(path, body):
    path.parent.mkdir(exist_ok=True, parents=True)
    blob = json.dumps(
        body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    if path.exists():
        if gzip.decompress(path.read_bytes()) != blob:
            raise ValueError(f"Numeric record changed: {path}")
    else:
        path.write_bytes(gzip.compress(blob, compresslevel=6, mtime=0))


def old_sources(batch):
    out = R / "old_blind_001"
    seal = read(out / "seal.json")
    expect(
        sha(out / (batch + ".json")) == seal["files"][batch + ".json"],
        "old blind digest",
    )
    d = read(out / (batch + ".json"))
    for folder in sorted((R / "visual_001" / batch).iterdir()):
        expect(sha(folder / "receipt.json") == d["parents"][folder.name], "old parent")
        yield (
            folder,
            R / "restore_001" / batch / folder.name,
            d["decisions"],
            sha(out / "seal.json"),
        )


def new_sources(batch):
    seal = read(SEALED / "seal.json")
    expect(
        read(EVALUATED / "seal.json")["blind"] == sha(SEALED / "seal.json"),
        "not released",
    )
    for desc, var in conditions(batch):
        folder = R / "deploy" / f"{batch}_{desc}_{var}_001"
        ref = seal["jobs"][folder.name]
        expect(
            sha(folder / "decisions.json") == ref["decision"]
            and sha(folder.with_suffix(".launch.json")) == ref["launch"],
            "decision or launch differs from sealed digest",
        )
        yield (
            folder / "visual",
            folder / "pool",
            read(folder / "decisions.json"),
            ref["launch"],
        )


def capture(batch):
    old = batch in OLD
    p = inputs(batch)
    manifest = read(p["local"] / "manifest.json")
    refs = {
        r["id"]: dict(
            rgb=r["rgb_sha256"], z=r["z_sha256"], allowed=r["status"] == "PASS"
        )
        for r in manifest["frames"]
    }
    for r in read(p["cameras"])["frames"]:
        refs[r["id"]]["pose"] = fingerprint(r["c2w"])
    source = dict(
        batch=batch,
        assets=manifest["model"],
        refs=refs,
        cameras=sha(p["cameras"]),
        parents={},
        rankings={},
        queries={},
        groups={},
    )
    for visual, pool, decisions, seal in (old_sources if old else new_sources)(batch):
        v = validate(visual)
        raw = validate(pool)
        expect(v["input"] == sha(pool / "receipt.json"), "unbound visual source")
        with gzip.open(pool / "pnp/support.jsonl.gz", "rt") as stream:
            supports = [json.loads(line) for line in stream]
        name = pool.name if old else pool.parent.name
        source["parents"][name] = dict(
            seal=seal,
            visual=sha(visual / "receipt.json"),
            pool=sha(pool / "receipt.json"),
            support=sha(pool / "pnp/support.jsonl.gz"),
        )
        for tag, group in read(visual / "features.json").items():
            expect(tag not in source["groups"], "duplicate condition")
            desc, var, tool, *extra = tag.split("_")
            prefix = desc + "_" + var
            if old:
                root = old_root(batch, desc, var)
                rank = root / "rank" if batch == "icl" else root / "rank" / desc / var
            else:
                rank = pool.parent / "rank"
            rk = read(rank / "ranks.json")
            source["rankings"][prefix] = dict(
                sha=sha(rank / "ranks.json"),
                active=rk["active"],
                data={
                    q: list(zip(rk["ranking"][q][:5], rk["scores"][q][:5]))
                    for q in sorted(group)
                },
            )
            for q, frame in group.items():
                expect(
                    raw["queries"][q]
                    == source["queries"].setdefault(q, raw["queries"][q]),
                    "query drift",
                )
                frame.update(decisions[tag][q])
                for r in frame["five"]:
                    sup = supports[r["slot"]][r["half"] + 1]
                    expect(
                        r["support_sha"] == fingerprint({k: sup[k] for k in DETAIL}),
                        "wrong support",
                    )
                    # Original indices refer to the post-filter match list, including in checker re-solves.
                    r["indices"] = [sup[k] for k in ("valid", "initial", "final")]
                    r["indices_digest"] = fingerprint(r["indices"])
                    r["q"] = q
                    r["tool"] = tool
                    r["source"] = name
                    for k in ("scene", "split", "model", "code_sha", "params_sha"):
                        r.pop(k, None)
            source["groups"][tag] = group
    out = R / "old_eval_001" if old else EVALUATED
    expect(
        sha(out / (batch + ".json"))
        == read(out / "seal.json")["files"][batch + ".json"],
        "score changed",
    )
    gt = read(out / (batch + ".json"))
    save(E / "blind" / (batch + ".json.gz"), source)
    save(E / "truth" / (batch + ".json.gz"), gt)
    print(
        batch,
        len(source["groups"]),
        "groups",
        len(source["queries"]),
        "queries",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["old", "new"])
    args = parser.parse_args()
    for batch in OLD if args.split == "old" else NEW:
        capture(batch)
