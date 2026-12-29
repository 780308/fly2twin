"""Export only anonymous arrays, bind the two visual dependencies, then join by slot."""

import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from scripts.phase12.runtime import read, write, sha, files, now, fingerprint
from scripts.phase15.replay import ordered
from scripts.phase16.gallery import K
from scripts.phase16.gallery_sandbox import run_isolated
from .paths import R, inputs
from .recover import DETAIL, expect, winner


def validate(source):
    rec = read(source / "receipt.json")
    actual = files(source)
    actual.pop("receipt.json")
    expect(actual == rec["files"], "stage digest mismatch")
    return rec


def mounts(scene, arrays, external):
    items = {
        "/input/scene/scene.usda": Path(__file__).with_name("visual.usda"),
        "/input/arrays.npz": arrays,
    }
    for name in ("survey_visual.usdc", "appearance.png"):
        items["/input/scene/" + name] = scene / name
    if external:
        for name in ("libphase17_vlfeat.so", "src/vlfeat/bin/glnxa64/libvl.so"):
            items["/input/" + name] = R / "components" / name
    return items


def evaluate(
    source, out, p, *, external=True, save=True, mode="full", isolation=run_isolated
):
    rec = validate(source)
    bank = read(source / "candidates.json")
    names = sorted(next(iter(bank.values())))
    for q in names:
        expect(rec["queries"][q] == sha(p["query"] / "rgb" / (q + ".png")), q)
    rng = np.random.default_rng(918286)
    rng.shuffle(names)
    with gzip.open(source / "pnp/support.jsonl.gz", "rt") as f:
        detail = [json.loads(line) for line in f]
    rows = []
    links = {}
    look = {}
    assignments = {}

    def render_id(q, r):
        slot = r["slot"]
        h = r["half"]
        if (slot, h) not in look:
            fit = detail[slot][h + 1]
            expect(
                fingerprint({k: fit[k] for k in DETAIL}) == r["support_sha"]
                and fit["estimate_c2w"] == r["estimate_c2w"],
                "support mismatch",
            )
            used = set(fit["initial"]) | set(fit["final"])
            look[slot, h] = len(rows)
            rows.append(
                (
                    names.index(q),
                    r["estimate_c2w"],
                    fit["xy"],
                    [k in used for k in fit["valid"]],
                )
            )
        return look[slot, h]

    def link(q, selected, half=-1):
        if not selected:
            return None
        ids = tuple(render_id(q, r) for r in selected)
        return links.setdefault((ids, half), len(links))

    for tag, queries in bank.items():
        assignments[tag] = {}
        for q, five in queries.items():
            b = winner(five)
            solved = [r for r in five if r["status"] == "SOLVED"]
            h = five[0]["half"]
            use_a = mode in ("full", "a")
            use_b = (
                mode in ("full", "b", "single")
                and h == -1
                and (mode != "single" or len(solved) == 1)
            )
            job = dict(
                A=link(q, solved, h) if use_a else None,
                B=link(q, [b]) if b and use_b else None,
                C=None,
            )
            if (
                b
                and tag.endswith("_X")
                and tag[:-1] + "SIFT" in bank
                and mode in ("full", "cross")
            ):
                other = bank[tag[:-1] + "SIFT"][q][b["rank"] - 1]
                expect(b["g"] == other["g"], "reference mismatch")
                if other["status"] == "SOLVED":
                    job["C"] = link(q, [b, other])
            assignments[tag][q] = job
    out.mkdir(parents=True, exist_ok=False)
    index = np.arange(len(rows))
    rng.shuffle(index)
    reverse = np.argsort(index)
    groups = np.full((len(links), 5), -1, int)
    half = np.full(len(links), -1, int)
    for (ids, h), i in links.items():
        groups[i, : len(ids)] = reverse[list(ids)]
        half[i] = h
    perm = [rows[i] for i in index]
    write(
        out / "join.json",
        dict(
            names=names,
            assignments=assignments,
            renders=[[slot, h, int(reverse[i])] for (slot, h), i in look.items()],
        ),
    )
    if rows:
        np.savez(
            out / "arrays.npz",
            rgb=ordered(p["query"], names),
            K=K,
            indices=[a[0] for a in perm],
            poses=[a[1] for a in perm],
            uv=np.concatenate([a[2] for a in perm]),
            is_fit=np.concatenate([a[3] for a in perm]),
            offsets=np.cumsum([0] + [len(a[2]) for a in perm]),
            groups=groups,
            half=half,
            save=save,
            external=external,
        )
        isolation(
            out / "blind",
            "scripts.phase17.worker",
            [],
            mounts(p["scene"], out / "arrays.npz", external),
        )
        result = read(out / "blind/values.json")
        print(
            out,
            len(rows),
            "renders",
            len(groups),
            "comparisons",
            round(result["total_s"], 2),
            "s",
            flush=True,
        )
    else:
        result = {"renders": {}, "comparisons": {}}
        write(
            out / "empty.json",
            dict(reason="NO_ELIGIBLE_POSE", time=now(), queries=len(names)),
        )
    public = {}
    for tag, queries in bank.items():
        public[tag] = {}
        for q, five in queries.items():
            for r in five:
                key = r["slot"], r["half"]
                if key in look:
                    j = int(reverse[look[key]])
                    r.update(render_id=j, render=result["renders"][str(j)])
            public[tag][q] = dict(
                five=five,
                **{
                    k: result["comparisons"][str(i)] if i is not None else None
                    for k, i in assignments[tag][q].items()
                },
            )
    write(out / "features.json", public)
    write(
        out / "receipt.json",
        dict(time=now(), input=sha(source / "receipt.json"), files=files(out)),
    )
    return public


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("run")
    args = ap.parse_args()
    for batch in ("confirm", "icl", "dev"):
        for source in sorted((R / args.source / batch).iterdir()):
            evaluate(source, R / args.run / batch / source.name, inputs(batch))
