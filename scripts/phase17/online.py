"""Current five only. Never feed a cached score, ground truth, or W to a worker."""

import gzip
import json
from time import perf_counter
import numpy as np
from scripts.phase12.runtime import read, write, now, sha, files, fingerprint
from scripts.phase16.gallery import K
from scripts.phase16.pairs import match
from scripts.phase16.ledger import verify
from .recover import DETAIL, expect, roster, winner
from .sandbox import isolated


def localize(folder, p, tool, requested):
    start = perf_counter()
    folder.mkdir(parents=True, exist_ok=False)
    if not requested:
        write(folder / "empty.json", dict(status="NOT_TRIGGERED", n=0, time=now()))
        return {}
    cams, manifest = roster(p)
    md = match(
        folder / "match", "opaque", "rgb", p["query"], p["local"], "A", tool, requested
    )
    receipt = verify(md)
    idx = read(md / "index.json")
    with np.load(md / "matches.npz", allow_pickle=False) as data:
        points, counts, slots = [data[k] for k in ("points", "counts", "slots")]
    names = idx["g"]
    expect([(v["q"], v["g"]) for v in idx["pairs"]] == requested, "pair IDs")
    expect([names[i] for i in slots] == [g for q, g in requested], "pair slots")
    np.savez(
        folder / "arrays.npz",
        points=points,
        counts=counts,
        slots=slots,
        K=K,
        halves=np.zeros(len(counts), bool),
        poses=[cams[g] for g in names],
        z=np.stack(
            [
                np.load(p["local"] / "z" / (g + ".npy"), allow_pickle=False)
                for g in names
            ]
        ),
    )
    isolated(
        folder / "pnp",
        "scripts.phase17.support",
        [],
        {"/input/arrays.npz": folder / "arrays.npz"},
    )
    bank = {}
    with gzip.open(folder / "pnp/support.jsonl.gz", "rt") as stream:
        for j, (pair, item, line) in enumerate(
            zip(requested, idx["pairs"], stream, strict=True)
        ):
            (fit,) = json.loads(line)
            q, g = pair
            expect(
                item["g_sha"] == manifest[g]["rgb_sha256"]
                and fit["matches"] == counts[j],
                pair,
            )
            r = {k: v for k, v in fit.items() if k not in DETAIL}
            r.update(
                item,
                tool=tool,
                local_rgb="A",
                depth_id="A",
                pose_sha=fingerprint(cams[g]),
                K_sha=fingerprint(K),
                z_sha=manifest[g]["z_sha256"],
                pnp_s=fit["replay_s"],
                half=-1,
                slot=j,
                support_sha=fingerprint({k: fit[k] for k in DETAIL}),
            )
            bank[pair] = r
    write(folder / "pairs.json", list(bank.values()))
    write(
        folder / "receipt.json",
        dict(
            time=now(),
            seconds=perf_counter() - start,
            match=receipt["digest"],
            pairs=len(bank),
            files=files(folder),
        ),
    )
    return bank


def arrange(folder, query, rank, tag, banks):
    """Combine disjoint tool slots. Unrequested pairs can only occur in C audits."""
    folder.mkdir(parents=True, exist_ok=False)
    combined = {}
    offset = 0
    query_ids = sorted(rank["ranking"])
    mapping = []
    with (folder / "support.bin").open("xb") as stream:
        for tool, (src, bank) in banks.items():
            if bank:
                with (src / "pnp/support.jsonl.gz").open("rb") as f:
                    stream.write(f.read())
            rows = {}
            for q in query_ids:
                rows[q] = []
                for i, g in enumerate(rank["ranking"][q][:5]):
                    r = bank.get((q, g))
                    rec = (
                        dict(r, slot=r["slot"] + offset)
                        if r
                        else dict(q=q, g=g, status="NOT_REQUESTED", half=-1, slot=-1)
                    )
                    rows[q].append(
                        dict(rec, rank=i + 1, similarity=rank["scores"][q][i])
                    )
            combined[tag + "_" + tool] = rows
            offset += len(bank)
            mapping.extend([[tool, q, g] for q, g in bank])
    (folder / "pnp").mkdir()
    (folder / "support.bin").rename(folder / "pnp/support.jsonl.gz")
    write(folder / "mapping.json", dict(order=mapping))
    write(folder / "candidates.json", combined)
    write(
        folder / "receipt.json",
        dict(
            time=now(),
            files=files(folder),
            pairs=offset,
            queries={q: sha(query / "rgb" / (q + ".png")) for q in query_ids},
        ),
    )
    return combined


def requests(primary, rule):
    selected = []
    for q, five in primary.items():
        b = winner(five)
        if rule == "fallback" and b is None:
            selected.extend((q, r["g"]) for r in five)
        elif rule == "compare" and b:
            selected.append((q, b["g"]))
    return selected
