"""Read-only outer exporter. No W, query pose, depth, or score is loaded."""

import argparse
import gzip
import json
from hashlib import sha256
import numpy as np
from scripts.phase12.runtime import read, write, sha, fingerprint, files, now
from scripts.phase15.replay import filter_native
from scripts.phase16.gallery_sandbox import run_isolated
from scripts.phase16.ledger import verify
from scripts.phase16.gallery import K, manifest_cameras, manifest_rows
from .paths import E, R, WORK, conditions, inputs, old_root

NUMERIC = ("estimate_c2w", "median_px", "inlier_fraction")
COUNTS = ("matches", "depth", "index_sha", "status", "inliers", "ransac_inliers")
DETAIL = ("valid", "initial", "final", "xy")


def expect(ok, what):
    if not ok:
        raise ValueError(what)


def key0(r):
    return (-r["inliers"], r["median_px"], r["rank"])


def winner(five):
    return min((r for r in five if r["status"] == "SOLVED"), key=key0, default=None)


def check_fit(original, replay):
    for key in COUNTS + NUMERIC:
        if key in NUMERIC and key in original:
            np.testing.assert_allclose(original[key], replay[key], rtol=0, atol=1e-9)
        else:
            expect(
                original.get(key) == replay.get(key),
                (key, original.get(key), replay.get(key)),
            )
    return max(
        (
            float(np.abs(np.array(original[k]) - replay[k]).max())
            for k in NUMERIC
            if k in original
        ),
        default=0.0,
    )


def checked_shard(folder, requested, tool, calib, manifest, camera_sha, query_hash):
    md, sd = folder / "match", folder / "solve"
    mr, sr = verify(md), verify(sd)
    mp, sp = [v["parents"]["params"] for v in (mr, sr)]
    idx = read(md / "index.json")
    seal = read(sd / "sealed.json")
    expect(
        sp["match"] == mr["digest"]
        and sp["match_identity"] == mr["identity"]
        and sp["poses"] == camera_sha
        and sp["tool"] == mp["tool"] == tool
        and sp["depth"] == mp["local_rgb"] == "A"
        and seal["matches"] == idx["output"] == sha(md / "matches.npz")
        and seal["candidates"] == sha(sd / "pairs.json")
        and sha(md / "pixels/result") == idx["raw"],
        folder,
    )
    bank = read(sd / "pairs.json")
    with np.load(md / "matches.npz", allow_pickle=False) as data:
        raw, counts, slots = [data[k] for k in ("points", "counts", "slots")]
    with (md / "pixels/result").open("rb") as f:
        native, sizes, times, usage = [np.load(f, allow_pickle=False) for _ in range(4)]
        expect(not f.read(1) and len(native) == sizes.sum(), "native size")
    n = len(bank)
    order = np.asarray(idx["order"])
    expect(
        sorted(order) == list(range(n))
        and len(raw) == counts.sum()
        and n == seal["n"] == len(sizes),
        "order",
    )
    opaque = np.array(
        [(idx["q"].index(r["q"]), idx["g"].index(r["g"])) for r in idx["pairs"]]
    )
    np.testing.assert_array_equal(opaque[order], idx["opaque"])
    np.testing.assert_array_equal(opaque[:, 1], slots)
    parts = np.split(raw, counts.cumsum()[:-1])
    pieces = np.split(native, sizes.cumsum()[:-1])
    result = {}
    for i, (record, r, point, j) in enumerate(
        zip(idx["pairs"], bank, parts, np.argsort(order), strict=True)
    ):
        q, g = r["q"], r["g"]
        expect(
            (q, g) == tuple(mp["requested"][i]) and record.items() <= r.items(),
            "unshuffle",
        )
        if (q, g) not in requested:
            continue
        expect(
            (q, g) not in result
            and r["tool"] == tool
            and r["local_rgb"] == r["depth_id"] == "A"
            and r["q_sha"] == mp["q"][q] == query_hash[q]
            and r["g_sha"] == mp["g"][g] == manifest[g]["rgb_sha256"]
            and r["z_sha"] == sp["z"][g] == manifest[g]["z_sha256"]
            and r["pose_sha"] == fingerprint(calib[g])
            and r["K_sha"] == fingerprint(K)
            and r["native_sha"] == sha256(pieces[j].tobytes()).hexdigest()
            and r["points_sha"] == sha256(point.astype("<f8").tobytes()).hexdigest(),
            (q, g),
        )
        np.testing.assert_array_equal(point, filter_native(pieces[j], tool))
        result[q, g] = (r, point)
    return result


def roster(p):
    man = read(p["local"] / "manifest.json")
    rows = manifest_rows(man, 96)
    cams = manifest_cameras(p["cameras"], man, rows)
    for name, digest in man["model"].items():
        expect(sha(p["scene"] / name) == digest, name)
    for g, row in rows.items():
        for sub, ext in [("rgb", ".png"), ("z", ".npy")]:
            expect(sha(p["local"] / sub / (g + ext)) == row[sub + "_sha256"], g)
    return {x["id"]: x["c2w"] for x in cams}, rows


def restore(out, p, rankings, folders, *, checker=(), old_choices=None):
    """folders maps each matcher to one or more disjoint XVI-format shard directories."""
    calib, manifest = roster(p)
    qs = sorted(next(iter(rankings.values()))["ranking"])
    qhash = {q: sha(p["query"] / "rgb" / (q + ".png")) for q in qs}
    need = {}
    for tag, rk in rankings.items():
        tool = tag.split("_")[-1]
        expect(sorted(rk["ranking"]) == qs, "unaligned queries")
        for q in qs:
            five = rk["ranking"][q][:5]
            expect(
                len(set(five)) == 5
                and all(manifest[g]["status"] == "PASS" for g in five),
                five,
            )
            for g in five:
                need.setdefault((tool, q, g), False)
                if tag in checker:
                    need[tool, q, g] = True
    data = {}
    for tool, dirs in folders.items():
        requested = {(q, g) for t, q, g in need if t == tool}
        for d in dirs:
            bank = checked_shard(
                d, requested, tool, calib, manifest, sha(p["cameras"]), qhash
            )
            for (q, g), item in bank.items():
                expect((tool, q, g) not in data, "duplicate")
                data[tool, q, g] = item
    expect(data.keys() == need.keys(), ("coverage", len(data), len(need)))
    order = sorted(data)
    rng = np.random.default_rng(918286)
    rng.shuffle(order)
    gs = sorted({g for _, _, g in order})
    rng.shuffle(gs)
    out.mkdir(parents=True, exist_ok=False)
    points = [data[k][1] for k in order]
    np.savez(
        out / "arrays.npz",
        points=np.concatenate(points),
        counts=list(map(len, points)),
        K=K,
        poses=[calib[g] for g in gs],
        slots=[gs.index(k[2]) for k in order],
        halves=[need[k] for k in order],
        z=np.stack(
            [np.load(p["local"] / "z" / (g + ".npy"), allow_pickle=False) for g in gs]
        ),
    )
    write(out / "mapping.json", dict(order=order, gs=gs))
    run_isolated(
        out / "pnp",
        "scripts.phase17.support",
        [],
        {"/input/arrays.npz": out / "arrays.npz"},
    )
    error = 0.0
    records = {}
    with gzip.open(out / "pnp/support.jsonl.gz", "rt") as f:
        for j, (k, line) in enumerate(zip(order, f, strict=True)):
            original = data[k][0]
            fits = json.loads(line)
            error = max(error, check_fit(original, fits[0]))
            rows = []
            for h, fit in enumerate(fits):
                row = {key: v for key, v in fit.items() if key not in DETAIL}
                if h == 0:
                    row.update(original)
                row.update(
                    g=k[2],
                    slot=j,
                    half=h - 1,
                    support_sha=fingerprint({key: fit[key] for key in DETAIL}),
                )
                rows.append(row)
            records[k] = rows
    groups = {}
    for tag, rk in rankings.items():
        tool = tag.split("_")[-1]
        for h in [-1, 0, 1] if tag in checker else [-1]:
            name = tag if h == -1 else tag + "_half" + str(h)
            groups[name] = {}
            for q in qs:
                five = [
                    dict(
                        records[tool, q, g][h + 1],
                        rank=i + 1,
                        similarity=rk["scores"][q][i],
                    )
                    for i, g in enumerate(rk["ranking"][q][:5])
                ]
                b = winner(five)
                if old_choices and h == -1:
                    old = old_choices[tag][q]
                    expect(
                        old["chosen"] == (b["rank"] if b else 0)
                        and (
                            not b
                            or (
                                old["g"] == b["g"]
                                and old["estimate_c2w"] == b["estimate_c2w"]
                            )
                        ),
                        (tag, q),
                    )
                groups[name][q] = five
    write(out / "candidates.json", groups)
    write(
        out / "receipt.json",
        dict(
            time=now(),
            queries=qhash,
            pairs=len(order),
            max_abs=error,
            groups={tag: len(rows) for tag, rows in groups.items()},
            files=files(out),
        ),
    )
    print(
        out,
        len(data),
        "pairs",
        len(groups),
        "conditions",
        "max error",
        error,
        flush=True,
    )


def history(batch, out, pilot):
    p = inputs(batch)
    lock = read(E / "development.json")
    for name, digest in lock["parents"][batch].items():
        expect(sha(WORK / name) == digest, name)
    qids = set(lock["examples"][batch] + lock["anchors"]) - {None}
    specs = {}
    choices = {}
    for desc, var in conditions(batch):
        if pilot and not (
            (desc, var) == ("AlexNet", "V11") or (batch == "icl" and desc == "NetVLAD")
        ):
            continue
        root = old_root(batch, desc, var)
        rank = root / "rank" if batch == "icl" else root / "rank" / desc / var
        rec = verify(rank)["parents"]["params"]
        rk = read(rank / "ranks.json")
        for q in list(rk["ranking"]):
            expect(sha(p["query"] / "rgb" / (q + ".png")) == rec["q"][q], q)
            if pilot and q not in qids:
                del rk["ranking"][q]
        for tool in ("X", "SIFT"):
            tag = f"{desc}_{var}_{tool}"
            folder = root / "choice" / f"{desc}_{var}_A_{tool}"
            verify(folder)
            choices[tag] = read(folder / "winners.json")
            specs[tag] = rk
    # ICL conditions are independent executions, even for overlapping pairs.
    for name in sorted(
        {tag.rsplit("_", 1)[0] if batch == "icl" else "hall" for tag in specs}
    ):
        subset = {
            k: v for k, v in specs.items() if name == "hall" or k.startswith(name + "_")
        }
        root = old_root(batch, *next(iter(subset)).split("_")[:2])
        folders = {
            t: [root / t]
            if batch == "icl"
            else sorted((root / "full" / t).glob("shard_*"))
            for t in ("X", "SIFT")
        }
        check = ["AlexNet_V11_X"] if batch != "confirm" and not pilot else []
        restore(out / name, p, subset, folders, checker=check, old_choices=choices)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    for b in ("confirm", "icl", "dev"):
        history(b, R / args.run / b, args.pilot)
