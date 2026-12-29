"""One-time calibration on already-seen positives. Only tau crosses back to deployment."""

import argparse
from scripts.phase12.runtime import read, write, sha, now, files
from .paths import R, E, OLD, PRIMARY
from .policy import apply, solved, value, REJECT, GEOMETRY, VISION
from .verify import validate


def collect(batch):
    features = {}
    parents = {}
    for folder in sorted((R / "visual_001" / batch).iterdir()):
        validate(folder)
        parents[folder.name] = sha(folder / "receipt.json")
        for k, v in read(folder / "features.json").items():
            if k in features or len(v) != 40:
                raise ValueError("Incomplete or repeated condition")
            features[k] = v
    assert len(features) == (8 if batch == "confirm" else 10)
    return features, parents


def calibrate():
    import csv, gzip
    from .paths import REPO

    with gzip.open(REPO / "study/phase16/evidence/tables/queries.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    samples = {m: {} for m in REJECT}
    sources = {}
    for batch, run in [("dev", "dev_001"), ("icl", "regAlex11_001")]:
        groups, sources[batch] = collect(batch)
        positives = {
            r["q"]
            for r in rows
            if r["run"] == run
            and r["tag"] == "AlexNet_V11_A_X"
            and r["C"] == "1"
            and r["solved5"] == "1"
        }
        assert len(positives) == (13 if batch == "dev" else 6)
        for method in REJECT:
            values = {}
            for q in sorted(positives):
                frame = groups[PRIMARY][q]
                (only,) = solved(frame["five"])
                values[q] = value(frame, only, method)
            samples[method][batch] = values
    tau = {
        m: max(
            (d for scene in pair.values() for d in scene.values() if d is not None),
            default=None,
        )
        for m, pair in samples.items()
    }
    if (E / "tau.json").exists():
        raise FileExistsError("Already calibrated")
    write(E / "calibration.json", dict(time=now(), sources=sources, samples=samples))
    write(
        E / "tau.json", dict(version=1, protocol=sha(E / "development.json"), tau=tau)
    )
    print(tau)


def decide():
    tau = read(E / "tau.json")["tau"]
    out = R / "old_blind_001"
    out.mkdir()
    for batch in OLD:
        groups, parents = collect(batch)
        write(
            out / (batch + ".json"), dict(parents=parents, decisions=apply(groups, tau))
        )
    write(
        out / "seal.json", dict(time=now(), tau=sha(E / "tau.json"), files=files(out))
    )


def score():
    from .evaluate import assess, truth

    out = R / "old_eval_001"
    source = R / "old_blind_001"
    seal = read(source / "seal.json")
    assert seal["tau"] == sha(E / "tau.json") and all(
        sha(source / k) == v for k, v in seal["files"].items()
    )
    out.mkdir()
    counts = {t + "_" + m: [0, 0, 0] for t in ("X", "SIFT") for m in GEOMETRY + VISION}
    for batch in OLD:
        groups, parents = collect(batch)
        p = read(source / (batch + ".json"))
        assert p["parents"] == parents
        gt = truth(batch)
        result = assess(groups, p["decisions"], gt)
        write(out / (batch + ".json"), dict(gt=gt, results=result))
        for name, totals in counts.items():
            tool, method = name.split("_", 1)
            for frame in result["AlexNet_V11_" + tool].values():
                r = frame["methods"][method]
                if r:
                    for i, k in enumerate(("correct", "severe", "strict")):
                        totals[i] += r[k]
        print(
            batch,
            {
                m: sum(
                    bool(v["methods"][m] and v["methods"][m]["strict"])
                    for v in result[PRIMARY].values()
                )
                for m in GEOMETRY + VISION
            },
        )
    chosen = min(counts, key=lambda k: (-counts[k][0], counts[k][1], -counts[k][2], k))
    write(E / "baseline.json", dict(totals=counts, selected=chosen))
    write(
        out / "seal.json",
        dict(time=now(), blind=sha(source / "seal.json"), files=files(out)),
    )
    print("single-tool comparator", chosen)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["calibrate", "decide", "score"])
    globals()[ap.parse_args().step]()
