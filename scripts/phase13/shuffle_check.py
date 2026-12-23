"""Investigate shared gallery labels after a high seed-13 Top-5 control.

Keep the original control. Each repetition draws exactly one global bijection
and shares it across every arm and query, preserving the observed dependence.
"""
import argparse
from collections import Counter
import csv
from math import comb
from pathlib import Path

import numpy as np

from scripts.phase12.runtime import read, sha, write
from .lesson import pose_errors


def checks(folder, key, permutations):
    cameras = [folder/f"cameras_{name}.json" for name in (key, key[:3]+"_gallery")]
    q, g = [read(path)["frames"] for path in cameras]
    index = {r["id"]: i for i, r in enumerate(g)}
    if len(index) != 96 or len(g) != len(index):
        raise ValueError("Expected 96 different gallery cameras")
    eligible = np.zeros((len(q), 96), bool)
    for i, row in enumerate(q):
        for j, item in enumerate(g):
            t, a = pose_errors(row["c2w"], item["c2w"])
            eligible[i, j] = t <= .5 and a <= 30
    counts = eligible.sum(1)
    means = {str(k): sum(1-comb(96-int(n), k)/comb(96, k) for n in counts) for k in (1, 5)}
    source = folder/(key+".csv")
    with source.open() as f:
        rows = list(csv.DictReader(f))
    result = {}
    for arm in ("photo", "A", "B", "C", "VR"):
        saved = [r for r in rows if r["arm"] == arm]
        if [r["id"] for r in saved] != [r["id"] for r in q]:
            raise ValueError("Incomplete or reordered query rows")
        ranks = np.asarray([[index[name] for name in r["first_five"].split()] for r in saved])
        if any(len(set(row)) != 5 for row in ranks):
            raise ValueError("Incomplete rankings")
        # The first row is the preregistered control, the rest are an exploratory sample.
        values = eligible[np.arange(len(q))[:, None], permutations[:, ranks]]
        first = values[0]
        hit_map = Counter()
        for i, row in enumerate(saved):
            if int(row["eligible_count"]) != counts[i]:
                raise ValueError("Eligibility count mismatch")
            for j in np.flatnonzero(first[i]):
                a = ranks[i, j]
                hit_map[g[a]["id"]+"->"+g[permutations[0, a]]["id"]] += 1
        result[arm] = dict(seed13_label_occurrences_in_hit_lists=dict(hit_map))
        for k in (1, 5):
            observed = eligible[np.arange(len(q))[:, None], ranks[:, :k]].any(1)
            control = first[:, :k].any(1)
            for r, yes, random in zip(saved, observed, control, strict=True):
                if r[f"top{k}"] != str(yes) or r[f"random_top{k}"] != str(random):
                    raise ValueError(f"Invalid control for {key}/{arm}/{r['id']}")
            simulated = values[1:, :, :k].any(2).sum(1)
            result[arm][f"top{k}"] = dict(hits=int(observed.sum()), seed13_hits=int(control.sum()),
                extra_mean_hits=float(simulated.mean()), histogram=np.bincount(simulated).tolist(),
                n_ge_observed=int(sum(simulated >= observed.sum())),
                n_ge_seed13=int(sum(simulated >= control.sum())))
    return dict(inputs={p.name: sha(p) for p in cameras+[source]}, n=len(q),
                eligible=int((counts > 0).sum()), exact_expected_hits=means, arms=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("study/phase13/visual"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(131313)
    perms = np.vstack([np.random.default_rng(13).permutation(96)] + [rng.permutation(96) for _ in range(20000)])
    results = {k: checks(args.folder, k, perms) for k in ("fr1_dev", "fr3_dev", "fr3_confirm")}
    write(args.out, dict(registered_seed=13, diagnostic_seed=131313, repetitions=20000, results=results))
    for k, data in results.items():
        print(k, data["exact_expected_hits"])
        for a in ("A", "C"):
            arm = data["arms"][a]
            print(a, arm["seed13_label_occurrences_in_hit_lists"],
                  {k: (t["hits"], t["seed13_hits"], t["extra_mean_hits"], t["n_ge_observed"])
                   for k, t in arm.items() if k.startswith("top")})


if __name__ == "__main__":
    main()
