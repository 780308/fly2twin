"""Post-seal descriptive diagnostics only. Run from the repository root."""
import gzip
import json
from pathlib import Path

import numpy as np


E = Path(__file__).resolve().parents[1] / "study/phase17/evidence"


def data(batch):
    def load(kind):
        with gzip.open(E / kind / (batch + ".json.gz"), "rt") as f:
            return json.load(f)
    return load("blind"), load("truth")


def scores(batch):
    blind, truth = data(batch)
    queries = truth["results"]["AlexNet_V11_X"]
    counts = {}
    for method in ("B0", "V-held", "V-common", "InLoc", "C/fallback"):
        rows = [v["methods"][method] for v in queries.values()]
        counts[method] = {"returned": sum(r is not None for r in rows)}
        for metric in ("correct", "strict", "severe"):
            counts[method][metric] = sum(bool(r and r[metric]) for r in rows)
    opportunities = [0] * 4
    upper = 0
    for q, record in queries.items():
        if any(c and c["strict"] for c in record["candidates"]):
            upper += 1
            if not (record["methods"]["B0"] or {}).get("strict"):
                opportunities[int(q.split("_")[0][-1])] += 1
    pairs = {(q, r["g"]) for group in blind["groups"].values()
             for q, frame in group.items() for r in frame["five"]}
    return dict(n=len(queries), unique_pairs=len(pairs),
                possible_pairs=len(blind["refs"]) * len(queries),
                strict_ceiling=upper, recoverable=opportunities, counts=counts)


def coupling():
    blind, truth = data("route17")
    gallery = json.loads((E / "scene/forensic_gallery.json").read_text())
    rows = gallery["records"]["new3"]
    blocks, rhs, results = [], [], []
    for row in rows:
        q = row["id"]
        five = blind["groups"]["AlexNet_V11_SIFT"][q]["five"]
        solved, = (r for r in five if r["status"] == "SOLVED")
        best = max(r["a_surface_match_ratio"] for r in row["ratios"])
        winners = [r["g"] for r in row["ratios"] if r["a_surface_match_ratio"] == best]
        est, gt = np.array(solved["estimate_c2w"]), np.array(truth["gt"][q])
        rotation = est[:3, :3] @ gt[:3, :3].T
        blocks.append(np.eye(3) - rotation)
        rhs.append(est[:3, 3] - rotation @ gt[:3, 3])
        t = float(np.linalg.norm(est[:3, 3] - gt[:3, 3]))
        angle = float(np.degrees(np.arccos(np.clip((np.trace(rotation)-1)/2, -1, 1))))
        results.append(dict(q=q, solved=solved["g"], best=winners, t_m=t, degrees=angle,
                            severe=t > 1 or angle > 60, inliers=solved["inliers"],
                            median_px=solved["median_px"]))
    if len(set(r["q"] for r in results)) != 10:
        raise ValueError("Incomplete or repeated route segment")
    for j, r in enumerate(results):
        keep = np.arange(len(results)) != j
        x = np.vstack(np.array(blocks)[keep])
        y = np.concatenate(np.array(rhs)[keep])
        point, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
        if rank != 3:
            raise ValueError("Unidentifiable point")
        r["loo_mm"] = float(np.linalg.norm(blocks[j] @ point - rhs[j]) * 1000)
    return dict(rows=results, median_loo_mm=float(np.median([r["loo_mm"] for r in results])))


if __name__ == "__main__":
    print(json.dumps(dict(room=scores("room17"), route=scores("route17"),
                          segment3=coupling()), indent=2, allow_nan=False))
