"""Optical z and RGB quality. Independent raw reference masks include hits below 0.5 m."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from scripts.phase12.runtime import read, sha, write
from scripts.phase12.appearance import read_rgb


def table(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def depth_counts(z, pred, valid, mask):
    both = mask & valid
    errors = np.abs(z[both].astype(np.float64)-pred[both])
    n = int(mask.sum())
    a, b, c = [int((errors <= d).sum()) for d in (.05, .1, .2)]
    counts = dict(reference=n, missing=n-errors.size, excess=errors.size-c, good=c, good05=a, good10=b,
                  paired=errors.size, mae_m=float(errors.mean()) if errors.size else None,
                  p90_m=float(np.quantile(errors, .9)) if errors.size else None)
    if not (n == counts["missing"]+counts["excess"]+counts["good"] and a <= b <= c <= errors.size <= n):
        raise ValueError("Invalid error partition")
    return counts


def reference_masks(z, pose, K):
    mask = np.isfinite(z) & (z > 0)
    y, x = np.ogrid[:480,:640]
    h = pose[2,3]+z*((x-K[0,2])/K[0,0]*pose[2,0] + (y-K[1,2])/K[1,1]*pose[2,1] + pose[2,2])
    return dict(all=mask, lt05=mask & (z < .5), mid=mask & (z >= .5) & (z < 1),
                ge1=mask & (z >= 1), sensor=mask & (z >= .5) & (z <= 6),
                long=mask & (z > 6), obstacle=mask & (h >= .03) & (h <= .20))


def prediction(folder, row):
    if row["status"] == "ERROR":
        return np.zeros((480,640), "f4"), np.zeros((480,640), bool), None, None
    key = row["id"]
    fp, ip = folder/"z"/(key+".npy"), folder/"rgb"/(key+".png")
    if sha(fp) != row["z_sha256"] or sha(ip) != row["rgb_sha256"]:
        raise ValueError("Changed predictions")
    z = np.load(fp, allow_pickle=False)
    valid = (z > 0) & np.isfinite(z)
    rejected = None
    if "alpha_sha256" in row:
        ap = folder/"alpha"/(key+".npy")
        if sha(ap) != row["alpha_sha256"]:
            raise ValueError("Changed opacity")
        alpha = np.load(ap, allow_pickle=False)
        valid &= alpha >= .6
        rejected = int((alpha < .6).sum())
    if int(valid.sum()) != row["valid"] or z.shape != (480,640) or rejected != row.get("alpha_rejected"):
        raise ValueError("Inconsistent acceptance mask")
    return z, valid, read_rgb(ip), rejected


def perceptual(metric, a, b, mask=None):
    from scripts.phase10.film.score_dev import score
    if b is None or (mask is not None and not mask.any()):
        return None, None
    if mask is None:
        result = score(metric, a, b)
        return result["psnr_db"], result["lpips_alex"]
    mse = np.mean((a[mask].astype(np.float64)-b[mask])**2)/255**2
    a, b = a.copy(), b.copy()
    a[~mask] = b[~mask] = 0
    # LPIPS is a spatial network. Report the whole image with identical zero context, not an ROI metric.
    return float(-10*np.log10(max(mse, 1e-12))), score(metric, a, b)["lpips_alex"]


def evaluate(request, target, candidate, anchor, split, run_id, out):
    import torch
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).eval()
    spec, data = read(request), read(target/"manifest.json")
    truth = {r["id"]: r for r in data["frames"]}
    if data["status"] != "PASS" or data["K"] != spec["K"] or data["mode"] != "rgbd":
        raise ValueError("Wrong independent sensor")
    arms = [candidate] + ([anchor] if anchor else [])
    manifests = [read(p/"manifest.json") for p in arms]
    for info in manifests:
        if info["requests_sha256"] != sha(request) or len(info["frames"]) != len(spec["frames"]):
            raise ValueError("Changed request list")
    group = manifests[0]["asset"]
    tag = manifests[1]["asset"] if anchor else ""
    rows, bands = [], []
    for i, req in enumerate(spec["frames"]):
        key = req["id"]
        gold = truth[key]
        observed = [m["frames"][i] for m in manifests]
        if (any(r["id"] != key for r in observed) or any(gold[k] != v for k, v in req.items())
                or any(sha(target/gold[k]) != gold["sha256"][k] for k in ("rgb","z"))):
            raise ValueError(f"Wrong frame {key}")
        z = np.load(target/gold["z"], allow_pickle=False)
        image = read_rgb(target/gold["rgb"])
        layers = reference_masks(z, np.array(req["c2w"]), np.array(req["K"]))
        pred, valid, rgb, rejected = prediction(candidate, observed[0])
        if int(layers["all"].sum()) != gold["reference_valid"]:
            raise ValueError("Bad reference denominator")
        identity = dict(run=run_id, scene="icl", split=split, segment=req["segment"], site=req["site"],
                        height_cm=round(100*req["height_m"]), id=key, asset=group)
        status = observed[0]["status"]
        detail = {k: depth_counts(z, pred, valid, mask) for k, mask in layers.items()}
        row = dict(identity, status=status, **detail.pop("all"))
        for k in ("reference","paired","good","missing","excess"):
            if row[k] != sum(detail[b][k] for b in ("lt05","mid","ge1")):
                raise AssertionError("Bands failed to partition")
        for name, counts in detail.items():
            bands.append(dict(identity, band=name, **counts))
        psnr, lpips = perceptual(metric, image, rgb)
        if anchor:
            _, keep, comparison, _ = prediction(anchor, observed[1])
            common = keep & valid
            self_psnr, self_lpips = perceptual(metric, image, rgb, common)
            base_psnr, base_lpips = perceptual(metric, image, comparison, common)
        else:
            common = None
            self_psnr = self_lpips = base_psnr = base_lpips = None
        row.update(unsupported=int((~valid).sum()), alpha_rejected=rejected, psnr_db=psnr, lpips=lpips,
                   anchor=tag, common_pixels=int(common.sum()) if anchor else None,
                   common_psnr=self_psnr, common_lpips=self_lpips, anchor_psnr=base_psnr,
                   anchor_lpips=base_lpips, target_sha256=gold["sha256"]["z"],
                   z_sha256=observed[0].get("z_sha256"))
        rows.append(row)
        if (i+1) % 20 == 0:
            print("quality", group, i+1, flush=True)
    table(out/"frames.csv", rows)
    table(out/"bands.csv", bands)
    summary = dict(target=sha(target/"manifest.json"), request=sha(request),
                   parents={m["asset"]: sha(f/"manifest.json") for f, m in zip(arms, manifests)},
                   frames=len(rows), failed=sum(r["status"] == "ERROR" for r in rows),
                   empty=sum(r["status"] == "EMPTY" for r in rows),
                   zero_reference=sum(r["reference"] == 0 for r in rows),
                   good=sum(r["good"] for r in rows), reference=sum(r["reference"] for r in rows))
    write(out/"audit.json", summary)
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("request", "target", "candidate", "anchor", "out"):
        cli.add_argument("--"+field, type=Path, required=field != "anchor")
    cli.add_argument("--split", required=True)
    cli.add_argument("--run-id", required=True)
    evaluate(**vars(cli.parse_args()))
