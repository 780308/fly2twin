"""Measure aligned RGB gradient retention on independently labeled laser regions."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import cv2
import numpy as np


def gradients(rgb):
    luma = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.float32), cv2.COLOR_RGB2GRAY)
    du = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    dv = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    return du, dv


def main(run, output):
    cv2.setNumThreads(1)
    frames = np.load(run / "reopened/frame_ids.npy", allow_pickle=False)
    stats = defaultdict(list)
    rows = []
    for frame in frames:
        target = np.load(run / "reopened" / f"target-{frame}.npy", allow_pickle=False)
        with np.load(run / "dev_labels" / f"{frame}.npz", allow_pickle=False) as labels:
            classes, depth_range = labels["laser_visibility"], labels["laser_distance"]
        tx, ty = gradients(target)
        strength = np.hypot(tx, ty)
        texture = strength > np.quantile(strength, .75)
        masks = {}
        for code, name in ((1, "continuous"), (2, "jump-front"), (3, "jump-back")):
            masks[name] = texture & (classes == code)
            masks[f"{name}/middle"] = masks[name] & (depth_range == 2)
        for seed in (42, 43):
            for arm in ("G0", "G1", "G2"):
                with np.load(run / "reopened" / f"{arm}-seed{seed}" / f"{frame}.npz", allow_pickle=False) as pixels:
                    rx, ry = gradients(pixels["rgb"] * 255)
                for label, domain in masks.items():
                    if not domain.any():
                        continue
                    xx, yy = tx[domain], ty[domain]
                    uu, vv = rx[domain], ry[domain]
                    dot = (xx * uu + yy * vv).sum(dtype=np.float64)
                    target_sq = (xx ** 2 + yy ** 2).sum(dtype=np.float64)
                    render_sq = (uu ** 2 + vv ** 2).sum(dtype=np.float64)
                    measure = dict(seed=seed, arm=arm, region=label, frame_id=int(frame), n=int(domain.sum()),
                                   dot=float(dot), target_sq=float(target_sq), render_sq=float(render_sq),
                                   aligned_ratio=float(dot / target_sq),
                                   strength_ratio=float(np.sqrt(render_sq / target_sq)))
                    rows.append(measure)
                    stats[seed, arm, label].append(measure)
    with (run / "rgb_gradient_by_view.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    published = []
    for (seed, arm, region), values in stats.items():
        dot = sum(r["dot"] for r in values)
        target_sq = sum(r["target_sq"] for r in values)
        rendered_sq = sum(r["render_sq"] for r in values)
        published.append(dict(seed=seed, arm=arm, region=region, pixels=sum(r["n"] for r in values),
                              cameras=len(values), aligned_ratio=dot / target_sq,
                              camera_mean_aligned_ratio=float(np.mean([r["aligned_ratio"] for r in values])),
                              strength_ratio=np.sqrt(rendered_sq / target_sq)))
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=published[0])
        writer.writeheader()
        writer.writerows(published)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.run, args.output)
