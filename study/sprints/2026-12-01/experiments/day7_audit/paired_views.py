"""Compare historical depth pipelines at paired, fixed development cameras."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np


def load(path):
    return json.loads(path.read_text())


def table(path):
    with path.open() as source:
        rows = list(csv.DictReader(source))
    indexed = {int(row["frame_id"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate frame ID in {path}")
    return indexed


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(work, route):
    roots = [work / f"truck/runs/{route}-{name}-15000" for name in ("vggt", "da3")]
    identities = [load(root / "train/identity.json") for root in roots]
    configs = [load(root / "train/config.json") for root in roots]
    common = ("trainer_sha256", "train_ids", "dev_ids", "cameras_sha256", "selection_sha256",
              "manifest_sha256", "schedule", "width", "actual_seeds")
    for key in common:
        if identities[0][key] != identities[1][key]:
            raise ValueError(f"{route} disagrees on {key}")
    if {k: v for k, v in configs[0].items() if k != "depth_source"} != {
            k: v for k, v in configs[1].items() if k != "depth_source"}:
        raise ValueError("Training configurations differ beyond depth_source")
    with np.load(roots[0] / "train/train_visits.npz") as a, np.load(roots[1] / "train/train_visits.npz") as b:
        if set(a.files) != set(b.files):
            raise ValueError("Training ledger fields differ")
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    for basename, key in (("selection.json", "selection_sha256"), ("cameras.npz", "cameras_sha256"),
                          ("manifest.json", "manifest_sha256")):
        assert digest(work / f"data/prepared/{route}" / basename) == identities[0][key]
    scores = [table(root / "evaluation/final/views.csv") for root in roots]
    lpips = [table(root / "evaluation/final/lpips.csv") for root in roots]
    expected = set(map(int, identities[0]["dev_ids"]))
    if len(expected) != 31 or any(set(rows) != expected for rows in scores + lpips):
        raise ValueError(f"Incorrect development split for {route}")
    result = []
    for frame in sorted(expected):
        left, right = (rows[frame] for rows in scores)
        if int(left["valid_pixels"]) != 228480 or left["valid_pixels"] != right["valid_pixels"]:
            raise ValueError("Different image domains")
        if int(left["ssim_centers"]) != 218610 or left["ssim_centers"] != right["ssim_centers"]:
            raise ValueError("Different SSIM domains")
        row = {"camera": route, "frame_id": frame, "pixels": int(left["valid_pixels"])}
        for metric in ("psnr", "ssim", "alpha_above_half", "lpips_alex"):
            arrays = lpips if metric == "lpips_alex" else scores
            vggt, da3 = (float(rows[frame][metric]) for rows in arrays)
            row.update({f"vggt_{metric}": vggt, f"da3_{metric}": da3, f"vggt_minus_da3_{metric}": vggt - da3})
        result.append(row)
    summary = {}
    for key in ("psnr", "ssim", "lpips_alex", "alpha_above_half"):
        field = f"vggt_minus_da3_{key}"
        values = [row[field] for row in result]
        summary[key] = {
            "mean_delta": mean(values), "median_delta": median(values),
            "vggt_higher": sum(v > 0 for v in values), "equal": values.count(0.0),
            "da3_higher": sum(v < 0 for v in values),
            "min_delta_frame": min(result, key=lambda row: row[field])["frame_id"], "min": min(values),
            "max_delta_frame": max(result, key=lambda row: row[field])["frame_id"], "max": max(values)}
    summary["identities"] = [{k: v[k] for k in ("git", "adapter_sha256", "trainer_sha256",
                                                   "selection_sha256", "manifest_sha256", "cameras_sha256")}
                             for v in identities]
    summary["sources"] = {str(path.relative_to(work)): digest(path) for root in roots for path in (
        root / "evaluation/final/views.csv", root / "evaluation/final/lpips.csv", root / "train/config.json",
        root / "train/identity.json", root / "train/train_visits.npz")}
    return result, summary


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True, sharey=True, layout="constrained")
    for axis, camera, color in zip(axes, ("A", "D"), ("#286380", "#995132")):
        group = [row for row in rows if row["camera"] == camera]
        x = [r["frame_id"] for r in group]
        y = [r["vggt_minus_da3_psnr"] for r in group]
        axis.axhline(0, color="#222222", lw=1)
        axis.vlines(x, 0, y, color=color, lw=1)
        axis.scatter(x, y, color=color, s=17)
        axis.axhline(mean(y), color=color, ls="--", lw=1)
        axis.set_ylabel("PSNR difference (dB)")
        axis.set_title(f"{camera} cameras   |   {sum(v > 0 for v in y)}/31 above zero   |   mean {mean(y):+.2f} dB",
                       loc="left", fontsize=10)
        axis.spines[["right", "top"]].set_visible(False)
    axes[-1].set_xlabel("Frozen development frame ID")
    fig.suptitle("Truck: VGGT-1B pipeline minus DA3 pipeline, at matched cameras", fontsize=13)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    rows, summaries = [], {}
    for route in ("A", "D"):
        data, summaries[route] = compare(args.work, route)
        rows.extend(data)
    if args.figure:
        plot(rows, args.figure)
    with (args.destination / "paired.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.destination / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
