"""Pair per-pixel residuals on the frozen M4 grid and summarize by camera."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from recon.io.common import dump


SEEDS = (42, 43)
MODELS = ("G0", "G1", "G2")
COMPARISONS = (("G0", "G1"), ("G2", "G0"))
RELIABILITY = (("confidence_good", "q50-q75", "above-q75"),
               ("support_good", "0-1", "2+"),
               ("support_good_seen2", "0-1", "2+"),
               ("front_conflict_good", "closer-vote", "no-closer-vote"),
               ("front_conflict_good_support2", "closer-vote", "no-closer-vote"),
               ("confidence_coherent", "q50-q75", "above-q75"),
               ("support_coherent", "0-1", "2+"),
               ("front_conflict_coherent", "closer-vote", "no-closer-vote"))
DISTANCES = ("near", "middle", "far")


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def regions(labels, target):
    laser = labels["laser_valid"]
    distance = labels["laser_distance"]
    visibility = labels["laser_visibility"]
    known = labels["train_label_ok"]
    coherent = labels["transfer_votes"] >= 2
    good = labels["good"]
    conf = labels["conf_bin"]
    seen, sampled = labels["seen"], labels["sampled"]
    support = labels["support"]
    front = labels["front_conflict"]
    luma = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    fx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    fy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    textured = np.hypot(fx, fy) > np.quantile(np.hypot(fx, fy), .75)
    masks = dict(
        all={"all": np.ones(laser.shape, bool)},
        reference={"present": laser, "absent": ~laser},
        distance={**{name: distance == j for j, name in enumerate(DISTANCES, 1)}, "unknown": ~laser},
        laser_surface={"continuous": visibility == 1, "jump-front": visibility == 2,
                       "jump-back": visibility == 3, "mixed-jumps": visibility == 4,
                       "sparse-neighborhood": (visibility == 0) & laser, "no-reference": ~laser},
        confidence={"at-most-median": known & (conf == 1), "q50-q75": known & (conf == 2),
                    "above-q75": known & (conf == 3), "unknown": ~known},
        teacher_valid={"good": known & good, "excluded": known & ~good, "unknown": ~known},
        teacher_edge={"jump": known & labels["teacher_edge"], "continuous": known & ~labels["teacher_edge"],
                      "unknown": ~known},
        in_bounds_neighbors={"0": known & (seen == 0), "1": known & (seen == 1),
                             "2-3": known & (seen >= 2) & (seen <= 3),
                             "4+": known & (seen >= 4), "unknown": ~known},
        sampled_neighbors={"0": known & (sampled == 0), "1": known & (sampled == 1),
                           "2-3": known & (sampled >= 2) & (sampled <= 3),
                           "4+": known & (sampled >= 4), "unknown": ~known},
        source_front_conflict={"closer-surface-vote": known & (front > 0), "none-sampled": known & (sampled == 0),
                               "no-closer-surface-vote": known & (sampled > 0) & (front == 0), "unknown": ~known},
        dev_projected_front={"no-vote": labels["transfer_votes"] == 0, "single-front": labels["transfer_votes"] == 1,
                             "coherent-front-only": coherent & (labels["cross_front"] == 0),
                             "coherent-front-with-farther-vote": coherent & (labels["cross_front"] > 0)},
        support={"0": known & (support == 0), "1": known & (support == 1), "2": known & (support == 2),
                 "3-4": known & (support >= 3) & (support <= 4), "5+": known & (support >= 5), "unknown": ~known},
        target_texture={"upper-quartile": textured, "rest": ~textured},
    )
    masks["confidence_good"] = {"q50-q75": known & good & (conf == 2),
                                "above-q75": known & good & (conf == 3)}
    masks["support_good"] = {"0-1": known & good & (support <= 1), "2+": known & good & (support >= 2)}
    masks["support_good_seen2"] = {key: label & (seen >= 2) for key, label in masks["support_good"].items()}
    masks["confidence_coherent"] = {"q50-q75": coherent & good & (conf == 2),
                                    "above-q75": coherent & good & (conf == 3)}
    masks["support_coherent"] = {"0-1": coherent & good & (support <= 1),
                                 "2+": coherent & good & (support >= 2)}
    masks["front_conflict_good"] = {"closer-vote": known & good & (front > 0),
                                     "no-closer-vote": known & good & (sampled > 0) & (front == 0)}
    masks["front_conflict_good_support2"] = {key: label & (support >= 2)
                                             for key, label in masks["front_conflict_good"].items()}
    masks["front_conflict_coherent"] = {"closer-vote": coherent & good & (front > 0),
                                         "no-closer-vote": coherent & good & (sampled > 0) & (front == 0)}
    for family, _, _ in RELIABILITY[:5]:
        for depth_name in DISTANCES:
            masks[f"{family}/{depth_name}"] = {key: label & masks["distance"][depth_name]
                                              for key, label in masks[family].items()}
        for edge_name, subset in {"continuous": visibility == 1, "near-or-far-jump": visibility >= 2}.items():
            masks[f"{family}/{edge_name}"] = {key: label & subset for key, label in masks[family].items()}
    return masks


def model_metrics(reopened, frame, seed, target, laser):
    metrics = {}
    for model in MODELS:
        with np.load(reopened / f"{model}-seed{seed}" / f"{frame}.npz", allow_pickle=False) as view:
            a, z, rgb = view["alpha"], view["z_m"], view["rgb"]
        assert np.isfinite(rgb).all() and np.isfinite(a).all()
        visible = (a >= .5) & np.isfinite(z) & (z > 0)
        error = np.abs(z - laser)
        diff = rgb * 255 - target
        metrics[model] = dict(visible=visible, depth_error=error, hit5=visible & (error < .05),
                              hit10=visible & (error < .1), mae=np.abs(diff).mean(-1),
                              mse=(diff ** 2).mean(-1))
    return metrics


def sum_on(values, mask):
    return float(values[mask].sum(dtype=np.float64))


def aggregate(key, rows):
    family, group, seed, arm, baseline = key
    n = sum(row["rgb_pixels"] for row in rows)
    g = sum(row["laser_pixels"] for row in rows)
    c = sum(row["common_covered_pixels"] for row in rows)
    summed = lambda field: sum(row[field] for row in rows)
    record = dict(family=family, region=group, seed=seed, arm=arm, baseline=baseline, rgb_pixels=n,
                  laser_pixels=g, common_covered_pixels=c, rgb_views=sum(row["rgb_pixels"] > 0 for row in rows),
                  laser_views=sum(row["laser_pixels"] > 0 for row in rows))
    for output, raw, divisor, factor in (("mae_delta_8bit", "rgb_mae_delta_sum", n, 1),
                                         ("mse_delta_8bit2", "rgb_mse_delta_sum", n, 1),
                                         ("laser_mae_rgb_delta_8bit", "rgb_mae_delta_on_laser_sum", g, 1),
                                         ("hit5_delta_pp", "hit5_delta", g, 100),
                                         ("hit10_delta_pp", "hit10_delta", g, 100),
                                         ("covered_depth_mae_delta_m", "depth_mae_delta_sum_common", c, 1)):
        record[output] = factor * summed(raw) / divisor if divisor else None
    record["hit5_gain"] = summed("hit5_gain")
    record["hit5_loss"] = summed("hit5_loss")
    for raw, field in (("hit5_delta", "positive_hit5_views"), ("rgb_mae_delta_sum", "positive_rgb_mae_views")):
        record[field] = sum(row[raw] > 0 for row in rows)
    for model in (arm, baseline):
        for src, dst, divisor in ((f"{model}_hit5", "hit5_pct", g), (f"{model}_hit10", "hit10_pct", g),
                                  (f"{model}_mae_sum", "rgb_mae_8bit", n),
                                  (f"{model}_depth_mae_sum_common", "covered_depth_mae_m", c)):
            label = "arm" if model == arm else "baseline"
            factor = 100 if dst.startswith("hit") else 1
            record[f"{label}_{dst}"] = factor * summed(src.replace(model, label, 1)) / divisor if divisor else None
    return record


def pairing_rows(run, frames):
    records, grouped = [], defaultdict(list)
    for frame in frames:
        target = np.load(run / "reopened" / f"target-{frame}.npy", allow_pickle=False)
        with np.load(run / "dev_labels" / f"{frame}.npz", allow_pickle=False) as data:
            labels = dict(data)
        masks = regions(labels, target)
        laser, valid = labels["laser_z_m"], labels["laser_valid"]
        for seed in SEEDS:
            metrics = model_metrics(run / "reopened", frame, seed, target, laser)
            covered = valid & np.logical_and.reduce([m["visible"] for m in metrics.values()])
            split_points = np.quantile(metrics["G1"]["mae"], [.25, .75])
            masks["g1_own_residual_descriptive"] = {
                "lowest-quartile": metrics["G1"]["mae"] <= split_points[0],
                "middle": (metrics["G1"]["mae"] > split_points[0]) & (metrics["G1"]["mae"] <= split_points[1]),
                "highest-quartile": metrics["G1"]["mae"] > split_points[1]}
            for arm, baseline in COMPARISONS:
                a, b = metrics[arm], metrics[baseline]
                rgb_delta = a["mae"] - b["mae"]
                mse_delta = a["mse"] - b["mse"]
                hit5gain, hit5loss = a["hit5"] & ~b["hit5"], b["hit5"] & ~a["hit5"]
                depth_delta = a["depth_error"] - b["depth_error"]
                for family, labels_by_region in masks.items():
                    for group, mask in labels_by_region.items():
                        measured = valid & mask
                        common = covered & mask
                        record = dict(frame_id=int(frame), family=family, region=group, seed=seed, arm=arm,
                                      baseline=baseline, rgb_pixels=int(mask.sum()), laser_pixels=int(measured.sum()),
                                      common_covered_pixels=int(common.sum()),
                                      arm_hit5=int(a["hit5"][mask].sum()), baseline_hit5=int(b["hit5"][mask].sum()),
                                      arm_hit10=int(a["hit10"][mask].sum()), baseline_hit10=int(b["hit10"][mask].sum()),
                                      arm_mae_sum=sum_on(a["mae"], mask), baseline_mae_sum=sum_on(b["mae"], mask),
                                      arm_depth_mae_sum_common=sum_on(a["depth_error"], common),
                                      baseline_depth_mae_sum_common=sum_on(b["depth_error"], common),
                                      hit5_delta=int(a["hit5"][mask].sum())-int(b["hit5"][mask].sum()),
                                      hit10_delta=int(a["hit10"][mask].sum())-int(b["hit10"][mask].sum()),
                                      hit5_gain=int(hit5gain[mask].sum()), hit5_loss=int(hit5loss[mask].sum()),
                                      rgb_mae_delta_sum=sum_on(rgb_delta, mask), rgb_mse_delta_sum=sum_on(mse_delta, mask),
                                      rgb_mae_delta_on_laser_sum=sum_on(rgb_delta, measured),
                                      depth_mae_delta_sum_common=sum_on(depth_delta, common))
                        records.append(record)
                        grouped[family, group, seed, arm, baseline].append(record)
        print("paired", frame, flush=True)
    return records, grouped


def trajectory_bootstrap(per_frame, frames):
    # Preserve the original 8-frame separation and group four consecutive dev cameras per block.
    blocks = np.searchsorted(frames, [fid for fid, _ in per_frame]) // 4
    sample = np.random.default_rng(20261208).integers(0, 8, (4000, 8))
    values = np.array([value for _, value in per_frame])
    if not len(values):
        return None
    block_totals = np.bincount(blocks, weights=values, minlength=8)
    counts = np.bincount(blocks, minlength=8)
    denom = counts[sample].sum(axis=1)
    diffs = block_totals[sample].sum(axis=1)[denom > 0] / denom[denom > 0]
    remain = counts.sum() - counts
    leave_one = (block_totals.sum() - block_totals[remain > 0]) / remain[remain > 0]
    return float(values.mean()), float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975)), \
        float(leave_one.min()), float(leave_one.max()), sum(value > 0 for value in values), \
        sum(value < 0 for value in values), int(np.count_nonzero(counts))


def reliability(rows, grouped, frames):
    checks, view_checks = [], []
    investigations = list(RELIABILITY)
    for family, low, high in RELIABILITY[:5]:
        investigations.extend((f"{family}/{stratum}", low, high)
                              for stratum in (*DISTANCES, "continuous", "near-or-far-jump"))
    lookup = {(row["seed"], row["family"], row["region"], row["frame_id"]):row
              for row in rows if row["arm"] == "G0"}
    for seed in SEEDS:
        for family, low, high in investigations:
            for numerator, denominator, direction, label, factor in (
                ("hit5_delta", "laser_pixels", 1, "high_minus_low_hit5_pp", 100),
                ("rgb_mae_delta_sum", "rgb_pixels", -1, "low_minus_high_rgb_mae_8bit", 1),
                ("rgb_mae_delta_on_laser_sum", "laser_pixels", -1, "low_minus_high_laser_rgb_mae_8bit", 1),
            ):
                high_rows = grouped[family, high, seed, "G0", "G1"]
                low_rows = grouped[family, low, seed, "G0", "G1"]
                n_hi, n_lo = (sum(r[denominator] for r in rr) for rr in (high_rows, low_rows))
                pooled_high = factor * sum(r[numerator] for r in high_rows) / n_hi if n_hi else None
                pooled_low = factor * sum(r[numerator] for r in low_rows) / n_lo if n_lo else None
                data = []
                for frame in frames:
                    hi = lookup[seed, family, high, frame]
                    lo = lookup[seed, family, low, frame]
                    if hi[denominator] and lo[denominator]:
                        e_hi = factor * hi[numerator] / hi[denominator]
                        e_lo = factor * lo[numerator] / lo[denominator]
                        value = direction * (e_hi - e_lo)
                        data.append((frame, value))
                        view_checks.append(dict(frame_id=int(frame), seed=seed, family=family, contrast=label,
                                                effect_low=e_lo, effect_high=e_hi, difference=value,
                                                size_low=lo[denominator], size_high=hi[denominator]))
                result = trajectory_bootstrap(data, frames)
                if result:
                    mean, lo, hi, drop_lo, drop_hi, pos, neg, blocks = result
                else:
                    mean = lo = hi = drop_lo = drop_hi = pos = neg = blocks = None
                checks.append(dict(seed=seed, family=family, contrast=label, pixels_low=n_lo, pixels_high=n_hi,
                                   pixels_low_effect=pooled_low, pixels_high_effect=pooled_high,
                                   pixel_pooled_difference=direction * (pooled_high - pooled_low) if n_hi and n_lo else None,
                                   paired_views=len(data), paired_blocks=blocks, camera_mean_difference=mean,
                                   block_boot_lo=lo, block_boot_hi=hi, leave_block_min=drop_lo, leave_block_max=drop_hi,
                                   positive_views=pos, negative_views=neg))
    return checks, view_checks


def plots(run, report, frames, pooled, checks, per_frame):
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    ref = [(x["region"], x["hit5_delta_pp"]) for x in pooled
           if x["seed"] == 42 and x["family"] == "laser_surface" and x["laser_pixels"]]
    categories = list(dict.fromkeys(k for k, _ in ref))
    for j, (arm, baseline) in enumerate(COMPARISONS):
        for k, seed in enumerate(SEEDS):
            series = {x["region"]:x for x in pooled if x["seed"] == seed and x["family"] == "laser_surface"
                      and x["arm"] == arm and x["laser_pixels"]}
            ax[0, j].bar(np.arange(len(categories)) + .35 * k - .175,
                         [series[k]["hit5_delta_pp"] for k in categories], .35, label=f"seed {seed}")
        ax[0, j].set(title=f"{arm}−{baseline} | 5 cm hits (pp)", xticks=range(len(categories)),
                     xticklabels=categories)
        ax[0, j].tick_params(axis="x", rotation=18, labelsize=8)
        ax[0, j].axhline(0, color="black", linewidth=.5)
        ax[0, j].legend()
    families = ["confidence_good", "support_good", "front_conflict_good"]
    for i, contrast in enumerate(("high_minus_low_hit5_pp", "low_minus_high_rgb_mae_8bit")):
        axis = ax[1, i]
        for k, seed in enumerate(SEEDS):
            summary = [next(c for c in checks if c["seed"] == seed and c["family"] == family and
                            c["contrast"] == contrast) for family in families]
            means = np.array([x["camera_mean_difference"] for x in summary])
            intervals = np.array([[x["block_boot_lo"] for x in summary], [x["block_boot_hi"] for x in summary]])
            axis.errorbar(np.arange(len(families)) + .2 * k - .1, means,
                          yerr=np.abs(intervals - means), fmt="o", capsize=4, label=f"seed {seed}")
        axis.set(title=("Geometric gain, high minus low (pp)" if not i else "RGB penalty, low minus high (8-bit MAE)"),
                 xticks=range(len(families)), xticklabels=["Confidence in good", "Support in good", "Closer-surface conflict"])
        axis.tick_params(axis="x", labelsize=8)
        axis.axhline(0, color="black", linewidth=.5)
        axis.legend()
    fig.savefig(report / "figures/regions.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6), sharex=True, constrained_layout=True)
    for col, family in enumerate(families):
        for row, contrast in enumerate(("high_minus_low_hit5_pp", "low_minus_high_rgb_mae_8bit")):
            axis = axes[row, col]
            for seed in SEEDS:
                rows = sorted((r for r in per_frame if r["seed"] == seed and r["family"] == family
                               and r["contrast"] == contrast), key=lambda r:r["frame_id"])
                axis.plot([r["frame_id"] for r in rows], [r["difference"] for r in rows], ".-", label=str(seed))
            axis.axhline(0, color="black", linewidth=.5)
            axis.set_title(("Confidence", "Neighbor support", "Closer-surface conflict")[col] + (" | 5 cm hits (pp)" if row == 0 else " | RGB MAE (8-bit)"))
            axis.legend()
    for axis in axes[-1]:
        axis.set_xlabel("Frozen development frame ID")
    fig.savefig(report / "figures/reliability_by_camera.png", dpi=165)
    plt.close(fig)
    for frame in (56, 152):
        target = np.load(run / "reopened" / f"target-{frame}.npy", allow_pickle=False)
        with np.load(run / "dev_labels" / f"{frame}.npz", allow_pickle=False) as data:
            labels = dict(data)
        figure, axes = plt.subplots(2, 4, figsize=(15, 4.8), constrained_layout=True)
        visuals = [(target, "Fixed RGB target", None, None),
                   (labels["laser_z_m"], "Laser z (m)", "viridis", (1, 6)),
                   (np.where(labels["train_label_ok"] & labels["good"], labels["conf_bin"], np.nan),
                    "Source confidence in G0 good (2–3)", "viridis", (2, 3)),
                   (np.where(labels["train_label_ok"] & labels["good"], labels["support"], np.nan),
                    "Source agreeing neighbors", "viridis", (0, 6))]
        for seed in SEEDS:
            m = model_metrics(run / "reopened", frame, seed, target, labels["laser_z_m"])
            visuals.extend([(np.where(labels["laser_valid"], m["G0"]["hit5"].astype("f4") - m["G1"]["hit5"], np.nan),
                             f"seed {seed}: hit(G0)−hit(G1)", "coolwarm", (-1, 1)),
                            (m["G0"]["mae"] - m["G1"]["mae"], f"seed {seed}: MAE(G0)−MAE(G1)", "coolwarm", (-35, 35))])
        for axis, (arr, title, cmap, limits) in zip(axes.ravel(), visuals):
            if limits:
                image = axis.imshow(arr, cmap=cmap, vmin=limits[0], vmax=limits[1])
                figure.colorbar(image, ax=axis, shrink=.68, pad=.02)
            else:
                axis.imshow(arr)
            axis.set_title(title, fontsize=9)
            axis.axis("off")
        figure.suptitle(f"Frozen frame {frame} · same 640×357 pixels")
        figure.savefig(report / f"figures/frame_{frame}.jpg", dpi=145)
        plt.close(figure)


def main(run, report):
    cv2.setNumThreads(1)
    frames = np.load(run / "reopened/frame_ids.npy", allow_pickle=False).tolist()
    rows, grouped = pairing_rows(run, frames)
    pooled = [aggregate(key, values) for key, values in grouped.items()]
    contrasts, per_frame = reliability(rows, grouped, frames)
    save_csv(run / "paired_view_regions.csv", rows)
    save_csv(report / "paired_region_metrics.csv", pooled)
    save_csv(report / "reliability_contrasts.csv", contrasts)
    save_csv(report / "reliability_by_view.csv", per_frame)
    plots(run, report, frames, pooled, contrasts, per_frame)
    dump(run / "summary_receipt.json", dict(paired_views=len(frames), paired_view_region_rows=len(rows),
         aggregate_rows=len(pooled), factor_contrasts=len(contrasts), factor_view_contrasts=len(per_frame),
         trajectory_bootstrap_blocks=8, trajectory_bootstrap_draws=4000, seed=20261208))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    main(args.run, args.report)
