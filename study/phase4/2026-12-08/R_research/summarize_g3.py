"""Tabulate G3 against the two fixed M4 arms without changing the evaluation domain."""

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from recon.io.common import digest, dump, load_json


def load_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def assemble(history, r1, root, report, seed):
    names = ("G0", "G1", "G3")
    dirs = {name: (root if name == "G3" else history) / f"{name}-seed{seed}" for name in names}
    run = dirs["G3"]
    summary, views = [], {}
    arms = {}
    metrics = ("psnr", "ssim", "lpips_alex")
    stats = ("mean", "median", "p10", "p90")
    official = load_json(history / "frozen.json")
    sampled_surface = load_json(run / "evaluation/surface_distance.json")
    for arm, folder in dirs.items():
        rgb = load_csv(folder / "evaluation/ply/views.csv")
        geo = load_csv(folder / "evaluation/geometry.csv")
        assert [int(r["frame_id"]) for r in rgb] == [int(r["frame_id"]) for r in geo] == official["dev_ids"]
        stats_file = load_json(folder / "train/train_stats.json")
        assert stats_file["completed_steps"] == 15000
        assert set(stats_file["gaussian_optimizer_step_calls"].values()) == {15000}
        rows = []
        for appearance, geometry in zip(rgb, geo):
            assert int(appearance["valid_pixels"]) == 640 * 357
            record = {"frame_id":int(appearance["frame_id"]), "arm":arm}
            record.update({key:float(appearance[key]) for key in metrics})
            record.update({key:int(geometry[key])
                           for key in ("laser_pixels", "covered_pixels", "hits_5cm", "hits_10cm")})
            record["hit5_pct"] = 100 * record["hits_5cm"] / record["laser_pixels"]
            record["hit10_pct"] = 100 * record["hits_10cm"] / record["laser_pixels"]
            rows.append(record)
        arms[arm] = rows
        views[arm] = {r["frame_id"]:r for r in rows}
        worst = sorted(rows, key=lambda r:r["psnr"])[:5]
        count = sum(row["laser_pixels"] for row in rows)
        assert count == 3444086
        cost = load_json(folder / "evaluation/ply/cost.json")
        summary_row = dict(arm=arm, seed=seed, cameras=len(rows), pixels=640 * 357 * len(rows))
        for metric in metrics:
            values = [r[metric] for r in rows]
            measures = (np.mean(values), *np.quantile(values, [.5, .1, .9]))
            summary_row.update({f"{metric}_{key}":float(value) for key, value in zip(stats, measures)})
        summary_row.update(worst_frame=worst[0]["frame_id"], worst_psnr=worst[0]["psnr"],
                           worst_five_frames=" ".join(str(r["frame_id"]) for r in worst),
                           laser_pixels=count, covered_pixels=sum(r["covered_pixels"] for r in rows),
                           hits_5cm=sum(r["hits_5cm"] for r in rows), hits_10cm=sum(r["hits_10cm"] for r in rows),
                           hit5_pct=100 * sum(r["hits_5cm"] for r in rows) / count,
                           hit10_pct=100 * sum(r["hits_10cm"] for r in rows) / count,
                           surface_model_points=sampled_surface["arms"][arm]["model_points"],
                           surface_laser_points=sampled_surface["arms"][arm]["laser_points"],
                           train_seconds=stats_file["train_seconds"], gaussians=stats_file["final_gaussians"],
                           peak_allocated_gib=stats_file["peak_allocated_gib"],
                           peak_reserved_gib=stats_file["peak_reserved_gib"],
                           ply_bytes=cost["model_bytes"], ply_load_s=cost["load_seconds"],
                           ply_eval_s=cost["validation_and_evaluation_seconds"])
        for direction in ("model_to_laser", "laser_to_model"):
            nn = sampled_surface["arms"][arm][direction]
            summary_row.update({f"{direction}_{stat}_m":nn[stat] for stat in ("mean", "median", "p90")})
        summary.append(summary_row)

    table = []
    for frame in official["dev_ids"]:
        r = dict(frame_id=frame)
        for arm in names:
            row = views[arm][frame]
            r.update({f"{arm}_{key}":row[key] for key in (*metrics, "laser_pixels", "hit5_pct", "hit10_pct")})
        for arm in ("G0", "G1"):
            r.update({f"G3_minus_{arm}_{key}":views["G3"][frame][key] - views[arm][frame][key]
                      for key in (*metrics, "hit5_pct", "hit10_pct")})
        table.append(r)
    save_csv(report / f"g3_seed{seed}_summary.csv", summary)
    save_csv(report / f"g3_seed{seed}_per_view.csv", table)
    grad_rows = load_csv(run / "train/depth_gradient_audit.csv")
    ratios = {}
    for measure in ("total_L1", "total_L2", "weak_L1"):
        ratios[measure] = {}
        for metric in ("base", "weighted"):
            ratios[measure][metric] = float(np.mean([float(row[f"{metric}_{measure}"]) for row in grad_rows]))
        ratios[measure]["ratio_of_means"] = ratios[measure]["weighted"] / ratios[measure]["base"]
    dump(report / f"g3_seed{seed}_gradient_summary.json", dict(sampled_updates=len(grad_rows), fixed_lambda=.1,
         reference="unweighted and weighted depth loss at same G3 render", source_sha256=digest(run / "train/depth_gradient_audit.csv"),
         grad_strength=ratios))

    laser_ref = Path(official["reference"]) / "fixed-laser-depth.npz"
    with np.load(laser_ref, allow_pickle=False) as radii:
        depths = radii["optical_z_m"]
    regional = {group: {name:dict(pixels=0, laser=0, hits=0, mae=0.) for name in names}
                for group in ("conflict_good", "no_conflict_good")}
    for frame, laser in zip(official["dev_ids"], depths):
        with np.load(r1 / "dev_labels" / f"{frame}.npz", allow_pickle=False) as labels:
            acceptable = labels["good"] & labels["train_label_ok"] & (labels["sampled"] > 0)
            near = labels["front_conflict"] > 0
        rgb_target = np.load(r1 / "reopened" / f"target-{frame}.npy", allow_pickle=False)
        for name in names:
            source = (run / "evaluation/pixels" if name == "G3" else r1 / "reopened" / f"{name}-seed{seed}")
            with np.load(source / f"{frame}.npz", allow_pickle=False) as model:
                hits = (model["alpha"] >= .5) & (model["z_m"] > 0) & (np.abs(model["z_m"] - laser) < .05)
                mae = np.abs(model["rgb"] * 255 - rgb_target).mean(-1)
            for group, mask in (("conflict_good", acceptable & near), ("no_conflict_good", acceptable & ~near)):
                bucket = regional[group][name]
                bucket["pixels"] += int(mask.sum())
                bucket["laser"] += int((mask & np.isfinite(laser)).sum())
                bucket["hits"] += int(hits[mask].sum())
                bucket["mae"] += float(mae[mask].sum(dtype=np.float64))
    save_csv(report / f"g3_seed{seed}_targeted_regions.csv", [
        dict(group=group, arm=arm, rgb_pixels=values["pixels"], laser_pixels=values["laser"],
             hit5_pct=100 * values["hits"] / values["laser"], rgb_mae=values["mae"] / values["pixels"])
        for group, results in regional.items() for arm, values in results.items()])

    most_changed = sorted(table, key=lambda r:r["G3_minus_G0_psnr"])[:3]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, constrained_layout=True)
    for arm in ("G0", "G1"):
        axes[0].plot([r["frame_id"] for r in table], [r[f"G3_minus_{arm}_psnr"] for r in table], ".-", label=f"G3−{arm}")
        axes[1].plot([r["frame_id"] for r in table], [r[f"G3_minus_{arm}_hit5_pct"] for r in table], ".-", label=f"G3−{arm}")
    for axis in axes:
        axis.axhline(0, linewidth=.6, color="black")
        axis.legend()
    axes[0].set_ylabel("Δ PSNR (dB)")
    axes[1].set_ylabel("Δ 5 cm hits (pp)")
    axes[1].set_xlabel("Development camera ID")
    fig.suptitle(f"Truck D · seed {seed} · paired common-grid differences")
    fig.savefig(report / "figures" / f"g3_seed{seed}_paired.png", dpi=150)
    plt.close(fig)
    for frame in sorted({56, summary[2]["worst_frame"], most_changed[0]["frame_id"]}):
        originals = [np.load(r1 / "reopened" / f"target-{frame}.npy")[..., ::-1].copy()]
        originals += [cv2.imread(str(dirs[name] / "evaluation/ply" / f"{frame}.png")) for name in names]
        for name, image in zip(("Fixed RGB", *names), originals):
            cv2.rectangle(image, (0, 0), (150, 32), (27, 27, 27), -1)
            cv2.putText(image, name, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .62, (220, 220, 220), 2)
        cv2.imwrite(str(report / "figures" / f"g3_seed{seed}_view{frame}.jpg"), np.hstack(originals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("r1", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--seed", type=int, choices=(42, 43), default=42)
    args = parser.parse_args()
    assemble(args.history, args.r1, args.root, args.report, args.seed)
