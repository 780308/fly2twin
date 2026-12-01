"""Verify and summarize the six independently reopened full-scale experiments."""

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from recon.io.common import digest, dump, load_json


def read_csv(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def quantiles(values):
    p10, median, p90 = np.percentile(values, [10, 50, 90])
    return dict(mean=float(np.mean(values)), median=float(median), p10=float(p10), p90=float(p90))


def verify_run(run, matrix):
    for stage in ("train", "export", "checkpoint", "reopen", "video"):
        resource = load_json(run / f"{stage}-resource.json")
        if resource["exit_code"] != 0 or resource["failure"] is not None:
            raise ValueError(f"{run.name}: {stage} failed")
        if resource["reserve_mib"] is not None and resource["minimum_free_mib"] < resource["reserve_mib"]:
            raise ValueError(f"{run.name}: {stage} violated GPU reserve")
    train = run / "train"
    stats = load_json(train / "train_stats.json")
    identity = load_json(train / "identity.json")
    if (stats["completed_steps"] != 15000 or stats["train_frames"] != 220 or stats["test_frames"] != 31
            or set(stats["gaussian_optimizer_step_calls"].values()) != {15000}
            or set(stats["gaussian_optimizer_step_calls"]) != {"means", "scales", "quats", "opacities", "sh0", "shN"}
            or stats["camera_optimizer_step_calls"]):
        raise ValueError(f"{run.name}: incomplete optimizer accounting")
    if (identity["train_ids"] != matrix["train_ids"] or identity["dev_ids"] != matrix["dev_ids"]
            or identity["initial_points"] != 40000 or identity["initial_sampling_seed"] != 42):
        raise ValueError(f"{run.name}: changed frozen frame IDs or initializer budget")
    sequence = np.load(train / "frame_sequence.npy", allow_pickle=False)
    with np.load(train / "train_visits.npz", allow_pickle=False) as visits:
        unique, counts = np.unique(sequence, return_counts=True)
        np.testing.assert_array_equal(visits["frame_ids"], matrix["train_ids"])
        np.testing.assert_array_equal(visits["frame_ids"], unique)
        np.testing.assert_array_equal(visits["visits"], counts)
        if len(sequence) != 15000 or counts.min() != 68 or counts.max() != 69:
            raise ValueError(f"{run.name}: incorrect per-frame visits")
    if not all((train / filename).stat().st_size > 0 for filename in ("step-2000.pt", "step-4000.pt", "final.pt")):
        raise ValueError(f"{run.name}: missing checkpoint")
    curves = read_csv(train / "curve.csv")
    if [int(row["step"]) for row in curves] != [1, *range(250, 15001, 250)]:
        raise ValueError(f"{run.name}: incomplete training curve")
    topology = load_json(train / "topology_events.json")
    after = stats["final_gaussians"]
    if topology[-1]["gaussians"] != after:
        raise ValueError(f"{run.name}: topology and final count disagree")
    config = load_json(train / "config.json")
    plan = load_json(train / "initial_model.json")["plan"]
    if (config["steps"] != 15000 or config["resolution"] != [640, 357] or config["seed"] != identity["seed"]
            or config["depth_lambda"] != matrix["variant_arms"][identity["arm"]]["depth_lambda"]
            or config["aniso_lambda"] != .1 or not config["strategy"]["densification_enabled"]
            or plan["strategy"] != dict(refine_start_iter=250, refine_stop_iter=7500, reset_every=1500, refine_every=50)
            or plan["sh_interval"] != 500 or config["pose_opt"] or config["packed"]):
        raise ValueError(f"{run.name}: production training settings changed")
    if [event["strategy_index"] for event in topology if event["opacity_reset"]] != [1500, 3000, 4500, 6000]:
        raise ValueError(f"{run.name}: unexpected opacity reset schedule")
    final = run / "evaluation/final"
    ply = run / "evaluation/ply"
    appearance = read_csv(ply / "views.csv")
    checkpoint_views = read_csv(final / "views.csv")
    depth = read_csv(run / "evaluation/geometry.csv")
    for records in (appearance, checkpoint_views, depth):
        if [int(row["frame_id"]) for row in records] != matrix["dev_ids"]:
            raise ValueError(f"{run.name}: missing or shuffled development views")
    for row in appearance:
        if (int(row["valid_pixels"]) != 228480 or int(row["ssim_centers"]) != 218610
                or not (ply / f"{row['frame_id']}.png").is_file()):
            raise ValueError(f"{run.name}: changed RGB evaluation mask or render missing")
    reload = load_json(ply / "reload.json")
    export = run / "export/gaussians.ply"
    fingerprint = digest(export)
    if reload["source_sha256"] != fingerprint or reload["worst_frame_mean"] > .1:
        raise ValueError(f"{run.name}: full PLY reload check failed")
    scenes = load_json(run / "export/scene.json")
    if scenes["gaussian_count"] != after:
        raise ValueError(f"{run.name}: exported Gaussian count differs")
    video = load_json(run / "video/report.json")
    if video["source_sha256"] != fingerprint or video["decoded_frames"] != 720:
        raise ValueError(f"{run.name}: walkthrough source or frame count changed")
    trajectory = read_csv(run / "video/per-frame.csv")
    if len(trajectory) != 720:
        raise ValueError(f"{run.name}: incomplete walkthrough metrics")
    depth_counts = {key: sum(int(row[key]) for row in depth) for key in ("laser_pixels", "covered_pixels", "hits_5cm", "hits_10cm")}
    laser = load_json(Path(matrix["reference"]) / "geometry.json")
    if {row["frame_id"]: int(row["laser_pixels"]) for row in depth} != laser["laser_depth_pixels"]:
        raise ValueError(f"{run.name}: changed laser denominator")
    appearances = {key: quantiles([float(row[key]) for row in appearance]) for key in ("psnr", "ssim", "lpips_alex")}
    worst5 = sorted(appearance, key=lambda row: float(row["psnr"]))[:5]
    losses = load_json(train / "prior_pixels.json")
    if (identity["arm"] == "G1" and losses) or (identity["arm"] != "G1" and {int(key) for key in losses} != set(matrix["train_ids"])):
        raise ValueError(f"{run.name}: wrong training depth observations")
    train_gpu = load_json(run / "train-resource.json")
    cost = load_json(ply / "cost.json")
    summary = dict(run=run.name, arm=identity["arm"], seed=identity["seed"],
                   **{f"{metric}_{stat}": value for metric, values in appearances.items() for stat, value in values.items()},
                   worst_psnr=float(worst5[0]["psnr"]), worst_frame=int(worst5[0]["frame_id"]), **depth_counts,
                   hit_5cm=depth_counts["hits_5cm"]/depth_counts["laser_pixels"],
                   hit_10cm=depth_counts["hits_10cm"]/depth_counts["laser_pixels"],
                   rendered_depth_coverage=depth_counts["covered_pixels"]/depth_counts["laser_pixels"],
                   train_seconds=stats["train_seconds"], train_stage_wall_seconds=train_gpu["wall_seconds"],
                   torch_peak_allocated_gib=stats["peak_allocated_gib"], torch_peak_reserved_gib=stats["peak_reserved_gib"],
                   minimum_device_free_mib=train_gpu["minimum_free_mib"], max_device_temperature_c=train_gpu["maximum_temperature_c"],
                   peak_device_used_delta_mib=train_gpu["gpu_admission"]["free_mib"]-train_gpu["minimum_free_mib"],
                   gaussians=after, ply_bytes=export.stat().st_size, ply_load_seconds=cost["load_seconds"],
                   ply_eval_seconds=cost["validation_and_evaluation_seconds"], reload_worst_mean_8bit=reload["worst_frame_mean"],
                   capture_rgb_mae_p90=quantiles([float(row["adjacent_rgb_mae"]) for row in trajectory
                                                 if row["segment"] == "capture" and row["adjacent_rgb_mae"]])["p90"],
                   exploration_rgb_mae_p90=quantiles([float(row["adjacent_rgb_mae"]) for row in trajectory
                                                    if row["segment"] == "exploration" and row["adjacent_rgb_mae"]])["p90"],
                   worst_capture_low_alpha=video["worst_alpha"]["capture"]["alpha_lt_01"],
                   worst_exploration_low_alpha=video["worst_alpha"]["exploration"]["alpha_lt_01"],
                   **{key: sum(event[key] for event in topology) for key in ("duplicated", "split", "pruned", "opacity_reset")})
    per_view = [dict(run=run.name, **rgb, **{key: value for key, value in z.items() if key != "frame_id"})
                for rgb, z in zip(appearance, depth)]
    return summary, per_view, [dict(run=run.name, **row) for row in curves], worst5


def plot(root, rows, curves):
    colors = {"G0": "#20639b", "G1": "#b7532b", "G2": "#22876f"}
    fig, ax = plt.subplots(figsize=(7.4, 5.2), layout="constrained")
    for row in rows:
        mark = "o" if row["seed"] == 42 else "s"
        x, y = row["psnr_mean"], 100*row["hit_5cm"]
        ax.scatter(x, y, s=100, marker=mark, color=colors[row["arm"]])
        ax.annotate(row["run"], (x, y), xytext=(6, 7), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Mean fixed-view PSNR (dB)", ylabel="Laser expected-depth hit rate at 5 cm (%)")
    ax.grid(alpha=.25)
    fig.savefig(root / "pareto.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10.3, 7.5), layout="constrained")
    for row in rows:
        selected = [item for item in curves if item["run"] == row["run"]]
        for ax, (field, title) in zip(axes.flat, (("rgb", "RGB loss"), ("inverse_depth", "Inverse-depth loss"),
                                                ("gaussians", "Live Gaussians"), ("peak_reserved_gib", "Peak GPU reservation (GiB)"))):
            ax.plot([int(item["step"]) for item in selected], [float(item[field]) for item in selected],
                    color=colors[row["arm"]], linestyle="-" if row["seed"] == 42 else "--", label=row["run"])
            ax.set(xlabel="Optimizer updates", ylabel=title)
            ax.grid(alpha=.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8)
    fig.savefig(root / "training-curves.png", dpi=170)
    plt.close(fig)


def fixed_view_panels(root, matrix, per_view):
    manifest = load_json(Path(matrix["prepared"]) / "manifest.json")
    rgb_paths = {row["frame_id"]: Path(matrix["prepared"]) / row["path"] for row in manifest["frames"]}
    panels = {}
    for seed in matrix["seeds"]:
        runs = {arm: f"{arm}-seed{seed}" for arm in matrix["variant_arms"]}
        views = {arm: {int(row["frame_id"]): row for row in per_view if row["run"] == name}
                 for arm, name in runs.items()}
        baseline = views["G0"]
        worst = min(baseline, key=lambda fid: float(baseline[fid]["psnr"]))
        regressions = {arm: min(baseline, key=lambda fid: float(views[arm][fid]["psnr"])-float(baseline[fid]["psnr"]))
                       for arm in ("G1", "G2")}
        panels[str(seed)] = {"baseline_worst_frame": worst, "paired_largest_drop_frames": regressions}
        rows = []
        for fid in dict.fromkeys((worst, *regressions.values())):
            items = [(rgb_paths[fid], f"Frame {fid} | fixed RGB")]
            for arm, name in runs.items():
                score = float(views[arm][fid]["psnr"])
                items.append((root / name / "evaluation/ply" / f"{fid}.png", f"{arm} seed {seed} | {score:.2f} dB"))
            tiles = []
            for path, caption in items:
                source = cv2.imread(str(path))
                if source is None:
                    raise FileNotFoundError(path)
                tile = cv2.resize(source, (448, 250), interpolation=cv2.INTER_AREA)
                tile = cv2.copyMakeBorder(tile, 0, 26, 0, 0, cv2.BORDER_CONSTANT, value=(23, 28, 31))
                cv2.putText(tile, caption, (8, 268), cv2.FONT_HERSHEY_SIMPLEX, .5, (230, 233, 235), 1, cv2.LINE_AA)
                tiles.append(tile)
            rows.append(np.hstack(tiles))
        if not cv2.imwrite(str(root / f"seed{seed}_fixed_defects.jpg"), np.vstack(rows)):
            raise OSError(f"Could not write the seed {seed} fixed-view contact sheet")
    return panels


def summarize(root):
    matrix = load_json(root / "frozen.json")
    summaries, per_view, curves, worst = [], [], [], {}
    pairs = []
    metrics = ("psnr_mean", "ssim_mean", "lpips_alex_mean", "worst_psnr", "hit_5cm", "hit_10cm", "train_seconds",
               "peak_device_used_delta_mib", "gaussians", "ply_bytes", "ply_load_seconds", "capture_rgb_mae_p90")
    for seed in matrix["seeds"]:
        by_arm = {}
        models = {}
        sequences = {}
        for arm in matrix["variant_arms"]:
            run = root / f"{arm}-seed{seed}"
            record, views, curve, worst_views = verify_run(run, matrix)
            by_arm[arm] = record
            summaries.append(record)
            per_view.extend(views)
            curves.extend(curve)
            worst[run.name] = worst_views
            models[arm] = load_json(run / "train/initial_model.json")
            sequences[arm] = digest(run / "train/frame_sequence.npy")
        if (models["G0"] != models["G1"] or len(set(sequences.values())) != 1
                or models["G0"]["parameter_sha256"]["means"] == models["G2"]["parameter_sha256"]["means"]):
            raise ValueError(f"seed {seed}: initializer or frame order violates the comparison")
        for arm in ("G1", "G2"):
            pairs.append(dict(seed=seed, comparison=f"{arm}-G0", **{key: by_arm[arm][key]-by_arm["G0"][key] for key in metrics}))
    axes = {"psnr_mean": 1, "ssim_mean": 1, "lpips_alex_mean": -1, "worst_psnr": 1, "hit_5cm": 1, "hit_10cm": 1,
            "train_seconds": -1, "peak_device_used_delta_mib": -1, "ply_bytes": -1}
    for row in summaries:
        value = np.array([row[key]*direction for key, direction in axes.items()])
        other_values = np.array([[other[key]*direction for key, direction in axes.items()] for other in summaries])
        row["pareto_dominated"] = bool(np.any(np.all(other_values >= value, axis=1) & np.any(other_values > value, axis=1)))
    write_csv(root / "summary.csv", summaries)
    write_csv(root / "paired_metrics.csv", pairs)
    write_csv(root / "per-view.csv", per_view)
    write_csv(root / "curves.csv", curves)
    dump(root / "validation.json", dict(run_count=len(summaries), view_count=len(per_view), curve_count=len(curves),
         paired_initialization_and_frame_order_verified=True, pareto_directions=axes, worst_5_by_psnr=worst,
         fixed_view_panels=fixed_view_panels(root, matrix, per_view)))
    plot(root, summaries, curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root.resolve(strict=True))
