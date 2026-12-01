"""Audit completed controls and create Day 5 figures from recorded outcomes."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from recon.io.common import digest, dump, load_json as read


HERE = Path(__file__).resolve().parent
TRAIN_ARMS = ("baseline", "no-depth", "no-aniso", "init-16000", "width-480", "no-densification")
CLOUD_ARMS = ("baseline", "voxel-003", "support-3", "agreement-0015", "confidence-q25", "revisit")


def load_rows(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def audit(run, expected_arms):
    baseline_path = run / "baseline/train"
    baseline = read(baseline_path / "identity.json")
    split = baseline["train_frame_ids"]
    settings = baseline["settings"]
    rng = np.random.default_rng(settings["seed"])
    order = np.concatenate([np.asarray(split)[rng.permutation(len(split))]
                            for _ in range((settings["steps"] + len(split) - 1) // len(split))])[:settings["steps"]]
    np.testing.assert_array_equal(np.load(baseline_path / "frame_sequence.npy"), order)
    if set(order) & set(baseline["fixed_dev_frame_ids"]):
        raise ValueError("Development leakage in optimization sequence")
    histogram = {int(fid): int(count) for fid, count in zip(*np.unique(order, return_counts=True))}
    seeds = np.load(baseline_path / "init_indices.npy")
    baseline_resets = [event["strategy_index"] for event in read(baseline_path / "topology_events.json") if event["opacity_reset"]]
    rows = []
    for arm in expected_arms:
        root = run / arm
        out = root / "train"
        identity, stat = (read(out / f"{key}.json") for key in ("identity", "train_stats"))
        resources = [read(root / f"{key}-resource.json") for key in ("train", "reopen")]
        if any(item["exit_code"] or item["failure"] for item in resources):
            raise ValueError(f"{arm}: GPU stage failed")
        if any(identity[key] != baseline[key] for key in ("normalization", "train_frame_ids", "fixed_dev_frame_ids", "depth_cache")):
            raise ValueError(f"{arm}: fixed split, depth cache or normalization changed")
        np.testing.assert_array_equal(np.load(out / "frame_sequence.npy"), order)
        with np.load(out / "train_visits.npz") as visits:
            assert dict(zip(visits["frame_ids"], visits["visits"])) == histogram
        if identity["initial_cloud"] == baseline["initial_cloud"]:
            np.testing.assert_array_equal(np.load(out / "init_indices.npy"), seeds[:identity["actual_initial"]])
        events = read(out / "topology_events.json")
        assert [event["strategy_index"] for event in events if event["opacity_reset"]] == baseline_resets
        unique_groups = {"means", "scales", "opacities", "quats", "sh0", "shN"}
        assert stat["gaussian_optimizer_step_calls"] == dict.fromkeys(unique_groups, settings["steps"])
        assert stat["camera_optimizer_step_calls"] == 0
        counts = {key: sum(e[key] for e in events) for key in ("duplicated", "split", "pruned")}
        assert identity["actual_initial"] + counts["duplicated"] + counts["split"] - counts["pruned"] == stat["final_gaussians"]
        if arm == "no-densification":
            assert not any(counts.values())
        scores = read(root / "evaluation/ply/summary.json")
        initial_scores = read(root / "evaluation/initial/summary.json")
        assert scores["fixed_poses"] and scores["resolution"] == [640, 357] and scores["views"] == len(baseline["fixed_dev_frame_ids"])
        geometry = load_rows(root / "evaluation/geometry.csv")
        denominators = [int(row["laser_pixels"]) for row in geometry]
        assert [int(row["frame_id"]) for row in geometry] == baseline["fixed_dev_frame_ids"]
        assert denominators == list(read(run / "geometry/geometry.json")["laser_depth_pixels"].values())
        geom_hits, geom_covered = (sum(int(entry[key]) for entry in geometry) for key in ("hits_5cm", "covered_pixels"))
        reload_stats = read(root / "evaluation/ply/reload.json")
        exported = root / "export"
        scene = read(exported / "scene.json")
        source_camera = next(Path(file) for file in identity["inputs"] if file.endswith("/prepared/cameras.npz"))
        with np.load(source_camera, allow_pickle=False) as prepared, np.load(exported / scene["cameras"], allow_pickle=False) as replay:
            for key in ("frame_ids", "c2w", "K", "resolution"):
                np.testing.assert_array_equal(replay[key], prepared[key])
        assert scene["capture_corridor"]["training_frame_ids"] == split
        assert scene["gaussian_count"] == stat["final_gaussians"]
        assert digest(exported / scene["preferred_model"]["path"]) == reload_stats["source_sha256"]
        d_stats = read(out / "final-statistics.json")
        rows.append(dict(
            arm=arm, initial=identity["actual_initial"], final=stat["final_gaussians"],
            psnr_start=initial_scores["metrics"]["psnr"]["mean"],
            **{key: value["mean"] for key, value in scores["metrics"].items()},
            best_frame=scores["best"]["frame_id"], best_psnr=scores["best"]["psnr"],
            worst_frame=scores["worst"]["frame_id"], worst_psnr=scores["worst"]["psnr"],
            laser_matches_5cm=geom_hits, laser_pixels=sum(denominators),
            laser_match_pct=geom_hits / sum(denominators) * 100,
            laser_covered_pixels=geom_covered, laser_coverage_pct=geom_covered / sum(denominators) * 100,
            depth_error_median_of_view_medians_m=float(np.median([float(r["median_abs_err_m"]) for r in geometry])),
            opacity_median=d_stats["opacity"][3], axis_median_work=d_stats["axis_max_work"][3],
            axis_ratio_p90=d_stats["axis_ratio"][5], refined=sum(e["refined"] for e in events),
            **counts, reset_count=len(baseline_resets),
            reload_max_8bit=reload_stats["max_channel"], reload_worst_mean_8bit=reload_stats["worst_frame_mean"],
            train_time_s=stat["train_seconds"], train_peak_pytorch_gib=stat["peak_reserved_gib"],
            stage_wall_s=sum(item["wall_seconds"] for item in resources),
            max_gpu_temp_c=max(item["maximum_temperature_c"] for item in resources),
            min_free_mib=min(item["minimum_free_mib"] for item in resources),
            max_device_delta_mib=max(item["device_used_delta_mib"] for item in resources)))
    return rows, histogram


def curves(run, path, arms):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for arm in arms:
        rows = load_rows(run / arm / "train/curve.csv")
        steps = np.asarray([int(row["step"]) for row in rows])
        for axis, key in zip(axes.flat, ("rgb", "depth", "aniso", "gaussians")):
            values = np.asarray([float(row[key]) for row in rows])
            if key == "depth" and arm == "no-depth":
                continue
            if key != "gaussians":
                # Mean over five recorded samples spanning about 25 iterations.
                values = np.convolve(values, np.ones(5)/5, mode="valid")
                domain = steps[4:]
            else:
                domain = steps
            axis.plot(domain, values, label=arm, linewidth=1.4)
            axis.set_xlabel("Adam iteration")
            axis.set_title({"rgb":"RGB loss", "depth":"Inverse optical-z Pearson loss", "aniso":"Anisotropy loss (unweighted)",
                            "gaussians":"Live Gaussian count"}[key])
            axis.grid(alpha=.2)
    axes[1, 1].legend(fontsize=8, ncol=2)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def distribution_plot(run, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7), constrained_layout=True)
    fields = ("opacity", "axis_max_work", "axis_ratio")
    bins = (np.linspace(0, 1, 35), np.geomspace(1e-4, .5, 45), np.geomspace(1, 80, 40))
    for arm, stage in (("baseline", "initial"), ("baseline", "final"), ("no-aniso", "final"),
                       ("no-densification", "final"), ("voxel-003", "final")):
        with np.load(run / arm / "train" / f"{stage}-statistics.npz") as stats:
            for i, (ax, name, edges) in enumerate(zip(axes, fields, bins)):
                values = stats[name]
                weights = np.ones_like(values) / len(values) * 100
                ax.hist(values, edges, weights=weights, histtype="step", label=f"{arm} / {stage}", linewidth=1.5)
                if i:
                    ax.set_xscale("log")
                ax.set_xlabel(("Activated opacity", "Maximum axis sigma (work units)", "Maximum / minimum axis")[i])
                ax.set_ylabel("All Gaussians per bin (%)")
        axes[0].legend(fontsize=8)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def events_and_visits(run, histogram, path):
    fig, (a, b) = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    ev = read(run / "baseline/train/topology_events.json")
    x = [row["optimizer_iteration"] for row in ev]
    for key in ("duplicated", "split", "pruned"):
        a.plot(x, [row[key] for row in ev], label=key, linewidth=1.1)
    for idx, row in enumerate([row for row in ev if row["opacity_reset"]]):
        a.axvline(row["optimizer_iteration"], color="grey", alpha=.4, linestyle="--",
                  label="opacity reset" if idx == 0 else None)
    a.set(xlabel="Adam iteration completed", ylabel="Gaussians touched", title="Baseline topology events")
    a.legend()
    b.bar(list(histogram), list(histogram.values()), color="#366A71")
    b.set(xlabel="Training frame ID (gaps indicate held-out views)", ylabel="Visits", ylim=(0, 14),
          title="Identical image visit counts across all arms")
    b.set_xticks(np.arange(0, 47, 4))
    fig.savefig(path, dpi=145)
    plt.close(fig)


def view_sheet(run, rows, path, arms):
    chosen = [next(row for row in rows if row["arm"] == arm) for arm in arms]
    fig, axes = plt.subplots(len(chosen), 2, figsize=(14, 2.05*len(chosen)), constrained_layout=True)
    for columns, row in zip(axes, chosen):
        for axis, which in zip(columns, ("worst", "best")):
            frame = row[f"{which}_frame"]
            axis.imshow(Image.open(run / row["arm"] / "evaluation/ply" / f"{frame}-pair.jpg"))
            axis.set_title(f"{row['arm']}  ·  {which} frame {frame}  ·  {row[f'{which}_psnr']:.2f} dB")
            axis.axis("off")
    fig.savefig(path, dpi=125)
    plt.close(fig)


def outcomes(rows, path):
    fig, ax = plt.subplots(figsize=(8.5, 5.8), constrained_layout=True)
    for row in rows:
        classes = (row["arm"] == "baseline", row["arm"] in CLOUD_ARMS)
        color = "#000000" if classes[0] else "#527DB1" if classes[1] else "#B3542D"
        x, y = row["psnr"], row["laser_match_pct"]
        ax.scatter(x, y, color=color)
        offset = {"baseline": (5, -8), "voxel-003": (5, 4), "init-16000": (5, -13),
                  "agreement-0015": (5, 5), "no-depth": (5, 5), "width-480": (-64, 3),
                  "no-densification": (-85, 7)}.get(row["arm"], (5, 4))
        ax.annotate(row["arm"], (x, y), xytext=offset, textcoords="offset points", fontsize=8)
    ax.set(xlabel="Fixed-view RGB PSNR (dB)", ylabel="Scan pixels with predicted depth within 5 cm (%)")
    ax.margins(.15)
    ax.grid(alpha=.25)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main(run):
    arms = read(HERE / "matrix.json")["arms"]
    rows, visits = audit(run, arms)
    figures = run / "figures"
    figures.mkdir(exist_ok=True)
    with (run / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    dump(run / "summary.json", {"paired": True, "arms": rows, "visits": visits})
    curves(run, figures / "training-curves.jpg", TRAIN_ARMS)
    curves(run, figures / "fusion-curves.jpg", CLOUD_ARMS)
    distribution_plot(run, figures / "Gaussian-distributions.jpg")
    events_and_visits(run, visits, figures / "topology-and-visits.jpg")
    view_sheet(run, rows, figures / "training-views.jpg", TRAIN_ARMS)
    view_sheet(run, rows, figures / "fusion-views.jpg", CLOUD_ARMS)
    outcomes(rows, figures / "appearance-and-geometry.jpg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    main(args.run)
