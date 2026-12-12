"""Summarize native development comparisons, fit curves and active GPU timing."""

import argparse
import csv
from pathlib import Path
import shutil

from recon.io.common import dump
from .inputs import TRAINING, read


def build(work, output):
    rows, timing, curves = [], [], {}
    for run in sorted(work.glob("*-seed*")):
        if not run.is_dir():
            continue
        if (run / "curve.json").exists():
            curves[run.name] = read(run / "curve.json")
        curve_times = {row["iteration"]: row["train_seconds"] for row in curves.get(run.name, [])}
        time_rows = {}
        for receipt_path in sorted(run.glob("segment_*.json")):
            item = read(receipt_path)
            timing.append(dict(run=run.name, path=str(receipt_path), **item))
            time_rows[item["iteration"]] = item
        for evaluation_path in sorted(run.glob("score_*/evaluation.json")):
            score = read(evaluation_path)
            if "equal_weight_joint" not in score:
                continue
            step = int(evaluation_path.parent.name.split("_")[1])
            joint = score["equal_weight_joint"]
            comparison = joint["comparison"]
            child = joint["metrics"][score["arm"]]
            render_path = run / f"dev_{step:06d}/render_receipt.json"
            render_artifact = read(render_path)
            rows.append(dict(run=run.name, iterations=step,
                             full_dev=score["full_development_evaluation"], frames=joint["frames"],
                             gaussians=render_artifact["gaussians"],
                             psnr_db=child["psnr_db"], ssim=child["ssim"], lpips_alex=child["lpips_alex"],
                             coverage=child["coverage"], common_z_p50_m=child["common_z_p50_m"],
                             common_z_p90_m=child["common_z_p90_m"],
                             own_tail_lpips=child["own_worst_fifth_lpips"],
                             numeric_promotion=score["full_development_evaluation"] and joint["gates_pass"],
                             training_seconds=time_rows.get(step, {}).get("train_seconds", curve_times.get(step)),
                             render_seconds=render_artifact["seconds"], score_seconds=score["seconds"],
                             **comparison, source=str(evaluation_path)))
    if not rows:
        raise ValueError("No measured development checkpoint found")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "dev_scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    times = {}
    for item in timing:
        times[item["run"]] = max(times.get(item["run"], 0.), item["train_seconds"])
    dump(output / "gpu_training_time.json", {"runs_train_seconds": times, "active_train_seconds": sum(times.values()),
                                          "segments": timing, "work": str(work.resolve()),
                                          "disk_free_gib": shutil.disk_usage(work).free / 2**30})
    plot(output / "curves.png", rows, curves)


def plot(path, scores, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, layout="constrained", figsize=(10, 6.5))
    full = {}
    for row in scores:
        if row["full_dev"]:
            full.setdefault(row["run"], []).append(row)
    for run, rows in curves.items():
        step = [row["iteration"] for row in rows]
        rgb = [row["rgb_loss"] for row in rows]
        count = [row["gaussians"] / 1_000_000 for row in rows]
        line, = axes[0, 0].plot(step, rgb, label=run, linewidth=1)
        axes[0, 1].plot(step, count, color=line.get_color(), linewidth=1)
        if run in full:
            xs = [row["iterations"] for row in full[run]]
            for axis, metric in ((axes[1, 0], "psnr_db"), (axes[1, 1], "lpips_alex")):
                axis.plot(xs, [row[metric] for row in full[run]], color=line.get_color(), marker="o")
    axes[0, 0].set(ylabel="Training RGB loss")
    axes[0, 1].set(ylabel="Gaussians (millions)")
    axes[1, 0].set(ylabel="Dev PSNR (dB)")
    axes[1, 1].set(ylabel="Dev LPIPS Alex")
    for axis in axes.flat:
        axis.set(xlabel="Optimizer updates")
        axis.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--work", type=Path, default=TRAINING)
    args = parser.parse_args()
    build(args.work, args.output)
