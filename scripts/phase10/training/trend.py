"""Compare full development checkpoints on the frozen views and detail regions."""

import argparse
import csv
from pathlib import Path
from statistics import mean

from recon.io.common import dump
from .inputs import TRAINING, read


def point(run, step):
    score = run / f"score_{step:06d}"
    evaluation = read(score / "evaluation.json")
    joint = evaluation["equal_weight_joint"]
    if not evaluation["full_development_evaluation"] or joint["frames"] != 182:
        raise ValueError(f"Full paired development data required in {score}")
    arm = evaluation["arm"]
    with (score / "roi.csv").open(newline="") as stream:
        details = {(row["split"], row["frame_id"], row["label"]): float(row["lpips_alex"])
                   for row in csv.DictReader(stream) if row["arm"] == arm and row["label"] != "中心"}
    return {
        "step": step,
        **joint["metrics"][arm],
        "fixed_r0_tail_lpips": mean(row["paired_tail_lpips"] for row in evaluation["deltas"]),
        "fixed_detail_lpips": mean(details.values()),
        "passed_numeric_gates": joint["gates_pass"],
        "evaluation": str(score / "evaluation.json"),
    }, details


def intervals(run, steps):
    measurements = [point(run, step) for step in steps]
    comparisons = []
    for (earlier, old_details), (later, new_details) in zip(measurements, measurements[1:]):
        if old_details.keys() != new_details.keys():
            raise ValueError("The detail roster changed between checkpoints")
        psnr_gain = later["psnr_db"] - earlier["psnr_db"]
        lpips_reduction = earlier["lpips_alex"] - later["lpips_alex"]
        comparisons.append({
            "start_step": earlier["step"], "end_step": later["step"],
            "psnr_gain_db": psnr_gain, "lpips_reduction": lpips_reduction,
            "fixed_r0_tail_lpips_reduction": earlier["fixed_r0_tail_lpips"] - later["fixed_r0_tail_lpips"],
            "own_tail_lpips_reduction": earlier["own_worst_fifth_lpips"] - later["own_worst_fifth_lpips"],
            "fixed_detail_lpips_reduction": earlier["fixed_detail_lpips"] - later["fixed_detail_lpips"],
            "details": [{"split": split, "frame": frame, "label": label,
                         "lpips_reduction": old - new_details[split, frame, label]}
                        for (split, frame, label), old in old_details.items()],
            "below_both_numeric_plateau_thresholds": (later["step"] - earlier["step"] == 5000
                                                       and psnr_gain < .10 and lpips_reduction < .003),
        })
    return {"run": str(run), "full_dev_frames": 182, "points": [p for p, _ in measurements],
            "intervals": comparisons,
            "quantitative_threshold_note": "The frozen plateau rule also requires visual and tail review of both intervals."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("output", type=Path)
    parser.add_argument("steps", type=int, nargs="+")
    args = parser.parse_args()
    dump(args.output, intervals(TRAINING / args.run, args.steps))
