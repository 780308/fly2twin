"""Recheck B's training-only interpolation choice at the independent MCU timestamp label."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from audit_clock import WINDOWS, json_save, stats
from pose_interpolation import METHODS, Trajectories, angular_error, relative_body


def run(root):
    device = json.loads((root / "capture_metadata.json").read_text())
    delay = device["mcu_event_control_offset_s"]
    B = json.loads((root / "interpolation_train.json").read_text())
    summary = {"offset_s": delay, "separate_mcu_timestamp_control": True, "scores": {}}
    for window in WINDOWS:
        out = root / window
        matrix = np.array(B[window]["fixed_T_imu_from_camera"])
        with np.load(out / "measurements.npz") as raw, np.load(out / "pairs_train.npz") as pairs:
            trajectory = Trajectories(raw)
            assert not np.any(pairs["ids"] % 5 == 2) and pairs["ids"].max() < 420
            ref = Rotation.from_matrix(pairs["rotation"])
            ns = pairs["times_ns"]
            scores = {}
            ok = np.logical_and.reduce([trajectory.supported(method, ns + round(delay * 1e9)).all(axis=1)
                                        for method in METHODS])
            for method in METHODS:
                rotation, _ = relative_body(trajectory, method, trajectory.seconds(ns[ok]), delay)
                scores[method] = stats(angular_error(rotation, matrix[:3, :3], ref[ok]))
        summary["scores"][window] = {"all_arms_common": int(ok.sum()), "min_p50_p90_p95_max_deg": scores}
    baseline = METHODS[0]
    valid_choices = []
    for method in METHODS[1:]:
        deltas = []
        for metrics in summary["scores"].values():
            values = metrics["min_p50_p90_p95_max_deg"]
            deltas.append(np.array(values[method][1:3]) - values[baseline][1:3])
        if all(median < -.02 and p90 <= .05 for median, p90 in deltas):
            valid_choices.append((np.mean(np.array(deltas)[:, 0]), method))
    summary["selected_by_same_train_rule"] = min(valid_choices)[1] if valid_choices else baseline
    summary["same_selection_as_historical_shift"] = (
        summary["selected_by_same_train_rule"] == B["selected_for_C_without_heldout"])
    json_save(root / "mcu_selection_recheck.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("out", type=Path)
    run(args.parse_args().out)
