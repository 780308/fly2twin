"""Freeze the B comparison and select interpolation from training angular data."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from audit_clock import WINDOWS, json_save, paths, stats
from pose_interpolation import METHODS, Trajectories, angular_error, relative_body


def run(root):
    summary = {}
    for window in WINDOWS:
        out = root / window
        _, _, phase2 = paths(window)
        clock = json.loads((phase2 / "visual_clock/camera_clock.json").read_text())
        matrix = json.loads((out / "transforms.json").read_text())["T_imu_from_camera_phaseII"]
        with np.load(out / "measurements.npz") as raw, np.load(out / "pairs_train.npz") as pairs:
            trajectory = Trajectories(raw)
            ref = Rotation.from_matrix(pairs["rotation"])
            offset = clock["selected_offset_s_from_fit"]
            T = np.array(matrix)
            query_ns = pairs["times_ns"] + round(offset * 1e9)
            supports = {method: trajectory.supported(method, query_ns).all(axis=1) for method in METHODS}
            common = np.logical_and.reduce(list(supports.values()))
            assert common.any()
            scores = {"methods": {}, "fixed_offset_s": offset, "fixed_T_imu_from_camera": matrix,
                      "training_pairs_total": len(common), "training_pairs_common": int(common.sum()),
                      "anchor_error": trajectory.anchor_error, "imu": trajectory.imu_diagnostics}
            for method in METHODS:
                rot, _ = relative_body(trajectory, method, trajectory.seconds(pairs["times_ns"][common]), offset)
                deg = angular_error(rot, T[:3, :3], ref[common])
                scores["methods"][method] = {"supported_pairs": int(supports[method].sum()),
                                            "min_p50_p90_p95_max_deg": stats(deg)}
        summary[window] = scores
    base = METHODS[0]
    # Resolve differences below 0.02 degrees as ties. Select an alternative
    # only if the same direction holds on both windows without a tail penalty.
    choices = []
    for method in METHODS[1:]:
        delta = []
        for metrics in summary.values():
            base_deg = np.array(metrics["methods"][base]["min_p50_p90_p95_max_deg"])
            method_deg = np.array(metrics["methods"][method]["min_p50_p90_p95_max_deg"])
            delta.append((method_deg - base_deg)[1:3])
        if all(median < -.02 and p90 <= .05 for median, p90 in delta):
            choices.append((float(np.mean(np.array(delta)[:, 0])), method))
    summary["selected_for_C_without_heldout"] = min(choices)[1] if choices else base
    json_save(root / "interpolation_train.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("all", choices=["all"])
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.out)
