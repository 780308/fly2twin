"""Evaluate already-frozen B and C parameters on unfit image-only edges."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from audit_clock import WINDOWS, checksum, json_save, save_csv, stats
from pose_interpolation import METHODS, Trajectories, angular_error, relative_body, transfer_error


def run(root):
    fits = {w: json.loads((root / w / "fit.json").read_text()) for w in WINDOWS}
    frozen_B = json.loads((root / "interpolation_train.json").read_text())
    selected = frozen_B["selected_for_C_without_heldout"]
    rows, summary = [], {}
    for target in WINDOWS:
        out = root / target
        phase2 = frozen_B[target]
        legacy = np.array(phase2["fixed_T_imu_from_camera"])
        fixed_offset = phase2["fixed_offset_s"]
        tr = Trajectories(np.load(out / "measurements.npz"))
        arms = [(method, method, fixed_offset, legacy) for method in METHODS]
        mcu_policy = json.loads((root / "capture_metadata.json").read_text())
        arms.append(("mcu_event_fixed", selected, mcu_policy["mcu_event_control_offset_s"], legacy))
        for source, fit in fits.items():
            c = fit["selected_train_only_candidate"]
            arms.append((f"C_fit_{source}", selected, c["rgb_header_plus_offset_s"],
                         np.array(c["T_imu_from_camera"])))
        summary[target] = {}
        for partition in ("train", "spatial_holdout", "time_holdout"):
            pairpath = out / f"pairs_{partition}.npz"
            with np.load(pairpath) as pairs:
                header_ns = pairs["times_ns"]
                ids = pairs["ids"]
                obs = Rotation.from_matrix(pairs["rotation"])
                direction = pairs["direction"]
            valid = {label: tr.supported(method, header_ns + round(offset * 1e9)).all(axis=1)
                     for label, method, offset, _ in arms}
            common = np.logical_and.reduce(list(valid.values()))
            result = {"pairs": len(common), "common": int(common.sum()), "pair_sha256": checksum(pairpath), "arms": {}}
            for label, method, offset, T in arms:
                r, translation = relative_body(tr, method, tr.seconds(header_ns[common]), offset)
                deg = angular_error(r, T[:3, :3], obs[common])
                directional = transfer_error(r, translation, T[:3, :3], T[:3, 3], direction[common])
                deg_all, direction_all = np.full(len(common), np.nan), np.full(len(common), np.nan)
                deg_all[common] = deg
                direction_all[common] = directional
                rows.extend([target, label, partition, a, b, offset, bool(ok), bool(both),
                             so3 if both else None, orient if both else None]
                            for (a, b), ok, both, so3, orient in
                            zip(ids, valid[label], common, deg_all, direction_all))
                result["arms"][label] = {
                    "timing_support": int(valid[label].sum()), "offset_s": offset,
                    "r_error_deg_min_p50_p90_p95_max": stats(deg),
                    "translation_direction_deg_min_p50_p90_p95_max": stats(directional),
                }
            summary[target][partition] = result
    high, low = [fits[win]["selected_train_only_candidate"] for win in WINDOWS]
    T_hi, T_lo = [np.asarray(p["T_imu_from_camera"]) for p in (high, low)]
    spread = {
        "effective_offsets_difference_ms": abs(high["rgb_header_plus_offset_s"] - low["rgb_header_plus_offset_s"]) * 1000,
        "rotation_deg": np.degrees(Rotation.from_matrix(T_hi[:3, :3].T @ T_lo[:3, :3]).magnitude()),
        "lever_difference_m": float(np.linalg.norm(T_hi[:3, 3] - T_lo[:3, 3])),
        "lever_was_refit_in_both": all(fit["joint"]["translations_fitted"] for fit in fits.values()),
    }
    cross_gate = {}
    for target, opposite in (("high", "low"), ("low", "high")):
        domain = summary[target]["time_holdout"]["arms"]
        b = domain[selected]["r_error_deg_min_p50_p90_p95_max"]
        c = domain[f"C_fit_{opposite}"]["r_error_deg_min_p50_p90_p95_max"]
        cross_gate[target] = {"median_deg_delta_from_B": c[1]-b[1], "p90_deg_delta_from_B": c[2]-b[2],
                              "not_worse_than_B_over_median_0_05_or_p90_0_10deg": c[1] <= b[1]+.05 and c[2] <= b[2]+.10}
    sealed = {
        "B_selected_without_heldout": selected, "reference_pair_errors": summary,
        "C_fit_files_sha256": {key: checksum(root / key / "fit.json") for key in fits},
        "C_parameter_spread": spread, "C_cross_window_diagnostic": cross_gate,
        "C_chain_to_E_passed": (all(all(f["training_chain_gates"].values()) for f in fits.values()) and
            all(c["not_worse_than_B_over_median_0_05_or_p90_0_10deg"] for c in cross_gate.values())),
        "warning": "Different time windows of the same capture and device. B uses legacy shifts whose Phase II fitting included interleaved spatial holdout frames.",
    }
    save_csv(root / "relative_motion_validation.csv", [
        "window", "arm", "image_pair_partition", "left_id", "right_id", "rgb_header_plus_offset_s",
        "arm_pose_supported", "all_arms_common_support", "relative_so3_err_deg", "signed_direction_err_deg",
        ], rows)
    json_save(root / "cross_check.json", sealed)
    print(json.dumps(sealed, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("all", choices=["all"])
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.out)
