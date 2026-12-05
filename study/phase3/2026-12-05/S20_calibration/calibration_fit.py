"""Fit train-only RGB effective time offset and camera-to-IMU hand-eye."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from audit_clock import WINDOWS, checksum, json_save, save_csv, stats
from pose_interpolation import Trajectories, angular_error, relative_body, transfer_error


GRID = np.round(np.arange(-.300, .3001, .005), 6)
NEAR_DEG = .20
TRAIN_BLOCKS = (0, 105, 210, 315, 420)
ROT_SIGMA_RAD = np.radians(1.)
TRANS_SIGMA_M = .05


def tangent(res_rel, rb, basis):
    pred = Rotation.from_matrix(basis.T @ rb @ basis)
    return (res_rel.inv() * pred).as_rotvec()


def rot_fit(rb, visual, start):
    def objective(delta):
        basis = start @ Rotation.from_rotvec(delta).as_matrix()
        return tangent(visual, rb, basis).ravel() / ROT_SIGMA_RAD

    result = least_squares(objective, np.zeros(3), loss="soft_l1", max_nfev=120)
    basis = start @ Rotation.from_rotvec(result.x).as_matrix()
    return result, basis


def rot_distance(a, b):
    return float(np.degrees(Rotation.from_matrix(a.T @ b).magnitude()))


def trans_system(rb, qb, r, visual_dir):
    body_dir = visual_dir @ r.T
    P = np.eye(3) - body_dir[:, :, None] * body_dir[:, None, :]
    A = P @ (rb - np.eye(3))
    y = (P @ qb[..., None])[..., 0]
    return A, y


def trans_fit(rb, qb, r, visual_dir, start):
    A, y = trans_system(rb, qb, r, visual_dir)
    cost = lambda t: ((A @ t + y) / TRANS_SIGMA_M).ravel()
    return least_squares(cost, start, loss="soft_l1", max_nfev=100), A


def singular_values(matrix):
    return np.linalg.svd(matrix, full_matrices=False, compute_uv=False)


def summarize_profile(offsets, medians):
    medians = np.asarray(medians)
    best = int(np.argmin(medians))
    choices = np.flatnonzero(medians <= medians[best] + NEAR_DEG)
    intervals = np.split(choices, np.flatnonzero(np.diff(choices) > 1) + 1)
    return {
        "best_s": float(offsets[best]), "best_median_deg": float(medians[best]),
        "near_optimal_intervals_s": [offsets[c[[0, -1]]].tolist() for c in intervals],
        "near_optimal_full_width_ms": float(np.ptp(offsets[choices]) * 1000),
        "best_is_search_boundary": best in (0, len(medians)-1),
    }


def joint_fit(trajectory, method, times, visual, directions, start_R, vendor_t,
              seed_t, seed_s, centre_s):
    use_t = seed_t is not None
    lower = np.r_[[-1.]*3, centre_s * 100 - 1.]
    upper = np.r_[[1.]*3, centre_s * 100 + 1.]
    seed = np.r_[[0.]*3, seed_s * 100]
    if use_t:
        # 30 cm about the vendor arm per axis, for the bounded diagnostic only.
        lower = np.r_[lower, (vendor_t - .30) / .10]
        upper = np.r_[upper, (vendor_t + .30) / .10]
        seed = np.r_[seed, seed_t / .10]

    def unpack(x):
        r = start_R @ Rotation.from_rotvec(x[:3] * np.radians(8)).as_matrix()
        t = x[4:7] * .10 if use_t else vendor_t
        return r, t, x[3] * .01

    def cost(x):
        r, t, shift = unpack(x)
        rb, qb = relative_body(trajectory, method, times, shift)
        orient = (tangent(visual, rb, r) / ROT_SIGMA_RAD).ravel()
        if not use_t:
            return orient
        A, y = trans_system(rb, qb, r, directions)
        return np.r_[orient, ((A @ t + y) / TRANS_SIGMA_M).ravel()]

    result = least_squares(cost, np.clip(seed, lower + 1e-8, upper - 1e-8),
                           bounds=(lower, upper), loss="soft_l1", max_nfev=120)
    return result, unpack(result.x)


def block_fit(trajectory, method, t, ids, visual, dt, r):
    blocks = np.digitize(ids[:, 0], TRAIN_BLOCKS[1:-1])
    rb, qb = relative_body(trajectory, method, t, dt)
    output = []
    for block in range(len(TRAIN_BLOCKS)-1):
        picked = blocks == block
        item = {"first_sample": TRAIN_BLOCKS[block], "last_sample_exclusive": TRAIN_BLOCKS[block+1],
                "fit_pairs": int(picked.sum()), "fixed_r_clock": None, "block_R_delta_deg": None,
                "block_t_m": None}
        if picked.sum() >= 8:
            medians = [np.median(angular_error(relative_body(trajectory, method, t[picked], offset)[0],
                                               r, visual[picked])) for offset in GRID]
            item["fixed_r_clock"] = summarize_profile(GRID, medians)
            fitting = ~picked
            _, R_block_out = rot_fit(rb[fitting], visual[fitting], r)
            item["leave_one_block_out_R_delta_deg"] = rot_distance(r, R_block_out)
            item["block_R_delta_deg"] = rot_distance(r, rot_fit(rb[picked], visual[picked], r)[1])
        output.append(item)
    return output, blocks


def export_candidate(offset, r, trans):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = r, trans
    return {"rgb_header_plus_offset_s": float(offset), "T_imu_from_camera": T.tolist()}


def run(window, root):
    out = root / window
    matrix = json.loads((out / "transforms.json").read_text())
    method = json.loads((root / "interpolation_train.json").read_text())["selected_for_C_without_heldout"]
    old = np.asarray(matrix["T_imu_from_camera_phaseII"])
    inverse = np.asarray(matrix["T_imu_from_camera_inverse_hypothesis"])
    raw = np.load(out / "measurements.npz")
    tr = Trajectories(raw)
    with np.load(out / "pairs_train.npz") as pairs:
        visual = Rotation.from_matrix(pairs["rotation"])
        directions, ids = pairs["direction"], pairs["ids"]
        t = tr.seconds(pairs["times_ns"])
    assert len(ids) > 50 and ids.max() < 420 and not np.any(ids % 5 == 2)

    rows, fixed = [], {}
    for name, T in (("yaml_T_cam_from_lidar", old), ("yaml_T_lidar_from_cam", inverse)):
        costs = []
        for offset in GRID:
            rb, qb = relative_body(tr, method, t, offset)
            angle = angular_error(rb, T[:3, :3], visual)
            trans_angle = transfer_error(rb, qb, T[:3, :3], T[:3, 3], directions)
            costs.append(float(np.median(angle)))
            rows.append([window, "clock_fixed_direction", name, offset, len(ids), *stats(angle)[1:3],
                         *stats(trans_angle)[1:3], None, None, None])
        fixed[name] = summarize_profile(GRID, costs)
    direction = min(fixed, key=lambda name: fixed[name]["best_median_deg"])
    starting_T = old if direction == "yaml_T_cam_from_lidar" else inverse
    offset = fixed[direction]["best_s"]
    rb, qb = relative_body(tr, method, t, offset)
    axis_components = Rotation.from_matrix(rb).as_rotvec()
    axis_spectrum = singular_values(axis_components)
    initial = {
        "selected_direction": starting_T[:3, :3], "opposite_direction": inverse[:3, :3],
        "rotation_perturb_positive": starting_T[:3, :3] @ Rotation.from_euler("xyz", [9, -12, 6], degrees=True).as_matrix(),
        "rotation_perturb_negative": starting_T[:3, :3] @ Rotation.from_euler("xyz", [-11, 7, -9], degrees=True).as_matrix(),
        "identity": np.eye(3),
    }
    fits = {name: rot_fit(rb, visual, R) for name, R in initial.items()}
    picked = min(fits, key=lambda name: fits[name][0].cost)
    best_result, R = fits[picked]
    rot_records = []
    for name, (result, solution) in fits.items():
        angle = angular_error(rb, solution, visual)
        relative_to_choice = rot_distance(R, solution)
        rot_records.append({"initialization": name, "cost": float(result.cost), "converged": bool(result.success),
                            "angle_stats_deg": stats(angle), "delta_to_best_deg": relative_to_choice,
                            "R_imu_from_camera": solution.tolist()})
        rows.append([window, "rotation_hand_eye", name, offset, len(ids), *stats(angle)[1:3],
                     None, None, result.cost, int(result.success), relative_to_choice])
    blocks, block_ids = block_fit(tr, method, t, ids, visual, offset, R)
    blocks_supported = [record for record in blocks if record["fixed_r_clock"] is not None]
    block_span = float(np.ptp([record["fixed_r_clock"]["best_s"] for record in blocks_supported]) * 1000)
    rot_spectrum = singular_values(best_result.jac)
    rotation_usable = (rot_spectrum[-1] / rot_spectrum[0] >= .15 and axis_spectrum[-1] / axis_spectrum[0] >= .10
                       and all(rot_distance(R, fits[x][1]) <= 1 for x in (
                           "selected_direction", "rotation_perturb_positive", "rotation_perturb_negative"))
                       and max(b["leave_one_block_out_R_delta_deg"] for b in blocks_supported) <= 3)

    fitted_costs = []
    for offset_i in GRID:
        r_i, _ = relative_body(tr, method, t, offset_i)
        opt_r, per_r = rot_fit(r_i, visual, R)
        angles = angular_error(r_i, per_r, visual)
        fitted_costs.append(float(np.median(angles)))
        rows.append([window, "clock_profile_rotation_refit", picked, offset_i, len(ids),
                     *stats(angles)[1:3], None, None, opt_r.cost, int(opt_r.success), rot_distance(R, per_r)])
    refined_profile = summarize_profile(GRID, fitted_costs)
    lever = None
    trans_fit_ran = False
    if rotation_usable:
        translation, A = trans_fit(rb, qb, R, directions, old[:3, 3])
        trans_fit_ran = True
        trans_spectrum = singular_values(A.reshape(-1, 3))
        norm_delta = np.linalg.norm(translation.x - old[:3, 3])
        post = transfer_error(rb, qb, R, translation.x, directions)
        raw_direction = transfer_error(rb, qb, R, old[:3, 3], directions)
        for record, block in zip(blocks, range(len(blocks))):
            active = block_ids == block
            if active.sum() >= 8:
                # Frozen rotation and clock isolate lever-arm observability.
                record["block_t_m"] = trans_fit(
                    rb[active], qb[active], R, directions[active], old[:3, 3])[0].x.tolist()
                record["leave_one_block_out_t_m"] = trans_fit(
                    rb[~active], qb[~active], R, directions[~active], old[:3, 3])[0].x.tolist()
        deltas = [np.linalg.norm(np.asarray(b["leave_one_block_out_t_m"]) - translation.x) for b in blocks_supported]
        pass_trans = (trans_spectrum[-1] / trans_spectrum[0] >= .15 and max(deltas) <= .05 and
                      norm_delta <= .30 and np.sum(post > 90) < .1 * len(post) and
                      np.median(post) < np.median(raw_direction))
        lever = {"solution_m": translation.x.tolist(), "singular_values": trans_spectrum.tolist(),
                 "delta_vendor_m": float(norm_delta), "max_leave_one_block_out_delta_m": float(max(deltas)),
                 "direction_stats_deg": stats(post), "vendor_arm_direction_stats_deg": stats(raw_direction),
                 "negative_cheirality_direction_count": int(np.sum(post > 90)),
                 "identifiable_consistent_candidate": bool(pass_trans)}
        rows.append([window, "translation_given_rotation", "unconstrained_diagnostic", offset, len(ids),
                     None, None, *stats(post)[1:3], translation.cost, int(translation.success), None])

    use_translation = trans_fit_ran and lever["identifiable_consistent_candidate"]
    seeds = [
        ("staged_center", R, 0., np.asarray(lever["solution_m"]) if use_translation else None),
        ("low_clock", R @ Rotation.from_rotvec([.06, -.04, .03]).as_matrix(), -.008,
         old[:3, 3] if use_translation else None),
        ("high_clock", R @ Rotation.from_rotvec([-.05, .02, -.06]).as_matrix(), .008,
         (old[:3, 3] + [.10, -.07, .03]) if use_translation else None),
    ]
    joint, joint_results = [], {}
    for seed_id, init_r, shift, init_t in seeds:
        result, (r, lever_m, dt) = joint_fit(tr, method, t, visual, directions, init_r, old[:3, 3],
                                            init_t, offset + shift, offset)
        current = export_candidate(dt, r, lever_m)
        pred, body_delta = relative_body(tr, method, t, dt)
        angles = stats(angular_error(pred, r, visual))
        d_angles = stats(transfer_error(pred, body_delta, r, lever_m, directions))
        joint_results[seed_id] = (result, r, lever_m, dt)
        joint.append({"initialization": seed_id, "initial_clock_s": float(offset + shift),
                      "initial_R_imu_from_camera": init_r.tolist(), "initial_lever_m": (
                          init_t.tolist() if init_t is not None else old[:3, 3].tolist()),
                      "cost": float(result.cost), "converged": bool(result.success),
                      "solver_evaluations": result.nfev, "active_bound_mask": result.active_mask.tolist(),
                      "singular_values_scaled_robust_jacobian": singular_values(result.jac).tolist(),
                      "rotation_deg_stats": angles, "direction_error_deg_stats": d_angles,
                      **current})
        rows.append([window, "joint_small_range_" + ("time_rotation_translation" if use_translation else "time_rotation"),
                     seed_id, dt, len(ids), *angles[1:3], *d_angles[1:3], result.cost, int(result.success),
                     rot_distance(R, r)])

    selected = min(joint_results, key=lambda name: joint_results[name][0].cost)
    jr, r, lever_m, dt = joint_results[selected]
    spread_time = float(np.ptp([v[3] for v in joint_results.values()]) * 1000)
    spread_angle = float(max(rot_distance(r, v[1]) for v in joint_results.values()))
    spread_t = float(max(np.linalg.norm(lever_m - v[2]) for v in joint_results.values()))
    gates = {
        "clock_fixed_profile_le_20ms": fixed[direction]["near_optimal_full_width_ms"] <= 20.00001,
        "clock_with_rotation_refit_le_20ms": refined_profile["near_optimal_full_width_ms"] <= 20.00001,
        "block_range_le_30ms": block_span <= 30.00001,
        "specified_yaml_direction_is_preferred": direction == "yaml_T_cam_from_lidar",
        "relative_rot_axes_and_local_repeatability": bool(rotation_usable),
        "translation_identifiable_given_rotation": bool(use_translation),
        "joint_all_seeds_converged_time_le_2ms_rotation_le_1deg_translation_le_2cm": (
            all(item["converged"] for item in joint) and spread_time <= 2 and spread_angle <= 1 and spread_t <= .02),
        "joint_best_interior": bool(np.all(jr.active_mask == 0)),
    }
    result = {
        "window": window, "interpolation": method, "train_pairs": len(ids),
        "train_pairs_sha256": checksum(out / "pairs_train.npz"),
        "phaseII_yaml_rotation_sep_deg": rot_distance(old[:3, :3], inverse[:3, :3]),
        "clock_sign": "query device ns = RGB Header ns + delay",
        "fixed_direction_profile": fixed, "chosen_direction": direction,
        "rotation_fit": {"selected_initialization": picked, "solutions": rot_records,
                         "delta_vendor_deg": rot_distance(old[:3, :3], R),
                         "jacobian_singular_values_scaled_by_1deg": rot_spectrum.tolist(),
                         "relative_body_log_rotation_singular_values_rad": axis_spectrum.tolist(),
                         "axis_magnitude_stats_deg": stats(np.degrees(np.linalg.norm(axis_components, axis=1))),
                         "conditionally_identifiable_at_fixed_offset_in_train": bool(rotation_usable)},
        "profile_with_rotation_refit": refined_profile, "fixed_refit_rotation_clock_block_span_ms": block_span,
        "block_and_delete_block_diagnostics": blocks, "translation": lever,
        "joint": {"selected_initialization": selected, "translations_fitted": bool(use_translation),
                  "clock_spread_ms": spread_time, "rotation_spread_deg": spread_angle, "translation_spread_m": spread_t,
                  "results": joint},
        "training_chain_gates": gates,
        "selected_train_only_candidate": export_candidate(dt, r, lever_m),
    }
    json_save(out / "fit.json", result)
    save_csv(out / "extrinsic_time_sweep.csv", [
        "window", "stage", "hypothesis", "offset_seconds", "train_pair_count", "train_so3_p50_deg",
        "train_so3_p90_deg", "train_translation_direction_p50_deg", "train_translation_direction_p90_deg",
        "robust_objective", "optimizer_converged", "rotation_delta_deg",
    ], rows)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("window", choices=WINDOWS)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.window, args.out)
