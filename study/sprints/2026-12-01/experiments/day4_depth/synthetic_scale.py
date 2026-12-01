"""Exercise shared scale and revisit against planted, analytically known depth errors."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from recon.depth.backends import plan_windows
from recon_core import revisit, scale
from recon_core.tests.test_revisit import FAR, K, NEAR, ROOM, capture, front_wall_x


def shared_scale():
    plans = plan_windows(np.arange(40), first=16, new=12, overlap=4)
    centers = np.stack((np.cumsum(np.r_[np.zeros(1), np.full(15, .065), np.full(12, .008),
                                       np.full(12, .06)]), np.zeros(40), np.zeros(40)), axis=1)
    R = np.broadcast_to(np.eye(3), (40, 3, 3))
    names = [p["id"] for p in plans]
    nominal = np.array([4., 4.75, 3.6])
    injected = np.array([1., 1.12, .94])
    expected = dict(zip(names, (nominal/injected).tolist()))
    idx = np.arange(1024).reshape(32, 32)
    confidence = idx / idx.size
    priors, depths = {}, {}
    for plan, gain, base in zip(plans, injected, nominal):
        name = plan["id"]
        frames = plan["idx"]
        reference = centers[frames]
        local = (reference-reference[0]) * gain/base
        priors[name] = scale.trajectory_prior(local, R[frames], reference, R[frames])
        depths[name] = {f: ((2.+.05*np.sin(.04*idx+f)) * gain/base).astype(np.float32) for f in frames}
    # A few common high-confidence pixels have third-window depth errors; the median estimator keeps the planted ratio.
    for data in depths[names[1]].values():
        data[20:21, :] *= 1.4
    edges = []
    for a, b in zip(names, names[1:]):
        shared = sorted(depths[a].keys() & depths[b].keys())
        estimates = [scale.frame_depth_ratio(depths[a][f], confidence, depths[b][f], confidence) for f in shared]
        edges.append((a, b, float(np.median(estimates))))
    trajectory, have_trajectory, _ = scale.solve_window_scales(names, priors, [])
    connected, have_connected, info = scale.solve_window_scales(names, priors, edges)
    broken, have_broken, _ = scale.solve_window_scales(names, priors, [])
    assert have_trajectory == have_broken == {"K000", "K002"} and have_connected == set(names)
    assert max(abs(connected[k]/expected[k]-1) for k in names) < 5e-7
    # A graph component without any trajectory anchor has only relative scale.
    none, have_none, _ = scale.solve_window_scales(names, {}, edges)
    assert not none and not have_none
    return dict(nominal_scale=nominal.tolist(), injected_local_depth_scale=injected.tolist(), expected=expected,
                trajectory_only=trajectory, trajectory_flags={k: k in have_trajectory for k in names},
                both_edges_removed=broken, shared_edges=edges, shared_solution=connected, solve_diagnostics=info,
                anchor_free_components_output=none,
                absolute_relative_error={k: abs(connected[k]/expected[k]-1) for k in names})


def wall_revisit():
    rows = []
    for delta in (.02, .04, .08):
        poses, truth, axis, labels = capture(FAR, NEAR)
        intrinsics = np.broadcast_to(K, (len(poses), 3, 3))
        perturbed = truth.copy()
        perturbed[labels==1] *= np.float32(np.exp(delta))
        corrected, stats = revisit.frame_log_scale_corrections(poses, intrinsics, perturbed, perturbed > 0, labels, diagnostics=True)
        first, second = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
        zero = np.zeros(len(labels))
        def positions(logs):
            return [front_wall_x(poses, perturbed, axis, logs, group) for group in (first, second)]
        pre, post = positions(zero), positions(corrected)
        wall_dist = [abs(x-ROOM[0]) for x in post]
        rms_before = float(np.sqrt(np.mean(np.square(np.log(perturbed / truth)))))
        residual = np.log(perturbed / truth) + corrected[:, None, None]
        rms_after = float(np.sqrt(np.mean(residual**2)))
        if not abs(post[1]-post[0]) < abs(pre[1]-pre[0]):
            raise ValueError("Synthetic revisit did not reduce the known double-layer separation")
        rows.append(dict(injected_log_scale=delta, true_second_window_log_correction=-delta, ideal_plane_x=float(ROOM[0]),
                         true_window_log_corrections=[0., -delta], frame_window_labels=labels.tolist(),
                         fitted_mean_log_scale_by_window=[float(corrected[labels==i].mean()) for i in (0,1)],
                         wall_x_before=pre, wall_x_after=post, wall_gap_before=float(abs(pre[1]-pre[0])),
                         wall_gap_after=float(abs(post[1]-post[0])),
                         wall_error_to_known_plane_after=wall_dist, rms_log_depth_before=rms_before,
                         rms_log_depth_after=rms_after, info=stats))
    poses, truth, _, labels = capture(FAR, NEAR, second_origin=(20.,0.,0.))
    intrinsics = np.broadcast_to(K, (len(poses), 3, 3))
    truth[labels==1] *= np.float32(np.exp(.04))
    no_revisit, diagnostic = revisit.frame_log_scale_corrections(poses, intrinsics, truth, truth > 0, labels, diagnostics=True)
    assert np.all(no_revisit == 0) and not diagnostic["rounds"]
    return dict(samples=rows, no_overlap=dict(max_abs_correction=float(np.abs(no_revisit).max()), info=diagnostic))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    source = Path(__file__).resolve()
    evidence = dict(source_sha256={str(p): digest(p) for p in (
                    source, Path(scale.__file__), Path(revisit.__file__))},
                    shared=shared_scale(), revisit=wall_revisit())
    with args.out.open("x") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
        stream.write("\n")
