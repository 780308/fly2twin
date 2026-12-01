"""Audit matched historical D/A models and recompute support on a joint depth domain."""

import argparse
import csv
from pathlib import Path
import sys

import cv2
import numpy as np

from recon.geometry.transforms import resize_K
from recon_core import fusion

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "E01_pipeline"))
from run import WORK, read, sha, write


METHODS = ("vggt-1b", "da3")
GRID = (392, 224)


def checked_history(arm, prepared, method, train, dev, ids):
    arm_root = WORK / "truck" / arm
    raw, fused = arm_root / "depth" / method, arm_root / "fuse" / method
    train_run = WORK / "truck/runs" / f"{arm}-{'vggt' if method == 'vggt-1b' else 'da3'}-15000"
    meta = read(raw / "windows.json")
    fuse_report = read(fused / "report.json")
    scale_report = read(fused / "scale.json")
    identities = {k: sha(prepared / k) for k in ("manifest.json", "selection.json", "cameras.npz")}
    assert meta["input_identity"] == fuse_report["input_identity"] == identities
    assert meta["train_rgb_frame_ids"] == fuse_report["train_frame_ids"] == ids[train].tolist()
    assert meta["excluded_evaluation_frame_ids"] == fuse_report["evaluation_frame_ids"] == ids[dev].tolist()
    windows, reports = meta["windows"], []
    assert [j for plan in windows for j in plan["new"]] == ids[train].tolist()
    for window in windows:
        name = window["id"]
        record = read(raw / name / "report.json")
        assert (record["prediction_sha256"] == fuse_report["window_prediction_sha256"][name]
                == sha(raw / name / "prediction.npz"))
        assert record["frame_ids"] == window["idx"]
        reports.append(record)
    identity = read(train_run / "train/identity.json")
    config = read(train_run / "train/config.json")
    assert identity["train_ids"] == ids[train].tolist() and identity["dev_ids"] == ids[dev].tolist()
    assert identity["cameras_sha256"] == identities["cameras.npz"]
    assert identity["initial_sha256"] == fuse_report["initial_sha256"] == sha(fused / "initial.npz")
    assert config["steps"] == identity["schedule"]["steps"] == 15000
    evaluation = read(train_run / "evaluation/ply/summary.json")
    with (train_run / "evaluation/ply/views.csv").open(newline="") as stream:
        views = list(csv.DictReader(stream))
        assert [int(r["frame_id"]) for r in views] == ids[dev].tolist()
    depths = np.load(fused / "cache/depth_m.npy", mmap_mode="r", allow_pickle=False)
    good = np.load(fused / "cache/good.npy", mmap_mode="r", allow_pickle=False)
    assert depths.shape == good.shape == (len(ids), *meta["resolution"][::-1])
    if np.any(depths[dev]) or np.any(good[dev]):
        raise ValueError(f"{arm}/{method} trained from nonzero development depth slots")
    with np.load(fused / "cache/frames.npz", allow_pickle=False) as packed:
        np.testing.assert_array_equal(packed["frame_ids"], ids)
        native_K = packed["K"].copy()
    raster = meta["resolution"]
    if tuple(raster) == GRID:
        common_depth, common_good = depths[train], good[train]
    else:
        common_depth = np.stack([cv2.resize(depths[i], GRID, interpolation=cv2.INTER_LINEAR) for i in train])
        common_good = np.stack([cv2.resize(good[i].astype(np.uint8), GRID, interpolation=cv2.INTER_NEAREST_EXACT)
                                for i in train]).astype(bool)
    common_good &= np.isfinite(common_depth) & (common_depth > fusion.DEPTH_RANGE_M[0]) & (
        common_depth < fusion.DEPTH_RANGE_M[1])
    out = dict(method=meta["method"], source=meta["source_commit"], weight_sha256=meta["weight_sha256"],
               weight_revision=meta["weight_revision"], native_grid=raster, preprocessing=meta["image_transform"],
               native_inference_backend=dict(aggregator_precision=meta["aggregator_precision"],
                    head_precision=meta["head_precision"], head_chunk=meta["head_chunk"]),
               window_provenance=windows, window_stats=reports, native_filter_counts=fuse_report["filter_counts"],
               native_pixels=fuse_report["image_pixels"], native_cloud_points=fuse_report["points"],
               native_sky_pixels=sum(row["sky_pixels"] or 0 for row in fuse_report["per_frame"]),
               native_depth_quantiles_work=fuse_report["depth_quantiles_1_50_99_work"],
               scale_diagnostics=scale_report, masked_dev_slots=len(dev),
               appearance=evaluation, appearance_train_identity=identity,
               evidence_sha256={str(p): sha(p) for p in
                 [raw / "windows.json", fused / "report.json", fused / "scale.json",
                  fused / "cache/depth_m.npy", fused / "cache/good.npy", fused / "cache/frames.npz",
                  train_run / "train/config.json", train_run / "evaluation/ply/views.csv"]})
    return out, meta["image_sha256"], native_K, common_depth, common_good, config, views


def visualize(path, rgb, depths, valid, shared):
    w, h = GRID
    rgb = cv2.resize(rgb, GRID, interpolation=cv2.INTER_AREA)
    panels = [rgb]
    for d, mask in zip(depths, valid):
        z = np.clip((d-.3)/3.7, 0, 1)
        out = cv2.applyColorMap(np.rint(255*z).astype(np.uint8), cv2.COLORMAP_TURBO)
        out[~mask] = (18, 16, 16)
        panels.append(out)
    indicator = rgb.copy()
    indicator[~shared] = (15, 13, 13)
    panels.append(indicator)
    captioned = []
    for img, label in zip(panels, ("Fixed D RGB", "VGGT work-z, 0.3 to 4", "DA3 work-z, 0.3 to 4", "Shared eligible source pixels")):
        target = np.full((h+25, w, 3), 20, dtype=np.uint8)
        target[:h] = img
        cv2.putText(target, label, (6, h+18), cv2.FONT_HERSHEY_SIMPLEX, .44, (240,240,240), 1, cv2.LINE_AA)
        captioned.append(target)
    if not cv2.imwrite(str(path), np.hstack(captioned)):
        raise IOError(path)


def comparison(arm, out):
    prepared = WORK / "data/prepared" / arm
    split = read(prepared / "selection.json")
    manifest = read(prepared / "manifest.json")
    paths = {row["frame_id"]: (prepared / row["path"]).resolve(strict=True) for row in manifest["frames"]}
    train, dev = np.asarray(split["train_indices"]), np.asarray(split["test_indices"])
    with np.load(prepared / "cameras.npz", allow_pickle=False) as z:
        ids, poses, K = z["frame_ids"], z["c2w"], z["K"]
    assert len(train) == 220 and len(dev) == 31
    history = [checked_history(arm, prepared, method, train, dev, ids) for method in METHODS]
    one, two = history
    assert one[1] == two[1] == {str(f): sha(paths[f]) for f in ids[train]}
    configs = [q[5] for q in history]
    differ = {key for key in configs[0].keys() | configs[1].keys() if configs[0].get(key) != configs[1].get(key)}
    assert differ == {"depth_source"}  # trainer settings; the adapter commit is audited independently
    native_grids = [q[0]["native_grid"] for q in history]
    for values, native in zip(history, native_grids):
        np.testing.assert_array_equal(values[2], resize_K(K, *native, *manifest["resolution"]))
    joint_K = resize_K(K[train], *GRID, *manifest["resolution"])
    joint = one[4] & two[4]
    depth = [np.where(joint, q[3], 0).astype(np.float32) for q in history]
    edge_depth_delta = np.abs(np.log(depth[0][joint] / depth[1][joint]))
    rows, cols = (a.ravel() for a in np.mgrid[:GRID[1]:2, :GRID[0]:2])
    poses = poses[train]
    neigh = fusion.partners(poses)
    per_frame = []
    parts = [[], []]
    rgb_by_model = [[], []]
    for j, fid in enumerate(ids[train]):
        rgb = fusion.frame_image(paths[fid], GRID[1], GRID[0])
        accepted = []
        for k, z in enumerate(depth):
            xyz, keep = fusion.supported_points(j, poses, joint_K, z, joint, neigh, rows, cols)
            accepted.append(len(xyz))
            parts[k].append(xyz)
            rgb_by_model[k].append(fusion.frame_colors(rgb, keep.reshape(rgb.shape[:2])))
        per_frame.append(dict(frame_id=int(fid), vggt_eligible=int(one[4][j].sum()), da3_eligible=int(two[4][j].sum()),
                              joint_eligible=int(joint[j].sum()), joint_stride2=int(joint[j, rows, cols].sum()),
                              vggt_supported=accepted[0], da3_supported=accepted[1]))
    names = ("vggt_supported", "da3_supported")
    counts = {key: sum(row[key] for row in per_frame) for key in
              ("vggt_eligible", "da3_eligible", "joint_eligible", "joint_stride2", *names)}
    clouds = {}
    for model, xyz, rgb in zip(METHODS, parts, rgb_by_model):
        points, colors, info = fusion.cloud_from_frames(xyz, rgb, 300_000)
        target = out / f"{arm}-{model}-common-cloud.npz"
        np.savez(target, points=points.astype(np.float32), colors=colors.astype(np.float32))
        clouds[model] = dict(points=len(points), work_bounds_q01_q99=np.quantile(points,[.01,.99],axis=0).tolist(),
                             voxel_work=info["voxel_m"], sha256=sha(target))
    example = int(np.flatnonzero(ids[train] == 10)[0])
    if arm == "D":
        visualize(out / "D-frame10-common-grid.jpg", cv2.imread(str(paths[10])),
                  [q[3][example] for q in history], [q[4][example] for q in history], joint[example])
    with (out / f"{arm}-common-per-frame.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=per_frame[0])
        writer.writeheader()
        writer.writerows(per_frame)
    return dict(arm=arm, common_grid=list(GRID), rgb_equally_verified=len(train), dev_frames=ids[dev].tolist(),
                common_grid_total_pixels=int(joint.size), common_domain=counts,
                common_depth_abs_log_disagreement_q50_q90=np.quantile(edge_depth_delta, [.5,.9]).tolist(),
                history={key: values[0] for key, values in zip(METHODS, history)}, shared_clouds=clouds,
                identical_training_config_except=sorted(differ),
                note="Archived depth is scale/pose calibrated with each model's own native process before regridding. "
                     "Both source and sampled target eligible domains use the exact intersection of both resampled prior masks "
                     "and finite camera-z in (0.3,4.0). The same D/A K, c2w, stride and pixel denominator are used for both. "
                     "Native VGGT depth uses bilinear resampling and masks nearest exact; DA3 already uses this grid.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arms", nargs="+", choices=["A", "D"], default=["D", "A"])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir()
    write(args.output / "comparison.json", {arm: comparison(arm, args.output) for arm in args.arms})
