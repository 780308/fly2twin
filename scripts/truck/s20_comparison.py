"""Pair the historical PGSR-depth and current VGGT-1B S20 runs by real frame ID."""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from recon.io.common import digest, dump
from recon.io.ply import read_ply
from scripts.reproduction.fit_scene import score


GRID = (512, 512)
DEV_IDS = [955, 956, 957, 958, 1049, 1050, 1051, 1052]
FIGURE_IDS = [955, 957, 1050, 1052]


def read(path):
    return json.loads(path.read_text())


def read_views(path, id_field):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {int(row[id_field]): row for row in rows}
    if len(result) != len(rows) or sorted(result) != DEV_IDS:
        raise ValueError(f"Unexpected fixed frame IDs in {path}")
    return result


def decoded(path, flags=cv2.IMREAD_COLOR):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def input_match(historical, prepared, run):
    records = read(historical / "input/views.json")
    manifest = read(prepared / "manifest.json")
    selection = read(prepared / "selection.json")
    identity = read(run / "train/identity.json")
    before = {row["id"]: row for row in records}
    now = {row["frame_id"]: row for row in manifest["frames"]}
    train_ids = sorted(row["id"] for row in records if row["split"] == "train")
    dev_ids = sorted(row["id"] for row in records if row["split"] == "test")
    if (len(train_ids) != 80 or dev_ids != DEV_IDS or len(records) != len(before) or len(now) != 88
            or set(before) != set(now) or selection["train_frame_ids"] != train_ids
            or selection["test_frame_ids"] != dev_ids or identity["train_ids"] != train_ids
            or identity["dev_ids"] != dev_ids):
        raise ValueError("The historical input and F must share their 80 training and eight fixed development IDs")
    if any(digest(prepared / file) != identity[key] for file, key in (
            ("manifest.json", "manifest_sha256"), ("selection.json", "selection_sha256"),
            ("cameras.npz", "cameras_sha256"))):
        raise ValueError("Prepared F inputs differ from the training identity")

    hash_file = lru_cache(maxsize=None)(digest)
    for fid, old in before.items():
        for historical_key, current_key in (("image", "path"), ("mask", "mask")):
            source = Path(old[historical_key]).resolve(strict=True)
            imported = (prepared / now[fid][current_key]).resolve(strict=True)
            if hash_file(source) != hash_file(imported):
                raise ValueError(f"F frame {fid} differs in {historical_key} bytes")
    transform = read(prepared / "source_to_work.json")
    source_to_work, work_to_source = (np.asarray(transform[key]) for key in ("source_to_work", "work_to_source"))
    scale = float(transform["scale"])
    if scale <= 0 or not np.allclose(source_to_work[:3, :3], scale * np.eye(3), atol=1e-12):
        raise ValueError("Expected a uniform positive work scale and translation")
    if not np.allclose(source_to_work @ work_to_source, np.eye(4), atol=1e-12):
        raise ValueError("Source and work transforms are not inverses")
    export_errors = {}
    for label, camera_path in (("prepared", prepared / "cameras.npz"),
                               ("historical_export", historical / "export/cameras.npz"),
                               ("current_export", run / "export/cameras.npz")):
        with np.load(camera_path, allow_pickle=False) as cameras:
            ids = cameras["frame_ids"].tolist()
            poses, intrinsics = cameras["c2w"], cameras["K"]
        if len(ids) != len(now) or set(ids) != set(now):
            raise ValueError(f"Camera exports differ in frame identity: {camera_path}")
        expected = np.asarray([before[fid]["c2w"] for fid in ids])
        if label != "historical_export":
            expected[:, :3, 3] = expected[:, :3, 3] @ source_to_work[:3, :3].T + source_to_work[:3, 3]
        K = np.asarray([before[fid]["K"] for fid in ids])
        max_pose = float(np.max(np.abs(poses - expected)))
        max_K = float(np.max(np.abs(intrinsics - K)))
        if max_pose > 1e-7 or max_K > 1e-7:
            raise ValueError(f"Camera estimates or pixel-centre intrinsics differ: {camera_path}")
        export_errors[label] = {"max_c2w_difference_after_unit_transform": max_pose, "max_K_difference_px": max_K}
    return before, identity, work_to_source, scale, export_errors


def verify_full_ply(root, expected_sha):
    path = root / "export/gaussians.ply"
    meta = read(root / "export/scene.json")
    file_sha = digest(path)
    if file_sha != expected_sha or not meta["preferred_model"]["full_sh"] or meta["training_sh_degree"] != 3:
        raise ValueError(f"Full Gaussian model provenance mismatch: {path}")
    vertices = read_ply(path)
    fields = ["x", "y", "z", "opacity", *[f"rot_{i}" for i in range(4)], *[f"scale_{i}" for i in range(3)],
              *[f"f_dc_{i}" for i in range(3)], *[f"f_rest_{i}" for i in range(45)]]
    if len(vertices) != meta["gaussian_count"] or any(
            name not in vertices.dtype.names or not np.isfinite(vertices[name]).all() for name in fields):
        raise ValueError(f"Invalid Gaussian PLY or SH coefficient layout: {path}")
    return {"path": str(path), "scene_name": meta["name"], "vertices": len(vertices),
            "sh_coefficients_per_vertex": 48, "sha256": file_sha}


def verify_training_masks(historical, run, manifest, identity):
    old_counts, new_counts = ({int(fid): n for fid, n in read(root / "train/prior_pixels.json").items()}
                              for root in (historical, run))
    train_ids = identity["train_ids"]
    for root in (historical, run):
        with np.load(root / "train/train_visits.npz", allow_pickle=False) as visits:
            if sorted(visits["frame_ids"].tolist()) != train_ids or not np.all(visits["visits"] == 25):
                raise ValueError(f"Unexpected S20 appearance training visits: {root}")
        if read(root / "train/train_stats.json")["completed_steps"] != 2000:
            raise ValueError(f"S20 appearance training did not complete 2,000 updates: {root}")
    if sorted(old_counts) != train_ids or sorted(new_counts) != train_ids:
        raise ValueError("Both optical-depth priors must contain the same 80 training frames")
    cache = Path(identity["fuse"]) / "cache"
    with np.load(cache / "frames.npz", allow_pickle=False) as slots:
        by_id = {int(fid): i for i, fid in enumerate(slots["frame_ids"])}
    good = np.load(cache / "good.npy", mmap_mode="r", allow_pickle=False)
    depth = np.load(cache / "depth_m.npy", mmap_mode="r", allow_pickle=False)
    masks = {row["frame_id"]: (manifest.parent / row["mask"]).resolve(strict=True) for row in read(manifest)["frames"]}
    removed = []
    for fid in train_ids:
        rgb_domain = cv2.resize(decoded(masks[fid], cv2.IMREAD_GRAYSCALE), GRID, interpolation=cv2.INTER_NEAREST) > 0
        grid_good = cv2.resize(good[by_id[fid]].astype("u1"), GRID, interpolation=cv2.INTER_NEAREST) > 0
        grid_depth = cv2.resize(depth[by_id[fid]], GRID, interpolation=cv2.INTER_NEAREST)
        grid_good &= (grid_depth > 0) & np.isfinite(grid_depth)
        if int((grid_good & rgb_domain).sum()) != new_counts[fid] or not 0 < old_counts[fid] <= int(rgb_domain.sum()):
            raise ValueError(f"Training 512² masks and the recorded prior count disagree at frame {fid}")
        removed.append(int((grid_good & ~rgb_domain).sum()))
    return {"frames_each": len(train_ids), "visits_per_frame": 25,
            "historical_mean_pixels": float(np.mean(list(old_counts.values()))),
            "vggt_mean_pixels": float(np.mean(list(new_counts.values()))),
            "vggt_removed_at_render_grid": sum(removed), "vggt_max_removed_single_frame": max(removed),
            "vggt_frames_remasked": sum(n > 0 for n in removed)}


def occupancy(points, pose, K, valid):
    """Use the historical 8×8 projection diagnostic in source coordinates."""
    q = (points - pose[:3, 3]) @ pose[:3, :3]
    q = q[np.isfinite(q).all(axis=1) & (q[:, 2] > .001)]
    uv = q @ K.T
    u, v = np.rint(uv[:, :2] / uv[:, 2, None]).astype(int).T
    h, w = valid.shape
    visible = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v = u[visible], v[visible]
    good = valid[v, u]
    occupied = np.zeros(((h + 7) // 8, (w + 7) // 8), dtype=bool)
    occupied[v[good] // 8, u[good] // 8] = True
    y, x = np.nonzero(valid)
    domain = np.zeros_like(occupied)
    domain[y // 8, x // 8] = True
    return int(occupied.sum()), int(domain.sum())


def figure_tile(image, mask, title):
    display = image.copy()
    display[~mask] = (38, 38, 38)
    display = cv2.copyMakeBorder(display, 29, 0, 0, 0, cv2.BORDER_CONSTANT, value=(33, 33, 33))
    cv2.putText(display, title, (9, 20), cv2.FONT_HERSHEY_SIMPLEX, .54, (247, 247, 247), 1, cv2.LINE_AA)
    return display


def compare(historical, prepared, run, output):
    records, new_identity, work_to_source, scale, cameras = input_match(historical, prepared, run)
    old_identity = read(historical / "train/run_identity.json")
    old_config, new_config = (read(root / "train/config.json") for root in (historical, run))
    old_summary = read(historical / "evaluation/summary.json")
    new_summary = read(run / "evaluation/ply/summary.json")
    replay = read(run / "evaluation/ply/reload.json")
    if (digest(historical / "input/views.json") != old_identity["input_sha256"]
            or old_identity["arm"] != "off" or old_identity["steps"] != 2000 or old_identity["actual_seeds"] != 40000
            or new_identity["schedule"]["steps"] != 2000 or new_identity["actual_seeds"] != 40000
            or tuple(old_summary["resolution"]) != GRID or tuple(new_summary["resolution"]) != GRID
            or not old_summary["fixed_cameras"] or not new_summary["fixed_poses"]
            or "PGSR" not in old_config["depth_source"] or "VGGT-1B" not in new_identity["source"]
            or new_config["group"] != "S20"):
        raise ValueError("Expected two fixed-camera 512² runs with a 40,000-point seed and 2,000 updates")
    if replay["worst_frame_mean"] > .1:
        raise ValueError("F PLY re-render did not pass the recorded reload tolerance")
    matched_settings = ("steps", "seed", "resolution", "sh_degree", "sh_degree_interval", "strategy",
                        "rgb_loss", "depth_lambda", "aniso_lambda", "pose_opt", "appearance", "background", "rgb_domain")
    training_differences = [key for key in matched_settings if old_config[key] != new_config[key]]
    if training_differences:
        raise ValueError(f"Runs differ in expected matched optimization settings: {training_differences}")
    train_masks = verify_training_masks(historical, run, prepared / "manifest.json", new_identity)
    old_ply = verify_full_ply(historical, old_summary["ply_sha256"])
    new_ply = verify_full_ply(run, replay["source_sha256"])
    if new_ply["scene_name"] != "S20 · F":
        raise ValueError("F export has the wrong scene name")
    old_views = read_views(historical / "evaluation/per_view.csv", "id")
    new_views = read_views(run / "evaluation/ply/views.csv", "frame_id")
    old_init = historical / "geometry/off/initial.npz"
    new_init = Path(new_identity["fuse"]) / "initial.npz"
    if digest(old_init) != old_identity["geometry_sha256"] or digest(new_init) != new_identity["initial_sha256"]:
        raise ValueError("Fused initialization differs from either run identity")
    with np.load(old_init, allow_pickle=False) as z:
        old_cloud = z["points"]
    with np.load(new_init, allow_pickle=False) as z:
        new_cloud = z["points"] @ work_to_source[:3, :3].T + work_to_source[:3, 3]

    rows, panels, rescored_diffs = [], [], []
    for fid in DEV_IDS:
        rec = records[fid]
        raw_mask = decoded(rec["mask"], cv2.IMREAD_GRAYSCALE) > 0
        mask = cv2.resize(raw_mask.astype("u1"), GRID, interpolation=cv2.INTER_NEAREST) > 0
        target = cv2.resize(decoded(rec["image"]), GRID, interpolation=cv2.INTER_AREA)
        old_rgb = decoded(historical / "evaluation/render" / f"{fid}.png")
        new_rgb = decoded(run / "evaluation/ply" / f"{fid}.png")
        last_rgb = decoded(run / "evaluation/final" / f"{fid}.png")
        if any(rgb.shape != (512, 512, 3) for rgb in (target, old_rgb, new_rgb, last_rgb)):
            raise ValueError(f"Unexpected image extent at frame {fid}")
        reopened_delta = np.abs(last_rgb.astype(np.int16) - new_rgb)
        old, new = old_views[fid], new_views[fid]
        if (int(reopened_delta.max()) != int(new["reload_max_channel"])
                or not np.isclose(reopened_delta.mean(), float(new["reload_mean_channel"]), atol=1e-12)):
            raise ValueError(f"Current full-model render differs from the reload record at frame {fid}")
        for rgb, metrics in ((old_rgb, old), (new_rgb, new)):
            psnr, ssim, centers = score(rgb.astype("f4") / 255, target.astype("f4") / 255, mask)
            delta = [abs(psnr - float(metrics["psnr"])), abs(ssim - float(metrics["ssim"]))]
            if (int(mask.sum()) != int(metrics["valid_pixels"]) or centers != int(metrics["ssim_centers"])
                    or delta[0] > .05 or delta[1] > .002):
                raise ValueError(f"Mask contract or saved-render scores disagree at frame {fid}")
            rescored_diffs.append(delta)
        pose, K = np.asarray(rec["c2w"]), np.asarray(rec["K"])
        first, domain = occupancy(old_cloud, pose, K, raw_mask)
        second, second_domain = occupancy(new_cloud, pose, K, raw_mask)
        if domain != second_domain:
            raise ValueError(f"Projected occupancy domains differ at frame {fid}")
        rows.append({"frame_id": fid, "valid_512_pixels": int(mask.sum()), "ssim_centers": int(old["ssim_centers"]),
                     "pgsr_psnr_db": float(old["psnr"]), "vggt_psnr_db": float(new["psnr"]),
                     "delta_psnr_db": float(new["psnr"]) - float(old["psnr"]),
                     "pgsr_ssim": float(old["ssim"]), "vggt_ssim": float(new["ssim"]),
                     "delta_ssim": float(new["ssim"]) - float(old["ssim"]),
                     "valid_8px_bins": domain, "pgsr_occupied_8px_bins": first, "vggt_occupied_8px_bins": second,
                     "pgsr_coverage_pct": 100 * first / domain, "vggt_coverage_pct": 100 * second / domain,
                     "vggt_alpha_above_half": float(new["alpha_above_half"])})
        if fid in FIGURE_IDS:
            panels.append(np.hstack((figure_tile(target, mask, f"S20 frame {fid}  |  Reference RGB"),
                                     figure_tile(old_rgb, mask, f"3DGS with PGSR prior  |  {float(old['psnr']):.2f} dB"),
                                     figure_tile(new_rgb, mask, f"3DGS with VGGT-1B prior  |  {float(new['psnr']):.2f} dB"))))

    output.mkdir(parents=True, exist_ok=True)
    with (output / "per-frame.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    header = np.full((81, panels[0].shape[1], 3), 30, dtype=np.uint8)
    cv2.putText(header, "S20 outdoor1   /   same 80 RGBs, fixed cameras, 2,000 updates and 512 x 512 masks",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .73, (246, 246, 246), 1, cv2.LINE_AA)
    cv2.putText(header, "Depth priors, fused seed positions and training normalization change. Gray is outside the scored mask.",
                (12, 62), cv2.FONT_HERSHEY_SIMPLEX, .61, (208, 208, 208), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(output / "qualitative-comparison.png"), np.vstack([header, *panels])):
        raise OSError("Could not write the S20 fixed-view comparison image")
    values = ("pgsr_psnr_db", "vggt_psnr_db", "delta_psnr_db", "pgsr_ssim", "vggt_ssim", "delta_ssim",
              "pgsr_coverage_pct", "vggt_coverage_pct", "vggt_alpha_above_half")
    new_center = np.asarray(new_config["normalization_center"])
    new_center = new_center @ work_to_source[:3, :3].T + work_to_source[:3, 3]
    dump(output / "comparison.json", {
        "historical": str(historical), "new_run": str(run), "prepared": str(prepared),
        "development_frame_ids": DEV_IDS, "training_frames": 80, "identical_rgb_and_mask_sources": 88,
        "resolution": GRID, "camera_verification": cameras, "same_training_settings": list(matched_settings),
        "training_prior_masks": train_masks, "historical_trainer_sources": old_identity["source_sha256"],
        "vggt_trainer_sha256": new_identity["trainer_sha256"], "vggt_adapter_sha256": new_identity["adapter_sha256"],
        "vggt_training_git": new_identity["git"],
        "working_units_per_scene_unit": scale, "seed_points_each": 40000,
        "historical_cloud_points": len(old_cloud), "vggt_cloud_points": len(new_cloud),
        "historical_ply": old_ply, "vggt_ply": new_ply, "vggt_checkpoint_to_full_ply_replay": replay,
        "historical_center_source": old_config["normalization_center"], "vggt_center_source": new_center.tolist(),
        "historical_radius_source": old_config["sfm_units_per_normalized_unit"],
        "vggt_radius_source": new_config["sfm_units_per_normalized_unit"] / scale,
        "historical_scene_scale": old_config["scene_scale"], "vggt_scene_scale": new_config["scene_scale"],
        "max_integer_png_score_difference": dict(zip(("psnr_db", "ssim"), np.max(rescored_diffs, axis=0).tolist())),
        "mean": {key: float(np.mean([row[key] for row in rows])) for key in values},
        "figure_frame_ids": FIGURE_IDS, "psnr_improved_frames": sum(row["delta_psnr_db"] > 0 for row in rows),
        "ssim_improved_frames": sum(row["delta_ssim"] > 0 for row in rows), "per_frame": rows,
    })
    print(f"Verified and paired {len(rows)} fixed S20 development views in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical", type=Path)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    compare(*(path.resolve() for path in (args.historical, args.prepared, args.run, args.output)))
