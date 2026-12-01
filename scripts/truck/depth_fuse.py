"""Fit training-window scales and build Truck point clouds with frozen geometry filters."""

import argparse
from pathlib import Path
import time

import cv2
import numpy as np

from depth_inputs import Inputs, read_json, sha256, write_json
from depth_vggt import verify_prediction
from recon.geometry.transforms import resize_K
from recon_core import fusion, revisit, scale
from recon_core.ply import write_ply


def load_windows(inputs, folder, prefix):
    metadata = read_json(folder / "windows.json")
    if metadata["input_identity"] != inputs.identity:
        raise ValueError("Prediction cache and prepared input identities differ")
    grid = tuple(metadata["resolution"])
    windows = []
    for descriptor in metadata["windows"]:
        source = folder / descriptor["id"]
        path = source / "prediction.npz"
        if prefix and not path.is_file():
            break
        stats = read_json(source / "report.json")
        if stats["prediction_sha256"] != sha256(path):
            raise ValueError(f"Prediction content differs from its hash: {path}")
        frame_ids = np.asarray(descriptor["idx"], dtype=np.int64)
        new_ids = np.asarray(descriptor["new"], dtype=np.int64)
        indices = inputs.select_rows(frame_ids)
        inputs.select_rows(new_ids)
        if np.any(np.diff(frame_ids) <= 0) or not np.isin(new_ids, frame_ids).all():
            raise ValueError("Unordered frame IDs or a missing new owner")
        with np.load(path, allow_pickle=False) as prediction:
            verify_prediction(prediction, frame_ids, grid)
            ext = prediction["extrinsic"].astype(np.float64)
            orientation = ext[:, :, :3].transpose(0, 2, 1)
            center = -np.einsum("nij,nj->ni", orientation, ext[:, :, 3])
            windows.append(dict(descriptor, idx=frame_ids, new=new_ids, rows=indices, prediction_sha256=stats["prediction_sha256"],
                                vc=center, vR=orientation, K=prediction["intrinsic"], depth=prediction["depth"][..., 0],
                                conf=prediction["depth_conf"], sky=prediction["sky"] if "sky" in prediction else None))
    if not windows:
        raise ValueError("No completed depth window")
    owners = np.concatenate([window["new"] for window in windows])
    planned = np.asarray(metadata["train_rgb_frame_ids"])
    if not np.array_equal(owners, planned[:len(owners)]) or (not prefix and len(owners) != len(planned)):
        raise ValueError("Each training frame needs exactly one ordered depth owner")
    if not metadata["pilot_four"] and not np.array_equal(planned, inputs.ids[inputs.train]):
        raise ValueError("Formal depth plan does not cover the frozen training split")
    used = np.unique(np.concatenate([window["idx"] for window in windows]))
    if np.intersect1d(used, inputs.ids[inputs.test]).size:
        raise ValueError("Evaluation RGB was supplied to depth")
    for frame in used:
        if sha256(inputs.paths[frame]) != metadata["image_sha256"][str(frame)]:
            raise ValueError(f"RGB differs from prediction provenance: frame {frame}")
    return metadata, windows, inputs.select_rows(owners), grid


def window_scales(windows, inputs, min_extent, domains, *, use_shared_edges=True, extended=False):
    priors, fits = {}, {}
    edges, overlaps = [], []
    for window in windows:
        name = window["id"]
        poses = inputs.poses[window["rows"]]
        prior = scale.trajectory_prior(window["vc"], window["vR"], poses[:, :3, 3], poses[:, :3, :3])
        priors[name] = prior
        if prior is None:
            continue
        mapped = prior["rotation"][None] @ window["vR"]
        delta = np.einsum("nab,nab->n", mapped, poses[:, :3, :3])
        angles = np.degrees(np.arccos(np.clip((delta - 1) / 2, -1, 1)))
        fits[name] = {"rotation_residual_median_deg": float(np.median(angles)),
                      "rotation_residual_max_deg": float(angles.max())}
    for a, b in zip(windows, windows[1:]):
        frames, i, j = np.intersect1d(a["idx"], b["idx"], return_indices=True)
        ratios = []
        for frame, x, y in zip(frames, i, j):
            depth_a, depth_b = a["depth"][x], b["depth"][y]
            if frame in domains:
                depth_a = np.where(domains[frame], depth_a, 0)
                depth_b = np.where(domains[frame], depth_b, 0)
            ratio = scale.frame_depth_ratio(depth_a, a["conf"][x], depth_b, b["conf"][y])
            if ratio is not None and np.isfinite(ratio) and ratio > 0:
                ratios.append(float(ratio))
        ratio = float(np.median(ratios)) if ratios else None
        linked = len(frames) >= scale.MIN_SHARED_FRAMES and ratio is not None
        if linked:
            edges.append((a["id"], b["id"], ratio))
        overlaps.append({"a": a["id"], "b": b["id"], "shared_frames": frames.tolist(),
                         "usable_shared_frames": len(ratios), "depth_ratio": ratio, "linked": linked})
    names = [window["id"] for window in windows]
    scales, constrained, diagnostics = scale.solve_window_scales(
        names, priors, edges if use_shared_edges else [], min_extent_m=min_extent)
    if extended:
        for window in windows:
            name = window["id"]
            prior = priors[name]
            if prior is None or name not in scales:
                continue
            local = window["vc"] @ prior["rotation"].T
            reference = inputs.poses[window["rows"], :3, 3]
            error = scales[name] * (local - local.mean(axis=0)) - (reference - reference.mean(axis=0))
            diagnostics[name]["trajectory_residual_after_solve_work"] = float(np.sqrt(np.square(error).sum(axis=1).mean()))
    for name, result in diagnostics.items():
        result.update(fits.get(name, {}))
        if result["trajectory_residual_rms_m"] is not None and not np.isfinite(result["trajectory_residual_rms_m"]):
            result["trajectory_residual_rms_m"] = None
    for row in overlaps:
        if extended:
            row["used_in_solve"] = row["linked"] and use_shared_edges
        if row["linked"] and row["a"] in scales and row["b"] in scales:
            row["residual_log_scale"] = float(np.log(scales[row["b"]] / (scales[row["a"]] * row["depth_ratio"])))
    return scales, constrained, diagnostics, overlaps


def raster(points, colors, pose, K, shape):
    xyz = (points - pose[:3, 3]) @ pose[:3, :3]
    front = np.flatnonzero(xyz[:, 2] > 0.1)
    local = xyz[front]
    height, width = shape
    u = np.rint(local[:, 0] / local[:, 2] * K[0, 0] + K[0, 2]).astype(int)
    v = np.rint(local[:, 1] / local[:, 2] * K[1, 1] + K[1, 2]).astype(int)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    pixel = v[inside] * width + u[inside]
    near = np.argsort(local[inside, 2])
    unique = np.unique(pixel[near], return_index=True)[1]
    hit = near[unique]
    out = np.full((height * width, 3), 18, np.uint8)
    out[pixel[hit]] = np.rint(np.clip(colors[front[inside][hit], ::-1], 0, 1) * 255).astype(np.uint8)
    return out.reshape(height, width, 3)


def label(image, text):
    out = cv2.copyMakeBorder(image, 24, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    cv2.putText(out, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (238, 238, 238), 1, cv2.LINE_AA)
    return out


def color_map(values, valid, which):
    low, high = np.percentile(values[valid], [2, 98]) if valid.any() else (0, 1)
    scaled = np.clip((values - low) / max(high - low, 1e-6), 0, 1)
    view = cv2.applyColorMap(np.uint8(scaled * 255), which)
    view[~valid] = (15, 15, 15)
    return view


def load_domains(inputs, rows, width, height):
    domains, fingerprints = {}, {}
    for frame in inputs.ids[rows]:
        path = inputs.masks.get(int(frame))
        if path is None:
            continue
        native = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if native is None or native.shape[::-1] != inputs.size:
            raise ValueError(f"Image-domain mask is unreadable or on the wrong RGB grid: {path}")
        domains[int(frame)] = cv2.resize(native, (width, height), interpolation=cv2.INTER_NEAREST) > 0
        if not domains[int(frame)].any():
            raise ValueError(f"Image-domain mask has no valid pixels: {path}")
        fingerprints[str(frame)] = sha256(path)
    return domains, fingerprints


def fuse(args):
    began = time.monotonic()
    inputs = Inputs.load(args.input)
    depth_folder = args.depth.resolve()
    metadata, windows, rows, (width, height) = load_windows(inputs, depth_folder, args.prefix)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "initial.npz").is_file():
        raise ValueError(f"Choose a separate output for a fusion rerun: {out}")
    if args.pilot_min_extent is not None and not (metadata["pilot_four"] or args.prefix):
        raise ValueError("A changed trajectory anchor gate is restricted to pilots")
    anchor = scale.MIN_EXTENT_M if args.pilot_min_extent is None else args.pilot_min_extent
    domains, mask_hashes = load_domains(inputs, rows, width, height)
    extended = args.study_diagnostics or (args.scale_mode, args.confidence_quantile, args.min_support,
                 args.support_log_ratio, args.voxel_size) != ("shared", 0.5, 2, fusion.SUPPORT_LOG_RATIO, fusion.VOXEL_M)
    scales, constrained, diagnostics, overlaps = window_scales(
        windows, inputs, anchor, domains, use_shared_edges=args.scale_mode == "shared", extended=extended)
    scale_report = {"source_depth": str(depth_folder), "method": metadata["method"],
               "units": "arbitrary work units", "physical_scale_known": False,
               "minimum_trajectory_extent_work": anchor, "windows": diagnostics, "shared_depth_edges": overlaps,
               "masked_training_frames": len(domains),
               "native_metric_key_note": "Keys ending in _m in reused scale diagnostics are work units."}
    if extended:
        scale_report["scale_mode"] = args.scale_mode
    write_json(out / "scale.json", scale_report)
    if len(constrained) != len(windows):
        unsupported = sorted({window["id"] for window in windows} - constrained)
        raise ValueError(f"No connected scale anchor for {unsupported}; see {out/'scale.json'}")

    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    shape = (len(inputs.ids), height, width)
    depths = np.lib.format.open_memmap(cache / "depth_m.npy", mode="w+", dtype=np.float32, shape=shape)
    good = np.lib.format.open_memmap(cache / "good.npy", mode="w+", dtype=np.bool_, shape=shape)
    depths[:] = 0
    good[:] = False
    K = resize_K(inputs.K[rows], width, height, *inputs.size)
    poses = inputs.poses[rows]
    sample_views = set(np.linspace(0, len(rows) - 1, min(4, len(rows)), dtype=int))
    owners, confidence_examples = {}, {}
    for window in windows:
        name = window["id"]
        factor = scales[name]
        for frame in window["new"]:
            j = int(np.searchsorted(window["idx"], frame))
            i = int(np.searchsorted(inputs.ids, frame))
            local = int(np.searchsorted(rows, i))
            z, conf = window["depth"][j], window["conf"][j]
            valid = (z > 0) & np.isfinite(z)
            high_conf = valid & (conf > np.median(conf))
            mask = fusion.confidence_mask(z, conf, confidence_quantile=args.confidence_quantile)
            continuity_count = int(mask.sum())
            sky = None if window["sky"] is None else window["sky"][j]
            if sky is not None:
                mask &= ~sky
            domain = domains.get(int(frame))
            if domain is not None:
                z = np.where(domain, z, 0)
                mask &= domain
            depths[i] = z * factor
            good[i] = mask
            owners[int(frame)] = {"id": int(frame), "window": name, "scale": factor,
                                  "positive_pixels": int(valid.sum()), "above_confidence_median": int(high_conf.sum()),
                                  "local_continuity": continuity_count,
                                  "sky_pixels": None if sky is None else int(sky.sum()), "prior_pixels": int(mask.sum())}
            if extended:
                threshold = fusion.confidence_threshold(conf, args.confidence_quantile)
                owners[int(frame)]["above_confidence_quantile"] = int((valid & (conf > threshold)).sum())
            if domain is not None:
                owners[int(frame)]["pixels_in_image_domain"] = int(domain.sum())
            if local in sample_views:
                confidence_examples[local] = conf.copy()
    depths.flush()
    good.flush()
    z, valid = depths[rows], good[rows]
    if np.any(valid.sum(axis=(1, 2)) < 2):
        raise ValueError("A training frame lacks a usable prior mask")
    frame_delta, revisit_report = None, None
    if args.revisit:
        labels = [owners[int(inputs.ids[row])]["window"] for row in rows]
        frame_delta, revisit_report = revisit.frame_log_scale_corrections(poses, K, z, valid, labels,
                                                                          diagnostics=extended)
        z *= np.exp(frame_delta).astype(np.float32)[:, None, None]
        depths[rows] = z
        depths.flush()

    neighbors = fusion.partners(poses)
    sample_rows, sample_cols = (value.ravel() for value in np.mgrid[:height:2, :width:2])
    cloud_xyz, cloud_rgb, raw_xyz, raw_rgb = [], [], [], []
    previews = []
    for j, row in enumerate(rows):
        frame = int(inputs.ids[row])
        color_grid = fusion.frame_image(inputs.paths[frame], height, width)
        distance = (z[j] > fusion.DEPTH_RANGE_M[0]) & (z[j] < fusion.DEPTH_RANGE_M[1])
        nearby = valid[j] & distance
        points, supported = fusion.supported_points(
            j, poses, K, z, valid, neighbors, sample_rows, sample_cols,
            min_support=args.min_support, support_log_ratio=args.support_log_ratio)
        support_map = supported.reshape(color_grid.shape[:2])
        cloud_xyz.append(points)
        cloud_rgb.append(fusion.frame_colors(color_grid, support_map))
        owner = owners[frame]
        owner["depth_quantiles_1_50_99_work"] = np.percentile(z[j][z[j] > 0], [1, 50, 99]).tolist()
        owner["in_distance_pixels"] = int(distance.sum())
        owner["prior_and_distance_pixels"] = int(nearby.sum())
        owner["stride2_candidates"] = int(nearby[::2, ::2].sum())
        owner["stride2_multiview_supported"] = int(len(points))
        owner["neighbor_count"] = len(neighbors[j])
        # Sample pre-filter geometry with the same stride and camera as the final cloud snapshots.
        take = np.flatnonzero(distance[sample_rows, sample_cols])[::max(1, len(rows) // 8)]
        v, u = sample_rows[take], sample_cols[take]
        rays = np.stack(((u - K[j, 0, 2]) / K[j, 0, 0], (v - K[j, 1, 2]) / K[j, 1, 1], np.ones(len(u))), 1)
        raw_xyz.append((rays * z[j, v, u, None]) @ poses[j, :3, :3].T + poses[j, :3, 3])
        raw_rgb.append(color_grid[v // 2, u // 2, ::-1] / 255.0)
        if j in sample_views:
            image = cv2.imread(str(inputs.paths[frame]))
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            rejected = np.empty((height, width, 3), np.uint8)
            rejected[:] = (40, 45, 160)
            rejected[nearby] = (130, 82, 36)
            supported_full = cv2.resize(support_map.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
            rejected[supported_full] = (54, 163, 80)
            previews.append((j, [label(image, f"RGB frame {frame}"),
                       label(color_map(z[j], z[j] > 0, cv2.COLORMAP_TURBO), "Camera-z, work units"),
                       label(color_map(confidence_examples[j], np.ones_like(valid[j]), cv2.COLORMAP_VIRIDIS), "Model confidence"),
                       label(rejected, "Rejected / candidates / multiview")]))

    points, colors, cloud_info = fusion.cloud_from_frames(cloud_xyz, cloud_rgb, args.cap,
                                                         base_voxel=args.voxel_size)
    if len(points) < 4:
        raise ValueError("The frozen multiview gate retained fewer than four points")
    raw_points, raw_colors = np.concatenate(raw_xyz), np.concatenate(raw_rgb)
    raw_points, raw_colors = fusion.voxel_down_sample(raw_points, raw_colors, fusion.VOXEL_M)
    inactive = np.setdiff1d(np.arange(len(inputs.ids)), rows)
    if np.any(good[inactive]) or np.any(depths[inactive]):
        raise ValueError("A depth cache slot outside the active training subset was populated")
    np.savez(cache / "frames.npz", frame_ids=inputs.ids, K=resize_K(inputs.K, width, height, *inputs.size))
    np.savez(out / "scales.npz", frame_ids=inputs.ids[rows], frame_scales=np.array([owners[int(inputs.ids[r])]["scale"] for r in rows]),
             revisit_log_scale=np.zeros(len(rows)) if frame_delta is None else frame_delta)
    write_ply(out / "fused.ply", points, colors, comment="Truck SfM work units; physical scale unknown")
    write_ply(out / "unfiltered.ply", raw_points, raw_colors, comment="Truck crop at 0.3 to 4.0 arbitrary work units; before confidence and multiview checks")
    views = []
    for j, panels in previews:
        before = raster(raw_points, raw_colors, poses[j], K[j], (height, width))
        after = raster(points, colors, poses[j], K[j], (height, width))
        panels.append(label(before, "Before geometric filtering"))
        panels.append(label(after, "After geometric filtering"))
        views.append(np.concatenate(panels, axis=1))
    if not cv2.imwrite(str(out / "depth-fusion.png"), np.concatenate(views, axis=0)):
        raise OSError("Could not write depth and fusion comparison")
    frame_reports = list(owners.values())
    counters = ("positive_pixels", "above_confidence_median", "local_continuity", "prior_pixels",
                "in_distance_pixels", "prior_and_distance_pixels", "stride2_candidates", "stride2_multiview_supported")
    if extended:
        counters += ("above_confidence_quantile",)
    report = {
        "method": metadata["method"], "depth_source": str(depth_folder), "input": str(inputs.path),
        "input_identity": inputs.identity, "input_manifest_slots": len(inputs.ids),
        "training_depth_slots": len(rows), "full_training_split_slots": len(inputs.train),
        "cleared_slots": inactive.size, "evaluation_slot_count": len(inputs.test),
        "train_frame_ids": inputs.ids[rows].tolist(), "evaluation_frame_ids": inputs.ids[inputs.test].tolist(),
        "evaluation_rgb_in_depth": 0, "resolution": [width, height], "depth_grid_intrinsics": "prepared integer-center K via resize_K",
        "color_range": "RGB float32 [0,1]", "units": "arbitrary SfM work units", "physical_scale_known": False,
        "neighbors": {"radius_work": fusion.NEIGHBOR_RADIUS_M, "angle_degrees": fusion.NEIGHBOR_ANGLE_DEG,
                      "neighbor_count_quantiles": np.percentile([len(n) for n in neighbors], [0, 50, 100]).tolist(),
                      "support_log_ratio": args.support_log_ratio},
        "depth_range_work": list(fusion.DEPTH_RANGE_M), "image_pixels": len(rows) * height * width,
        "filter_counts": {key: sum(frame[key] for frame in frame_reports) for key in counters},
        "per_frame": frame_reports, "depth_quantiles_1_50_99_work": np.percentile(z[z > 0], [1, 50, 99]).tolist(),
        "points_at_base_voxel": cloud_info["points_at_base_voxel"], "voxel_in_work_units": cloud_info["voxel_m"],
        "points": len(points), "prefilter_sample_points": len(raw_points), "revisit": revisit_report,
        "window_prediction_sha256": {window["id"]: window["prediction_sha256"] for window in windows},
        "seconds": time.monotonic() - began,
    }
    if extended:
        report["neighbors"]["min_support"] = args.min_support
        report["fusion_parameters"] = dict(confidence_quantile=args.confidence_quantile, edge_rel=fusion.EDGE_REL,
            min_support=args.min_support, support_log_ratio=args.support_log_ratio, base_voxel_work=args.voxel_size,
            scale_mode=args.scale_mode, revisit=args.revisit)
    if domains:
        report["image_domain_masks"] = {"resampling": "OpenCV INTER_NEAREST", "mask_sha256": mask_hashes,
                                        "excluded_depth_pixels": sum(int(m.size - m.sum()) for m in domains.values())}
    np.savez(out / "initial.partial.npz", points=points.astype(np.float32), colors=colors.astype(np.float32))
    report["initial_sha256"] = sha256(out / "initial.partial.npz")
    write_json(out / "report.json", report)
    (out / "initial.partial.npz").replace(out / "initial.npz")
    print(f"{len(rows)}/{len(inputs.train)} training depth slots, {len(points)} fused points, "
          f"{width}x{height}, {report['seconds']:.1f}s in {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--depth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cap", type=int, default=300_000)
    parser.add_argument("--prefix", action="store_true")
    parser.add_argument("--pilot-min-extent", type=float)
    parser.add_argument("--revisit", action="store_true")
    parser.add_argument("--scale-mode", choices=("trajectory", "shared"), default="shared")
    parser.add_argument("--confidence-quantile", type=float, default=0.5)
    parser.add_argument("--min-support", type=int, default=2)
    parser.add_argument("--support-log-ratio", type=float, default=fusion.SUPPORT_LOG_RATIO)
    parser.add_argument("--voxel-size", type=float, default=fusion.VOXEL_M)
    parser.add_argument("--study-diagnostics", action="store_true",
                        help="Record detailed scale, filter, and revisit diagnostics for experiments")
    args = parser.parse_args()
    if args.cap < 4 or (args.pilot_min_extent is not None and not 0 < args.pilot_min_extent <= scale.MIN_EXTENT_M):
        parser.error("Point cap must be at least four; a pilot extent must be in (0, 0.3]")
    if not 0 <= args.confidence_quantile < 1 or args.min_support < 1:
        parser.error("Confidence quantile must be in [0, 1) and minimum support must be positive")
    if not all(np.isfinite(value) and value > 0 for value in (args.support_log_ratio, args.voxel_size)):
        parser.error("Support log-ratio and voxel size must be finite and positive")
    fuse(args)
