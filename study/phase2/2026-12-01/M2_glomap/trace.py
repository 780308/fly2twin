#!/usr/bin/env python3
"""Capture the released native mapper on the frozen E03 Truck scene."""

import argparse
import csv
import importlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pycolmap as pc


FIRST_FRAMES = (68, 69, 70, 108, 109, 110, 225, 226, 227)
ANOMALIES = {69, 109, 226}
FROZEN_SHA = "737f8f84d4c1268710819af8e2c08f45e1e232736c947f779725ee067d5c0d41"
NATIVE_SHA = "2a05aa39a0dc69a8fed7385bc0dd6b987950660601747799fcbc8a415e5c9329"
HISTORIC_CODE = Path(__file__).resolve().parents[3] / "sprints/2026-12-01/experiments/E03_frontend"
sys.path.insert(0, str(HISTORIC_CODE))
from analyze import csv_file, fit_sim3, native_poses  # noqa: E402
from run import options_for, sha, write  # noqa: E402


def mapping_options(image_path, match_count_weighting):
    options = options_for("global", image_path)
    if match_count_weighting:
        options.mapper.rotation_averaging.reweighting = pc.RotationAveragingReweighting.INLIER_MATCH_COUNT
    return options


def open_pipeline(db, image_path, snapshots, match_count_weighting, *, tracks_only=False):
    options = mapping_options(image_path, match_count_weighting)
    if tracks_only:
        options.mapper.skip_global_positioning = True
        options.mapper.skip_bundle_adjustment = True
        options.mapper.skip_retriangulation = True
    manager = pc.ReconstructionManager()
    pipeline = pc.GlobalPipeline(options, db, manager)
    recorded = []

    def save_progress():
        if manager.size() != 1:
            raise RuntimeError("expected one active native reconstruction")
        path = snapshots / f"progress_{len(recorded):02d}"
        path.mkdir()
        manager.get(0).write_binary(path)
        recorded.append(path)

    pipeline.add_callback(int(pc.GlobalPipelineCallback.MODEL_UPDATE_CALLBACK), save_progress)
    pipeline.run()
    if manager.size() != 1:
        raise RuntimeError("expected one returned native reconstruction")
    path = snapshots / ("tracks_prerun" if tracks_only else "export")
    path.mkdir()
    manager.get(0).write_binary(path)
    return path, recorded


def serializable_transform(pose):
    if pose is None:
        return None
    return {"quat_xyzw": pose.rotation.quat.tolist(), "t": pose.translation.tolist()}


def make_graph(cache):
    """Replay the native cache->pose graph path for DB entries with stored E/F/H."""
    corr = cache.correspondence_graph
    graph = pc.PoseGraph()
    pair_data = {}
    keypoints = {i: np.array([p.xy for p in image.points2D]) for i, image in cache.images.items()}
    for pair_id, count in corr.num_matches_between_all_images().items():
        a, b = pc.pair_id_to_image_pair(pair_id)
        geo = corr.extract_two_view_geometry(a, b, True)
        config = pc.TwoViewGeometryConfiguration(geo.config).name
        stored = geo.cam2_from_cam1 is not None
        if not stored:
            matrix = {"CALIBRATED": "E", "UNCALIBRATED": "F", "PLANAR": "H",
                      "PANORAMIC": "H", "PLANAR_OR_PANORAMIC": "H"}.get(config)
            if matrix is None or getattr(geo, matrix) is None:
                raise ValueError(f"Native missing-matrix fitting would be needed for {pair_id} ({config})")
            camera_a = cache.camera(cache.image(a).camera_id)
            camera_b = cache.camera(cache.image(b).camera_id)
            if not pc.estimate_two_view_geometry_pose(camera_a, keypoints[a], camera_b, keypoints[b], geo):
                raise ValueError(f"Relative-pose decomposition failed for {pair_id}")
            transform = geo.cam2_from_cam1
            norm = np.linalg.norm(transform.translation)
            if norm > 1e-12:
                transform.translation = transform.translation / norm
                geo.cam2_from_cam1 = transform
        graph.add_edge(a, b, pc.PoseGraphEdge(cam2_from_cam1=geo.cam2_from_cam1, num_matches=count, valid=True))
        pair_data[pair_id] = {"config": config, "cached_inliers": count, "db_pose_stored": stored,
                              "pair_cam2_from_cam1": serializable_transform(geo.cam2_from_cam1),
                              "tri_angle_rad": geo.tri_angle}
    return graph, pair_data


def capture_rotation(stage, reconstruction, graph, pair_data):
    descriptions = {}
    for pair_id, data in pair_data.items():
        a, b = pc.pair_id_to_image_pair(pair_id)
        image_a, image_b = reconstruction.image(a), reconstruction.image(b)
        relative = None
        residual = None
        if image_a.has_pose and image_b.has_pose:
            ra, rb = (im.cam_from_world().rotation for im in (image_a, image_b))
            relative = rb * ra.inverse()
            original = graph.get_edge(a, b).cam2_from_cam1.rotation
            residual = float(np.degrees(original.angle_to(relative)))
        descriptions[pair_id] = {"valid": graph.is_valid(pair_id),
                                 "relative_quat_xyzw": relative.quat.tolist() if relative is not None else None,
                                 "pair_residual_deg": residual}
    return {"stage": stage, "registered": reconstruction.num_reg_images(),
            "valid_edges": sum(x["valid"] for x in descriptions.values()), "pairs": descriptions}


def replay_rotation(db, image_path, match_count_weighting):
    options = mapping_options(image_path, match_count_weighting)
    cache = pc.DatabaseCache.create(db, pc.DatabaseCacheOptions(min_num_matches=options.min_num_matches,
                                    ignore_watermarks=options.ignore_watermarks))
    decompose_recon = pc.Reconstruction()
    decompose_recon.load(cache)
    decompose_graph, pair_data = make_graph(cache)
    rotation_options = options.mapper.get_rotation_averaging()
    rotation_options.filter_unregistered = False
    # For this single 251-frame component, the high-level solver's additional
    # largest-component cleanup leaves the same frames as the pipeline pre-pass.
    if not pc.run_rotation_averaging(rotation_options, decompose_graph, decompose_recon, cache.pose_priors):
        raise RuntimeError("component rotation replay failed")
    decomposition = capture_rotation("component_prepass", decompose_recon, decompose_graph, pair_data)
    if decomposition["registered"] != cache.num_images():
        raise RuntimeError("component split requires reproducing the outer native component loop")

    component_cache = pc.DatabaseCache.create_from_cache(cache, pc.DatabaseCacheOptions(
        image_names={image.name for image in decompose_recon.images.values()}))
    reconstruction = pc.Reconstruction()
    reconstruction.load(component_cache)
    graph, component_pairs = make_graph(component_cache)
    if pair_data.keys() != component_pairs.keys() or not all(graph.is_valid(i) for i in component_pairs):
        raise RuntimeError("component cache changed the edge population")
    states = [capture_rotation("component_graph_reloaded", reconstruction, graph, component_pairs)]
    for stage, only_registered in (("mapper_rotation_pass_1", False), ("mapper_rotation_pass_2", True)):
        rotation_options.filter_unregistered = only_registered
        if not pc.run_rotation_averaging(rotation_options, graph, reconstruction, component_cache.pose_priors):
            raise RuntimeError(f"{stage} replay failed")
        states.append(capture_rotation(stage, reconstruction, graph, component_pairs))
    return pair_data, [decomposition, *states], reconstruction


def model_state(model, image_ids, points, all_frame_names):
    first, second = [model.image(i) for i in image_ids]
    cam_a, cam_b = [image.cam_from_world() for image in (first, second)]
    relative = cam_b.rotation * cam_a.rotation.inverse()
    center_a, center_b = [im.projection_center() for im in (first, second)]
    center_data = dict.fromkeys(("center_first", "center_second", "center_second_minus_first_in_camera_1",
                                 "step_native_units", "step_over_median"))
    if np.isfinite([center_a, center_b]).all():
        step = float(np.linalg.norm(center_a - center_b))
        others = np.array([model.find_image_with_name(name).projection_center() for name in all_frame_names])
        steps = np.linalg.norm(np.diff(others, axis=0), axis=1)
        median = float(np.median(steps[np.isfinite(steps)]))
        deltas = cam_a.rotation.matrix() @ (center_b - center_a)
        center_data.update(center_first=center_a.tolist(), center_second=center_b.tolist(),
                           center_second_minus_first_in_camera_1=deltas.tolist(), step_native_units=step,
                           step_over_median=step / median if median > 0 else None)
    track_ids = []
    for original, image in zip(points, (first, second)):
        lookup = image.points2D
        indices = np.unique(original)
        track_ids.append({i: int(lookup[int(i)].point3D_id) if lookup[int(i)].has_point3D() else None for i in indices})
    return {"relative_rotation_deg": float(np.degrees(pc.Rotation3d().angle_to(relative))),
            "relative_quat_xyzw": relative.quat.tolist(), **center_data}, track_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e03", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reuse-native-models", type=Path, help="Analyze a saved native snapshot directory")
    parser.add_argument("--match-count-weighting", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    e03, images, out = (x.resolve() for x in (args.e03, args.images, args.out))
    out.mkdir()
    original = e03 / "frozen.db"
    library = Path(importlib.import_module("pycolmap._core").__file__)
    if sha(original) != FROZEN_SHA or sha(library) != NATIVE_SHA or pc.has_cuda:
        raise ValueError("Frozen E03 database or CPU wheel identity differs")
    shutil.copyfile(original, out / "input_copy.db")
    db = pc.Database.open(out / "input_copy.db")
    frames = json.loads((e03 / "frames.json").read_text())
    all_frame_names = [frame["name"] for frame in frames]
    historical = {route: pc.Reconstruction(e03 / route / "models/0") for route in ("global", "incremental")}
    options = mapping_options(images, args.match_count_weighting)
    (out / "mapping_options.txt").write_text(options.summary(write_type=True) + "\n")
    if args.reuse_native_models is None:
        snapshots = out / "models"
        snapshots.mkdir()
        tracks_path, no_progress = open_pipeline(db, images, snapshots, args.match_count_weighting, tracks_only=True)
        if no_progress:
            raise RuntimeError("unexpected progress callbacks in track-only prefix")
        export_path, progress = open_pipeline(db, images, snapshots, args.match_count_weighting)
    else:
        snapshots = args.reuse_native_models.resolve()
        tracks_path, export_path = snapshots / "tracks_prerun", snapshots / "export"
        progress = sorted(snapshots.glob("progress_*"))
    pair_data, rotation_states, rotation_result = replay_rotation(db, images, args.match_count_weighting)
    write(out / "rotation_graph.json", {"pairs": pair_data, "stages": rotation_states})
    if not 3 <= len(progress) <= 5:
        raise ValueError(f"Unexpected native callback count {len(progress)}")
    stage_labels = ["post_global_positioning", *(f"ba_callback_{i}_before_filter" for i in range(1, len(progress) - 1)),
                    "post_retriangulation_and_refinement"]
    models = {"native_track_establishment": pc.Reconstruction(tracks_path),
              **{s: pc.Reconstruction(p) for s, p in zip(stage_labels, progress)},
              "native_export": pc.Reconstruction(export_path),
              "e03_global": historical["global"], "e03_incremental": historical["incremental"]}
    # The native track-only prefix provides an independent check of replayed orientations.
    ids = rotation_result.reg_image_ids()
    baseline = min(ids)
    prefix = models["native_track_establishment"]
    rotation_gap = 0.0
    for i in ids:
        a, b = [(model.image(i).cam_from_world().rotation * model.image(baseline).cam_from_world().rotation.inverse())
                for model in (prefix, rotation_result)]
        rotation_gap = max(rotation_gap, float(np.degrees(a.angle_to(b))))
    rows, features, edge_detail = [], [], []
    for first_frame in FIRST_FRAMES:
        names = [f"{i:06d}.jpg" for i in (first_frame, first_frame + 1)]
        a, b = image_ids = [models["native_export"].find_image_with_name(name).image_id for name in names]
        pair_id = pc.image_pair_to_pair_id(a, b)
        stored = db.read_two_view_geometry(a, b)
        raw = db.read_matches(a, b)
        verified = {tuple(map(int, match)): i for i, match in enumerate(stored.inlier_matches)}
        raw_keys = [tuple(map(int, match)) for match in raw]
        if not verified.keys() <= set(raw_keys):
            raise ValueError(f"Verified match missing from raw rows for {names}")
        keypoints_a, keypoints_b = [db.read_keypoints(i) for i in image_ids]
        stage_details, track_id_tables = {}, {}
        for stage, model in models.items():
            details, ids = model_state(model, image_ids, raw.T, all_frame_names)
            stage_details[stage], track_id_tables[stage] = details, ids
        pair = pair_data[pair_id]
        pose = pc.Rotation3d(pair["pair_cam2_from_cam1"]["quat_xyzw"])
        if a > b:
            pose = pose.inverse()
        edge_type = "anomaly" if first_frame in ANOMALIES else "control"
        shared_counts = dict.fromkeys(models, 0)
        for i, (ka, kb) in enumerate(raw_keys):
            row = {"from_frame": first_frame, "to_frame": first_frame + 1, "edge_type": edge_type,
                   "db_image_id_a": a, "db_image_id_b": b, "raw_match_row": i,
                   "verified_inlier": (ka, kb) in verified, "inlier_row": verified.get((ka, kb)),
                   "keypoint_idx_a": ka, "keypoint_idx_b": kb,
                   "x_a": float(keypoints_a[ka, 0]), "y_a": float(keypoints_a[ka, 1]),
                   "x_b": float(keypoints_b[kb, 0]), "y_b": float(keypoints_b[kb, 1])}
            for stage, ids in track_id_tables.items():
                x, y = ids[0][ka], ids[1][kb]
                row[f"{stage}_point_id_a"] = x
                row[f"{stage}_point_id_b"] = y
                same = x is not None and x == y
                row[f"{stage}_same_point"] = same
                if row["verified_inlier"] and same:
                    shared_counts[stage] += 1
            features.append(row)
        compact = {"from_frame": first_frame, "to_frame": first_frame + 1, "edge_type": edge_type,
                   "db_image_id_a": a, "db_image_id_b": b, "raw_matches": len(raw),
                   "verified_inliers": len(verified), "db_config": pc.TwoViewGeometryConfiguration(stored.config).name,
                   "stored_pose": pair["db_pose_stored"], "entered_pose_graph": True,
                   "pair_rotation_deg": float(np.degrees(pc.Rotation3d().angle_to(pose))),
                   "pair_to_incremental_deg": float(np.degrees(pose.angle_to(pc.Rotation3d(
                       stage_details["e03_incremental"]["relative_quat_xyzw"]))))}
        rotation_details = {}
        for snapshot in rotation_states:
            stage = snapshot["stage"]
            details = snapshot["pairs"][pair_id]
            rotation_details[stage] = details
            compact[f"{stage}_valid"] = details["valid"]
            compact[f"{stage}_pair_residual_deg"] = details["pair_residual_deg"]
            if details["relative_quat_xyzw"] is not None:
                relative = pc.Rotation3d(details["relative_quat_xyzw"])
                compact[f"{stage}_rotation_deg"] = float(np.degrees(pc.Rotation3d().angle_to(relative)))
            else:
                compact[f"{stage}_rotation_deg"] = None
        for stage, details in stage_details.items():
            compact[f"{stage}_rotation_deg"] = details["relative_rotation_deg"]
            compact[f"{stage}_step_over_median"] = details["step_over_median"]
            compact[f"{stage}_same_track_inliers"] = shared_counts[stage]
        rows.append(compact)
        edge_detail.append({"edge": compact, "rotation": rotation_details, "models": stage_details})
    csv_file(out / "edge_trace.csv", rows)
    csv_file(out / "keypoint_trace.csv", features)
    write(out / "edge_snapshots.json", edge_detail)
    if sha(original) != FROZEN_SHA:
        raise RuntimeError("Frozen database changed")
    native_global, _ = native_poses(models["native_export"], frames)
    e03_global, _ = native_poses(models["e03_global"], frames)
    train = np.array([f["split"] == "train" for f in frames])
    scale, orient, shift = fit_sim3(native_global[train, :3, 3], e03_global[train, :3, 3])
    gap = np.linalg.norm(scale * native_global[:, :3, 3] @ orient.T + shift - e03_global[:, :3, 3], axis=1)
    write(out / "run.json", {"frozen_db": str(original), "db_sha256": FROZEN_SHA, "pycolmap": pc.__version__,
                             "native_sha256": NATIVE_SHA, "images": str(images), "snapshot_frames": 251,
                             "native_snapshots": str(snapshots),
                             "source_commit": "be5e29168d4aff238409d60424812df66aac919f",
                             "rotation_weighting": options.mapper.rotation_averaging.reweighting.name,
                             "interesting_edges": len(rows), "feature_rows": len(features),
                             "native_track_prefix_max_orientation_delta_deg": rotation_gap,
                             "export_e03_sim3_center_gap_median_model_units": float(np.median(gap)),
                             "export_e03_sim3_center_gap_max_model_units": float(np.max(gap)),
                             "wall_seconds": time.perf_counter() - start,
                             "counts": {s: {"images": m.num_reg_images(), "points": m.num_points3D(),
                                            "observations": m.compute_num_observations()} for s, m in models.items()}})
    db.close()


if __name__ == "__main__":
    main()
