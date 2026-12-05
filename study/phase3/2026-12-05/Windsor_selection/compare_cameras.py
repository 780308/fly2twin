#!/usr/bin/env python3
"""Measure both Windsor cameras and apply the frozen Phase III frontend gates."""

import argparse
import math
from pathlib import Path

import numpy as np

from recon.io.common import dump, load_json
from select_windsor import LOW_PARALLAX_DEG, read_csv, rot_deg, write_csv


def distribution(values):
    values = np.asarray(values, dtype=float)
    return {"n": len(values), "mean": float(np.mean(values)),
            **dict(zip(("min", "p10", "p25", "p50", "p75", "p90", "p95", "max"),
                       np.percentile(values, [0, 10, 25, 50, 75, 90, 95, 100]).tolist()))} if len(values) else {"n": 0}


def angles(cosines):
    return np.degrees(np.arccos(np.clip(cosines, -1., 1.)))


def normalized(rays):
    norm = np.linalg.norm(rays, axis=-1, keepdims=True)
    return rays / norm


def get_camera_metrics(arm, root):
    import pycolmap as pc

    plan = load_json(arm / "selected_source_frames.json")["rows"]
    if len(plan) != 176 or [row["pts_bin"] for row in plan] != list(range(176)):
        raise ValueError(f"{arm} does not have one intended view in each of 176 bins")
    report = load_json(arm / "camera/sfm.json")
    rec = pc.Reconstruction(arm / "camera/shared")
    expected = {int(row["frame_id"]): row for row in plan}
    registered = {int(Path(rec.image(i).name).stem): rec.image(i) for i in rec.reg_image_ids()}
    if not set(registered) <= set(expected) or len(registered) != report["registered_frames"]:
        raise ValueError(f"{arm} sparse model and report registration mismatch")
    centers = {fid: image.projection_center() for fid, image in registered.items()}
    centers_by_image = {image.image_id: centers[fid] for fid, image in registered.items()}
    rotations = {fid: image.cam_from_world().rotation.matrix() for fid, image in registered.items()}
    xyz = {point_id: np.asarray(point.xyz) for point_id, point in rec.points3D.items()}
    tuple_ids = {fid: {point.point3D_id for point in image.get_observation_points2D()} for fid, image in registered.items()}
    observations, tracks, edges = [], [], []
    for row in plan:
        fid = int(row["frame_id"])
        image = registered.get(fid)
        if image is None or not tuple_ids[fid]:
            observations.append(dict(frame_id=fid, pts=row["pts"], pts_bin=row["pts_bin"], split=row["frozen_split"],
                                     registered=image is not None, observations=0, residual_mean_px=None,
                                     center_x=None, center_y=None, center_z=None))
            continue
        features = image.get_observation_points2D()
        uv = np.asarray([point.xy for point in features])
        locations = np.asarray([xyz[point.point3D_id] for point in features])
        camera_xyz = image.cam_from_world() * locations
        projections = image.camera.img_from_cam(camera_xyz)
        errors = np.linalg.norm(uv - projections, axis=1)
        if not np.isfinite(errors).all():
            raise ValueError(f"{arm} frame {fid} contains invalid observation reprojections")
        observations.append(dict(frame_id=fid, pts=row["pts"], pts_bin=row["pts_bin"], split=row["frozen_split"],
                                 registered=True, observations=len(errors), residual_mean_px=float(np.mean(errors)),
                                 center_x=centers[fid][0], center_y=centers[fid][1], center_z=centers[fid][2],
                                 errors=errors))
    for point_id, point in rec.points3D.items():
        elements = point.track.elements
        references = np.asarray([centers_by_image[e.image_id] for e in elements])
        directions = normalized(xyz[point_id] - references)
        triang = float(angles(np.min(directions @ directions.T))) if len(elements) >= 2 else None
        tracks.append(dict(point_id=point_id, observations=len(elements), point_reprojection_mean_px=point.error,
                           max_pair_triangulation_angle_deg=triang))
    shared_angle_samples = []
    for row_a, row_b in zip(plan[:-1], plan[1:]):
        a, b = int(row_a["frame_id"]), int(row_b["frame_id"])
        present = a in registered and b in registered
        shared, median, rotation, step, optical = set(), None, None, None, None
        if present:
            rotation = rot_deg(rotations[b] @ rotations[a].T)
            optical = float(angles(rotations[b][2] @ rotations[a][2]))
            step = float(np.linalg.norm(centers[a] - centers[b]))
            shared = tuple_ids[a] & tuple_ids[b]
            if shared:
                locations = np.asarray([xyz[pid] for pid in sorted(shared)])
                x, y = normalized(locations - centers[a]), normalized(locations - centers[b])
                edge_angles = angles(np.sum(x * y, axis=1))
                if np.isfinite(edge_angles).all():
                    shared_angle_samples.append(edge_angles)
                    median = float(np.median(edge_angles))
        failure = "" if median is not None else "unregistered" if not present else "nonfinite" if shared else "no_shared_points"
        edges.append(dict(from_bin=row_a["pts_bin"], to_bin=row_b["pts_bin"], from_frame=a, to_frame=b,
                          from_pts=row_a["pts"], to_pts=row_b["pts"], edge_split="train_train" if row_a["frozen_split"] == row_b["frozen_split"] == "train" else "involves_dev",
                          elapsed_pts_s=(row_b["timestamp_ns"] - row_a["timestamp_ns"]) / 1e9, both_registered=present,
                          shared_sparse_tracks=len(shared), median_shared_ray_angle_deg=median,
                          low_parallax_or_failure=median is None or median < LOW_PARALLAX_DEG, failure=failure,
                          so3_deg=rotation, optical_axis_deg=optical, camera_step_sfm_units=step))
    steps = [row["camera_step_sfm_units"] for row in edges if row["camera_step_sfm_units"] is not None]
    median_step = float(np.median(steps)) if steps else 0.0
    for row in edges:
        step = row["camera_step_sfm_units"]
        row["camera_step_over_own_median"] = step / median_step if step is not None and median_step > 0 else None
        row["potential_jump"] = step is not None and (row["so3_deg"] > 60. or row["optical_axis_deg"] > 60.
                                                       or (median_step > 0 and step > 5. * median_step))
        # The fixed gate counts missing edges as failures and supplies zero for their angle quantiles.
        row["effective_median_shared_ray_angle_deg"] = row["median_shared_ray_angle_deg"] or 0.0
    stats = {}
    for key in ("all", "train_train", "involves_dev"):
        group = [row for row in edges if key == "all" or row["edge_split"] == key]
        stats[key] = {"edges": len(group), "low_parallax_or_failure_edges": sum(row["low_parallax_or_failure"] for row in group),
                      "missing_geometry_edges": sum(bool(row["failure"]) for row in group),
                      **{field: distribution([row[field] for row in group if row[field] is not None]) for field in
                         ("elapsed_pts_s", "shared_sparse_tracks", "median_shared_ray_angle_deg", "effective_median_shared_ray_angle_deg",
                          "so3_deg", "optical_axis_deg", "camera_step_sfm_units", "camera_step_over_own_median")}}
    observation_arrays = [r.pop("errors") for r in observations if "errors" in r]
    residuals = np.concatenate(observation_arrays) if observation_arrays else np.array([])
    if len(residuals) and not math.isclose(float(np.mean(residuals)), report["observation_weighted_mean_error"], abs_tol=1e-8):
        raise ValueError(f"{arm} reprojection aggregation differs from the frozen SfM implementation")
    track_counts = np.array([r["observations"] for r in tracks])
    if int(track_counts.sum()) != len(residuals) or len(tracks) != report["points"]:
        raise ValueError(f"{arm} sparse observation and report counts disagree")
    output = dict(sfm_dir=str(arm / "camera/shared"), expected_frames=len(plan), registered_frames=len(registered),
                  registration_fraction=len(registered) / len(plan),
                  registered_training_frames=sum(expected[i]["frozen_split"] == "train" for i in registered),
                  registered_development_frames=sum(expected[i]["frozen_split"] == "holdout" for i in registered),
                  missing_bins=sorted(expected[i]["pts_bin"] for i in set(expected) - set(registered)),
                  development=[(int(row["frame_id"]), row["pts"], row["sfm_image_sha256"]) for row in plan if row["frozen_split"] == "holdout"],
                  sparse_points=len(tracks), sparse_observations=len(residuals), track_observations=distribution(track_counts),
                  track_length_histogram={int(value): int(count) for value, count in zip(*np.unique(track_counts, return_counts=True))},
                  track_max_pair_triangulation_angle=distribution([r["max_pair_triangulation_angle_deg"] for r in tracks if r["max_pair_triangulation_angle_deg"] is not None]),
                  observation_reprojection_px=distribution(residuals), observations_per_registered_frame=distribution([r["observations"] for r in observations if r["registered"]]),
                  all_shared_rays_in_adjacent_images_deg=distribution(np.concatenate(shared_angle_samples) if shared_angle_samples else []),
                  edge_groups=stats, potential_jump_bins=[(row["from_bin"], row["to_bin"]) for row in edges if row["potential_jump"]],
                  pycolmap_version=report["pycolmap_version"], mapping_runtime_s={field: report[field] for field in
                        ("extract_seconds", "match_seconds", "mapping_seconds", "seconds")})
    write_csv(root / "adjacent_edges.csv", edges)
    write_csv(root / "registration.csv", observations)
    write_csv(root / "sparse_tracks.csv", tracks)
    dump(root / "camera_metrics.json", output)
    return output, edges


def check_a(a, a_metrics, edges):
    historical = read_csv(a / "camera/adjacent_pts_geometry.csv")
    if len(historical) != len(edges) or len(edges) != 175:
        raise ValueError("A adjacent-edge count changed")
    for saved, measured in zip(historical, edges):
        if (int(saved["from_frame"]) != measured["from_frame"] or int(saved["to_frame"]) != measured["to_frame"]
                or int(saved["shared_sparse_tracks"]) != measured["shared_sparse_tracks"]
                or not math.isclose(float(saved["median_shared_track_ray_angle_deg"]), measured["median_shared_ray_angle_deg"], abs_tol=1e-8)):
            raise ValueError(f"A disagrees with the archived adjacent geometry at PTS bin {measured['from_bin']}")
    if a_metrics["edge_groups"]["all"]["low_parallax_or_failure_edges"] != 25:
        raise ValueError("A no longer reproduces the freeze's 25 low-parallax edges")


def gate(a, b):
    pa, pb = a["edge_groups"]["all"], b["edge_groups"]["all"]
    tracks_a, tracks_b = pa["shared_sparse_tracks"], pb["shared_sparse_tracks"]
    ratios = {rank: tracks_b[rank] / tracks_a[rank] for rank in ("p10", "p50")}
    errors = b["observation_reprojection_px"]
    return {"full_largest_model_and_frozen_split": b["registered_frames"] == 176 and b["registered_training_frames"] == 154
                  and b["registered_development_frames"] == 22 and a["development"] == b["development"],
            "low_parallax_edge_budget": pb["edges"] == 175 and pb["low_parallax_or_failure_edges"] <= 20,
            "median_parallax_retained": pb["effective_median_shared_ray_angle_deg"]["p50"] >= .95 * pa["effective_median_shared_ray_angle_deg"]["p50"],
            "adjacent_track_improvement_and_retention": min(ratios.values()) >= .95 and max(ratios.values()) >= 1.05,
            "observation_reprojection_mean_retained": bool(errors["n"] and errors["mean"] <= 1.10 * a["observation_reprojection_px"]["mean"]),
            "no_flagged_global_jumps": not b["potential_jump_bins"]}


def create_plot(a, b, arrows_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), layout="constrained", sharex=True)
    styles = [("A · sharpness", a, "#5b677c"), ("B · parallax and track selection", b, "#007d65")]
    for label, rows, color in styles:
        for ax, field in zip(axes, ("effective_median_shared_ray_angle_deg", "shared_sparse_tracks", "camera_step_over_own_median")):
            ax.plot([int(row["from_bin"]) for row in rows], [float(row[field]) if row[field] else float("nan") for row in rows],
                    color=color, alpha=.85, linewidth=.85, label=label)
    axes[0].axhline(LOW_PARALLAX_DEG, linestyle="--", color="#8e3c21", linewidth=1, label="Threshold 0.5°")
    axes[0].legend(loc="upper right", frameon=False)
    for ax, label in zip(axes, ("Median common-ray angle (°)", "Shared sparse tracks", "Step / own median")):
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    axes[-1].set_xlabel("Starting PTS bin of adjacent pair")
    fig.savefig(arrows_path, dpi=150)
    plt.close(fig)


def compare(a, b, root):
    outputs = []
    for arm, label in ((a, "A"), (b, "B")):
        out = root / label
        out.mkdir(parents=True)
        outputs.append(get_camera_metrics(arm, out))
    (a_metrics, a_edges), (b_metrics, b_edges) = outputs
    check_a(a, a_metrics, a_edges)
    checks = gate(a_metrics, b_metrics)
    status = ("PASS_AWAITING_BACKEND_ADMISSION" if all(checks.values())
              else "REVIEW_POTENTIAL_JUMPS" if all(v for k, v in checks.items() if k != "no_flagged_global_jumps")
              else "FAIL_KEEP_A")
    dump(root / "camera_gate.json", {"decision": status, "checks": checks,
         "A": a_metrics, "B": b_metrics,
         "development_split_verification": "same 22 ordered (source frame, source PTS, original JPEG SHA-256) tuples"})
    print(status)
    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot-only", action="store_true", help="Plot the saved per-edge tables using the plotting environment")
    args = parser.parse_args()
    if args.plot_only:
        edges = [read_csv(args.output / label / "adjacent_edges.csv") for label in ("A", "B")]
        create_plot(*edges, args.output / "adjacent_ab.png")
        return
    if not args.baseline:
        parser.error("--baseline is required when reading a camera model")
    if args.candidate:
        args.output.mkdir(parents=True)
        compare(args.baseline, args.candidate, args.output)
    else:
        args.output.mkdir(parents=True)
        measured, edges = get_camera_metrics(args.baseline, args.output)
        check_a(args.baseline, measured, edges)
        print("A metrics reproduce all 175 historical adjacent edges and the frozen gate")


if __name__ == "__main__":
    main()
