"""Rebuild TUM clearance, fixed-route evidence and a portable metric USD base."""

import argparse
import csv
import json
import os
from pathlib import PurePosixPath, Path
from time import perf_counter

import numpy as np

from scripts.phase6.dynamics.safety import MapGuard
from scripts.phase9.engineering import projective_map
from scripts.phase9.navigation import tum_map

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FIXED = HERE / "fixed" / "robot"
MAP_CONFIG = REPO / "scripts/phase9/navigation/tum_map.json"
MODEL = REPO / "scripts/phase6/dynamics/model.json"
DATASET = "rgbd_dataset_freiburg1_room"
DEFAULT_ROBOT = REPO.parent / "fly2twin_work/phase12_tum_real2sim_20261217/fixed/robot"


def read(path):
    return json.loads(path.read_text())


def write(path, receipt):
    with path.open("x") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")


def frozen_inputs(run, raw):
    link = run / "input" / DATASET
    if link.resolve(strict=True) != raw:
        raise ValueError(f"{link} must resolve to --raw {raw}")
    survey = run / "survey"
    config = read(survey / "survey.json")
    protocol = read(survey / "protocol.json")
    if Path(config["dataset_root"]).resolve(strict=True) != raw:
        raise ValueError("Survey declares a different raw dataset")
    for name in ("survey.json", "survey.npz", "frames.csv", "registered_rgbd_tsdf.ply"):
        path = survey / name
        if path.resolve(strict=True) != path or tum_map.digest(path) != protocol["frozen_survey_sha256"][name]:
            raise ValueError(f"Survey product changed or leaves its run directory: {path}")
    if tum_map.digest(survey / "frames.csv") != protocol["published_legacy_roster_sha256"]:
        raise ValueError("The survey did not reproduce the frozen legacy roster")
    if protocol["depth_png_units_per_m"] != 5000 or config["units"] != "m":
        raise ValueError("Expected metric Kinect optical depth in units of 1/5000 m")
    for name in ("groundtruth.txt", "accelerometer.txt", "depth.txt"):
        path = raw / name
        if not path.resolve(strict=True).is_relative_to(raw):
            raise ValueError(f"Raw input leaves the dataset: {path}")
    indexed = []
    for line in (raw / "depth.txt").read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        name = PurePosixPath(fields[1])
        if (name.parts != ("depth", name.name) or name.suffix != ".png" or
                not (raw / name).resolve(strict=True).is_relative_to(raw)):
            raise ValueError(f"Invalid indexed depth path under {raw}: {name}")
        indexed.append(str(name))
    if len(indexed) != len(set(indexed)):
        raise ValueError("Depth index contains duplicate filenames")
    with (survey / "frames.csv").open(newline="") as stream:
        holdout = {row["depth"] for row in csv.DictReader(stream) if row["training"] == "False"}
    extra_path = survey / "extra/frames.csv"
    if tum_map.digest(extra_path) != protocol["published_extra_roster_sha256"]:
        raise ValueError("The survey did not reproduce the frozen additional development roster")
    with extra_path.open(newline="") as stream:
        additional = {row["depth"] for row in csv.DictReader(stream)}
    with np.load(survey / "survey.npz", allow_pickle=False) as data:
        transform = data["T_world_from_mocap"]
    rotation = transform[:3, :3]
    if (not np.array_equal(transform[3], [0, 0, 0, 1]) or
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8) or
            not np.isclose(np.linalg.det(rotation), 1, atol=1e-8) or
            not np.allclose(transform, config["floor"]["mocap_to_z_up_floor"], atol=1e-9)):
        raise ValueError("Expected the survey's proper rigid, meter-preserving mocap-to-world transform")
    frames, evidence = tum_map.qualified_frames(raw, survey, transform, read(MAP_CONFIG))
    used = {record[1][1] for record in frames}
    if (len(indexed), len(holdout), len(additional), len(used), len(used & additional)) != (1360, 91, 91, 1268, 91):
        raise ValueError(f"Regenerated engineering observation split differs from the frozen split: {evidence}")
    if used & holdout or not holdout <= set(indexed):
        raise ValueError("Frozen legacy holdout depth leaked into the engineering map")
    return survey, config, evidence | {
        "raw_root_resolved": str(raw), "declared_input": str(link),
        "camera_convention": protocol["camera_convention"],
        "T_world_from_mocap": transform.tolist(),
        "extra_development_depth_observations_used": len(used & additional),
        "holdout_policy": "Only 91 legacy held-out depths withheld from engineering; additional 91 development depths excluded from appearance training.",
        "strict_depth_manifest": "strict/input_depth_manifest.csv",
        "native_depth_evidence": "map/native_depth_evidence.csv",
    }


def route_record(map_dir, destination, frozen):
    map_file = map_dir / "conservative_navigation_map.npz"
    points = np.array(frozen["waypoints_xy_m"], dtype=float)
    guard = MapGuard(map_file, read(MODEL))
    delta = np.diff(points, axis=0)
    legs = np.linalg.norm(delta, axis=1)
    headings = np.arctan2(delta[:, 1], delta[:, 0])
    turns = np.degrees((np.diff(headings) + np.pi) % (2 * np.pi) - np.pi)
    segments = list(zip(points[:-1], points[1:]))
    net_clearance = [guard.clearance(start, stop) for start, stop in segments]
    with np.load(map_file, allow_pickle=False) as grid:
        waypoint_ij = np.floor((points - guard.origin) / guard.cell).astype(int)
        if np.any(waypoint_ij < 0) or np.any(waypoint_ij >= guard.shape):
            raise ValueError("A frozen waypoint lies outside the regenerated map")
        labels = grid["components"][tuple(waypoint_ij.T)]
    with np.load(map_dir / "observed_free_map.npz", allow_pickle=False) as evidence:
        support = evidence["floor_evidence_frames"]
        support_interpolated = evidence["interpolated_ground_mask"]
    required_frames = read(MAP_CONFIG)["floor_min_frames"]
    # Conservatively intersect every cell with the swept robot envelope. The
    # half-sample correction covers the unsampled portions of both segments.
    centers = guard.origin + (np.indices(support.shape).reshape(2, -1).T + .5) * guard.cell
    footprint = np.zeros(support.size, dtype=bool)
    for (start, stop), leg in zip(segments, legs):
        intervals = int(np.ceil(leg / (guard.cell / 8)))
        reach = guard.radius + leg / (2 * intervals)
        for p in np.linspace(start, stop, intervals + 1):
            distances = np.maximum(np.abs(centers - p) - guard.cell / 2, 0)
            footprint |= (distances**2).sum(axis=1) <= reach**2
    footprint = footprint.reshape(support.shape)
    within_map = bool(np.min(points - guard.origin) >= guard.radius and np.min(guard.bound - points) >= guard.radius)
    checks = {"connected_center_component_with_reserve": bool(labels[0] > 0 and (labels == labels[0]).all()),
              "all_segment_margins_pass": bool(min(net_clearance) >= guard.margin),
              "all_swept_cells_measured_floor": bool(within_map and (support[footprint] >= required_frames).all()
                                                    and not support_interpolated[footprint].any()),
              "all_swept_cells_observed_free": bool(within_map and (guard.state[footprint] == 0).all())}
    status = "PASS" if all(checks.values()) else "FAIL"
    result = {"status": status, "checks": checks, "map": "costmap.npz",
              "frozen_route_sha256": tum_map.digest(FIXED / "route.json"),
              "waypoints_xy_m": points.tolist(), "route_length_m": float(legs.sum()), "segments_m": legs.tolist(),
              "waypoint_component_labels": labels.tolist(), "turn_angles_deg": turns.tolist(),
              "turns_over_25_deg": int((abs(turns) > 25).sum()),
              "spatial_tiles_2m": len(np.unique(np.floor(points / 2), axis=0)),
              "start_goal_separation_m": float(np.linalg.norm(points[-1] - points[0])),
              "center_clearance_after_radius_lower_m": min(net_clearance), "segment_clearance_m": net_clearance,
              "minimum_margin_m": guard.margin, "radius_m": guard.radius,
              "swept_floor_cells": int(footprint.sum()), "minimum_swept_floor_frames": int(support[footprint].min()),
              "swept_unknown_cells": int((guard.state[footprint] == -1).sum()),
              "swept_occupied_cells": int((guard.state[footprint] == 1).sum()),
              "required_floor_frames": required_frames,
              "reference_traveled_m": frozen["reference_traveled_m"],
              "reference_traveled_relative_tolerance": frozen["reference_traveled_relative_tolerance"]}
    write(destination, result)
    if status != "PASS":
        raise ValueError(f"Frozen route fails regenerated map checks; see {destination}")
    return result


def run_navigation(run, raw, robot):
    from scripts.phase12.navigation_assets import build_package, fixed_robot

    started = perf_counter()
    run, raw, robot = (path.resolve(strict=True) for path in (run, raw, robot))
    survey, config, evidence = frozen_inputs(run, raw)
    robot = fixed_robot(robot)
    safety = read(FIXED / "route.json")
    out = run / "navigation"
    out.mkdir(exist_ok=False)
    write(out / "input_evidence.json", evidence)
    print(f"Building strict free-space map from {evidence['depth_frames_used']} native depth maps under {raw}", flush=True)
    tum_map.build(survey, MAP_CONFIG, out / "strict", raw=raw, safety={
        key: safety[key] for key in ("envelope_radius_m", "min_margin_m")
    })
    print("Certifying near-floor candidate columns at native resolution", flush=True)
    projective_map.build(survey, out / "strict", out / "map", raw=raw)
    route = route_record(out / "map", out / "route.json", safety)
    build_package(out, survey, config, route, robot, MODEL)
    write(out / "receipt.json", {
        "status": "PASS", "seconds": perf_counter() - started,
        "root_stage": "base/tum_patrol.usda", "package_receipt_sha256": tum_map.digest(out / "base/package_receipt.json"),
        "input_evidence_sha256": tum_map.digest(out / "input_evidence.json"),
        "map_summary_sha256": tum_map.digest(out / "map/map_summary.json"),
        "route_sha256": tum_map.digest(out / "route.json"),
        "usd_readback_sha256": tum_map.digest(out / "usd_readback.json"),
    })
    print(f"Navigation PASS: {out / 'base/tum_patrol.usda'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--robot", type=Path, default=Path(os.environ.get("TUM_ROBOT", DEFAULT_ROBOT)))
    args = parser.parse_args()
    run_navigation(args.run, args.raw, args.robot)
