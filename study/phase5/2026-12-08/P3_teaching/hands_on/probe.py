"""Read-only CPU calculations for the Phase V lessons, using the standard library."""
import argparse
import csv
import json
import math
import statistics
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
STUDY = ROOT / "study"
PHASE2 = STUDY / "phase2/2026-12-01"
PHASE3 = STUDY / "phase3/2026-12-05"
PHASE4 = STUDY / "phase4/2026-12-08"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def frames(bin_index):
    path = PHASE3 / "Windsor_selection/candidate_manifest.csv"
    fields = ("frame_id", "pts", "time_base", "sharpness", "selected_A",
              "selected_B", "feature_count", "failure_labels")
    rows = [{key: row[key] for key in fields} for row in read_csv(path)
            if int(row["pts_bin"]) == bin_index]
    if not rows:
        raise ValueError(f"No recorded bin {bin_index}")
    source = read_json(PHASE2 / "M7_raw_video/source_manifest.json")
    start_pts = source["ffprobe"]["streams"][0]["start_pts"]
    for row in rows:
        row["display_time_s"] = float((int(row["pts"]) - start_pts) * Fraction(row["time_base"]))
    return rows


def cameras():
    data = read_json(PHASE3 / "Windsor_selection/camera_gate.json")
    result = {"gate": data["decision"], "checks": data["checks"]}
    for arm in ("A", "B"):
        row = data[arm]
        result[arm] = {
            "registered": row["registered_frames"],
            "expected": row["expected_frames"],
            "observations": row["observation_reprojection_px"]["n"],
            "reprojection_mean_px": row["observation_reprojection_px"]["mean"],
            "adjacent_edge_metrics": {
                "all": {key: row["edge_groups"]["all"][key]
                        for key in ("edges", "shared_sparse_tracks", "low_parallax_or_failure_edges")}
            },
        }
    return result


def windows(schedule, first, second):
    path = PHASE2 / "M3_depth_scale"
    rows = [row for row in read_csv(path / "windows.csv")
            if row["schedule"] == schedule and row["window"] in (first, second)]
    edges = [row for row in read_csv(path / "shared_edges.csv")
             if row["schedule"] == schedule and row["a"] == first and row["b"] == second]
    if not edges:
        raise ValueError("Choose an ordered adjacent pair from shared_edges.csv")
    return {
        "windows": [{key: row[key] for key in ("arm", "window", "scale", "trajectory_scale",
                                              "trajectory_extent_m")}
                    for row in rows],
        "edges": edges,
    }


def pixel(threshold):
    trace = read_json(PHASE4 / "teaching/pixel_trace.json")
    u, v = trace["pixel_uv"]
    K = trace["K"]
    ray = [(u - K[0][2]) / K[0][0], (v - K[1][2]) / K[1][1], 1.0]
    z = trace["window_raw_z"] * trace["window_scale"]
    point = [value * z for value in ray]
    world = [sum(a * b for a, b in zip(row[:3], point)) + row[3]
             for row in trace["c2w"][:3]]
    checks = []
    for row in trace["neighbors"]:
        z_j, d_j = row["projected_z"], row["observed_z"]
        residual = abs(math.log(max(d_j, 1e-6) / max(z_j, 1e-6))) if d_j is not None else None
        checks.append({"frame": row["frame"], "abs_log_ratio": residual,
                       "supports": residual is not None and residual < threshold})
    cell = [math.floor((value - origin) / trace["voxel_width"])
            for value, origin in zip(world, trace["origin"])]
    return {
        "frame": trace["frame"],
        "ray_z1": ray,
        "camera_z_sfm_unit": z,
        "camera_ray_length_sfm_unit": math.hypot(*point),
        "camera_point": point,
        "world_point": world,
        "fixed_neighbor_checks": checks,
        "support_count": sum(row["supports"] for row in checks),
        "in_image_count": sum(row["abs_log_ratio"] is not None for row in checks),
        "abs_log_ratio_gate": threshold,
        "cell_against_frozen_origin_and_width": cell,
        "recorded_cell_contributors": len(trace["contributors"]),
        "recorded_cloud_row": trace["cloud_row"],
        "recorded_gaussian_seed_row": trace["gaussian_seed_row"],
    }


def coverage():
    rows = read_csv(PHASE4 / "S_s20/point_projection.csv")
    result = []
    for group in ("early", "late"):
        part = [row for row in rows if row["group"] == group]
        observed = sum(int(row["observed_pixels"]) for row in part)
        result.append({
            "group": group,
            "views": len(part),
            "observed_pixels": observed,
            "hit_fraction": {
                model: sum(int(row[f"{model}_hit_pixels"]) for row in part) / observed
                for model in ("S55", "S80")
            },
        })
    return result


def scores(seed):
    rows = read_csv(PHASE2 / "M4_gaussian/per-view.csv")
    result = {}
    for arm in ("G0", "G1"):
        views = [row for row in rows if row["run"] == f"{arm}-seed{seed}"]
        least = min(views, key=lambda row: float(row["psnr"]))
        hits = sum(int(row["hits_5cm"]) for row in views)
        reference = sum(int(row["laser_pixels"]) for row in views)
        result[arm] = {
            "views": len(views),
            "means": {key: statistics.mean(float(row[key]) for row in views)
                      for key in ("psnr", "ssim", "lpips_alex")},
            "worst_psnr_frame": int(least["frame_id"]),
            "worst_psnr_db": float(least["psnr"]),
            "laser_hits_5cm": hits,
            "laser_reference_pixels": reference,
            "laser_hit_5cm_fraction": hits / reference,
        }
    return result


def segment_cells(start, end):
    if start[0] != end[0] and start[1] != end[1]:
        raise ValueError("Use axis-aligned segments between the specified waypoints")
    count = abs(end[0] - start[0]) + abs(end[1] - start[1])
    if count == 0:
        return [start]
    dx, dy = (end[0] - start[0]) // count, (end[1] - start[1]) // count
    return [(start[0] + i * dx, start[1] + i * dy) for i in range(count + 1)]


def patrol(route_name, radius, margin, block, via):
    data = read_json(Path(__file__).with_name("patrol_grid.json"))
    grid = [list(row) for row in data["grid"]]
    route = via if route_name == "custom" else [tuple(vertex) for vertex in data["routes"][route_name]]
    if not route or len(route) < 2:
        raise ValueError("Custom routes need at least two waypoints after --via")
    if any(not (0 <= x < len(grid[0]) and 0 <= y < len(grid)) for x, y in route):
        raise ValueError("Use in-bounds waypoints")
    step = data["resolution_m"]
    if block is not None:
        x, y = block
        if not (0 <= y < len(grid) and 0 <= x < len(grid[0]) and grid[y][x] == "."):
            raise ValueError("Insert the teaching obstacle in an in-bounds free cell")
        grid[y][x] = "#"
    forbidden = [(x, y) for y, row in enumerate(grid) for x, value in enumerate(row) if value != "."]
    cells = [route[0]]
    for start, end in zip(route, route[1:]):
        cells.extend(segment_cells(start, end)[1:])
    clearance = [min(math.dist(cell, blocked) * step for blocked in forbidden) for cell in cells]
    required = radius + margin + step / math.sqrt(2)
    rejected = [
        {"cell": cell, "state": grid[cell[1]][cell[0]], "nearest_blocked_center_m": distance}
        for cell, distance in zip(cells, clearance)
        if grid[cell[1]][cell[0]] != "." or distance <= required
    ]
    return {
        "route": route_name,
        "grid": ["".join(row) for row in grid],
        "traversed_cells": len(cells),
        "unique_waypoints": len(set(route)),
        "route_closed": route[0] == route[-1],
        "goal_state": grid[route[-1][1]][route[-1][0]],
        "route_length_m": (len(cells) - 1) * step,
        "minimum_blocked_center_distance_m": min(clearance),
        "required_blocked_center_distance_m": required,
        "rejected_cells": rejected,
        "map_route_valid": not rejected,
    }


def coordinate(value):
    try:
        x, y = (int(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected x,y with integer coordinates") from error
    return x, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    frames_args = commands.add_parser("frames")
    frames_args.add_argument("--bin", type=int, default=1)
    commands.add_parser("cameras")
    windows_args = commands.add_parser("windows")
    windows_args.add_argument("--schedule", choices=("W1", "W2", "W3"), default="W1")
    windows_args.add_argument("--first", default="K000")
    windows_args.add_argument("--second", default="K001")
    pixel_args = commands.add_parser("pixel")
    pixel_args.add_argument("--threshold", type=float, default=0.03)
    commands.add_parser("coverage")
    scores_args = commands.add_parser("scores")
    scores_args.add_argument("--seed", type=int, choices=(42, 43), default=42)
    patrol_args = commands.add_parser("patrol")
    patrol_args.add_argument("route", choices=("direct", "upper", "unknown", "occupied", "loop", "custom"))
    patrol_args.add_argument("--radius", type=float, default=0.16)
    patrol_args.add_argument("--margin", type=float, default=0.05)
    patrol_args.add_argument("--block", type=coordinate)
    patrol_args.add_argument("--via", type=coordinate, nargs="+")
    args = parser.parse_args()
    try:
        if args.command == "frames":
            result = frames(args.bin)
        elif args.command == "cameras":
            result = cameras()
        elif args.command == "windows":
            result = windows(args.schedule, args.first, args.second)
        elif args.command == "pixel":
            if not math.isfinite(args.threshold) or args.threshold < 0:
                raise ValueError("Threshold must be finite and nonnegative")
            result = pixel(args.threshold)
        elif args.command == "coverage":
            result = coverage()
        elif args.command == "scores":
            result = scores(args.seed)
        else:
            if args.via is not None and args.route != "custom":
                raise ValueError("--via is only used with custom routes")
            if any(not math.isfinite(value) or value < 0 for value in (args.radius, args.margin)):
                raise ValueError("Radius and margin must be finite and nonnegative")
            result = patrol(args.route, args.radius, args.margin, args.block, args.via)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
