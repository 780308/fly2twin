"""Check patrol gates and media-to-telemetry provenance from raw artifacts."""

import argparse
from collections import Counter
import csv
from fractions import Fraction
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from .recompute_views import sha256


POSE_KEYS = ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")
LINKS = {"Base", "LeftWheel", "RightWheel", "Support0"}
PHYSICS_ASSETS = ("route.json", "costmap.npz", "measured_collision.usdc", "burger_dynamics.usda",
                  "dynamic_scene.usdc", "model.json", "replay.json")


def load_json(path):
    return json.loads(path.read_text())


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def floats(row, keys):
    return [float(row[key]) for key in keys]


def motion(run, assets, gate):
    from scripts.phase9.engineering.verify_pair import cfg, exact_clearance

    trajectory = run / "trajectory_tum_patrol.csv"
    contacts = run / "contacts_tum_patrol.csv"
    eventfile = run / "events.json"
    linksfile = run / "rigid_link_poses.jsonl"
    physics = load_json(run / "physics_validation.json")
    route = np.asarray(load_json(assets / "route.json")["waypoints_xy_m"])
    rows, contact_rows = read_csv(trajectory), read_csv(contacts)
    events = load_json(eventfile)["events"]
    links = load_jsonl(linksfile)
    if len(rows) != len(links):
        raise ValueError("Rigid-link count disagrees with trajectory")
    asset_hashes = {name: sha256(assets / name) for name in PHYSICS_ASSETS}
    for name, digest in asset_hashes.items():
        if digest != physics["stage_assets_sha256"][name]:
            raise ValueError(f"Solver receipt does not identify current asset: {name}")
    if not np.array_equal(route, physics["planned_waypoints_xy_m"]):
        raise ValueError("Goal coordinates differ from the run asset")
    poses = np.array([floats(row, POSE_KEYS) for row in rows])
    support_samples = [row for row in rows if row["phase"] != "settle"]
    moving_wheel_samples = [
        row for row in support_samples
        if max(abs(a) for a in floats(row, ("left_target_rad_s", "right_target_rad_s"))) > .5
    ]
    slip = np.abs([floats(row, ("left_slip_ratio", "right_slip_ratio")) for row in moving_wheel_samples])
    times = np.array([float(row["t_s"]) for row in rows])
    terminal = [row for row in rows if float(row["t_s"]) >= times[-1] - .5]
    xy = poses[:, :2]
    track_errors = np.asarray([float(row["tracking_error_m"]) for row in rows if row["tracking_error_m"]])
    achieved = [event for event in events if event["event"] == "waypoint_reached"]
    positive_non_floor = [row for row in contact_rows
                          if row["kind"] != "ground" and float(row["normal_impulse_N_s"]) > 0]
    initial_start = run / "start_utc.txt"
    initial_end = run / "end_utc.txt"
    summary = dict(
        run=str(run), assets=str(assets), engine=physics["engine"], validation_status=physics["status"],
        process_start_utc=initial_start.read_text().strip(), process_end_utc=initial_end.read_text().strip(),
        reported_motion_source=physics["motion_source"], states=len(rows), steps=len(rows)-1,
        physics_asset_hashes=asset_hashes, controller=physics["effective_controller"], elapsed_s=float(times[-1]),
        contiguous_ticks=np.array_equal([int(row["tick"]) for row in rows], np.arange(len(rows))),
        rate_max_time_error_s=float(np.abs(times - np.arange(len(rows)) / gate["physics_rate_hz"]).max()),
        distance_m=float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
        min_logged_clearance_m=min(float(row["map_swept_clearance_m"]) for row in rows),
        min_exact_clearance_m=float(exact_clearance(xy, *cfg(assets / "costmap.npz")).min()),
        terminal_error_m=float(np.linalg.norm(xy[-1] - route[-1])),
        terminal_speed_m_s=max(float(row["speed_m_s"]) for row in terminal),
        terminal_yaw_rate_rad_s=max(abs(float(row["wz_rad_s"])) for row in terminal),
        completed_waypoints=len(achieved), planned_waypoints=len(route)-1,
        all_waypoint_coordinates_match=np.array_equal([event["waypoint_xy_m"] for event in achieved], route[1:]),
        non_floor_positive_rows=len(positive_non_floor), contact_kind_counts=dict(Counter(r["kind"] for r in contact_rows)),
        guard_stops=sum("guard" in event["event"] and "stop" in event["event"] for event in events),
        final_stop=events[-1]["event"] == "final_stop" and not events[-1]["termination"],
        settled_support_samples=sum(float(row["floor_force_N"]) > .01 for row in support_samples),
        after_settle_samples=len(support_samples),
        tracking_rmse_m=float(np.sqrt(np.mean(np.square(track_errors)))),
        slip_abs_p95=float(np.percentile(slip, 95)), slip_wheel_samples=int(slip.size),
        log_hashes={path.name: sha256(path) for path in (trajectory, contacts, eventfile, linksfile)},
    )
    summary["pose_ledger_checks"] = {
        "links_complete_per_tick": all(set(row["links_xyzw"]) == LINKS for row in links),
        "ticks_and_times_match": all(row["tick"] == i and row["t_s"] == times[i] for i, row in enumerate(links)),
        "base_pose_max_delta": float(np.abs(poses - [row["links_xyzw"]["Base"] for row in links]).max()),
    }
    absolute = gate["absolute"]
    summary["gates"] = dict(
        status=summary["validation_status"] == "PASS",
        physics_tick_rate=summary["contiguous_ticks"] and summary["rate_max_time_error_s"] <= 1e-6,
        positive_contacts=summary["non_floor_positive_rows"] <= absolute["positive_nonsupport_contact_rows_max"],
        guard_stops=summary["guard_stops"] <= absolute["guard_stops_max"],
        clearance=min(summary["min_logged_clearance_m"], summary["min_exact_clearance_m"])
        >= absolute["ground_swept_clearance_min_m"],
        endpoint=summary["terminal_error_m"] <= absolute["terminal_xy_error_max_m"],
        terminal=summary["final_stop"] and summary["terminal_speed_m_s"] <= absolute["terminal_speed_max_m_s"]
        and summary["terminal_yaw_rate_rad_s"] <= absolute["terminal_yaw_rate_max_rad_s"],
        support=summary["settled_support_samples"] / summary["after_settle_samples"]
        >= absolute["settled_support_fraction_min"],
        waypoints=summary["all_waypoint_coordinates_match"],
    )
    return summary, links


def video(path, ffprobe, ffmpeg):
    probe = json.loads(subprocess.check_output([
        str(ffprobe), "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_streams", "-show_format",
        "-show_entries", "frame=best_effort_timestamp_time:stream=codec_name,width,height,avg_frame_rate:format=duration",
        "-of", "json", str(path),
    ]))
    stream = probe["streams"][0]
    pts = np.array([float(frame["best_effort_timestamp_time"]) for frame in probe["frames"]])
    fps = float(Fraction(stream["avg_frame_rate"]))
    subprocess.run([str(ffmpeg), "-v", "error", "-xerror", "-i", str(path),
                    "-map", "0:v:0", "-threads", "1", "-f", "null", "-"], check=True)
    return dict(media_path=str(path), sha256=sha256(path), width=stream["width"], height=stream["height"],
                codec=stream["codec_name"], fps=fps, decoded_frames=len(pts),
                elapsed_s=float(probe["format"]["duration"]),
                max_pts_error_s=float(np.abs(pts - np.arange(len(pts)) / fps).max()))


def native(run, link_rows, mp4, ffprobe, ffmpeg, rate):
    ledger = load_jsonl(run / "native_frames.jsonl")
    replay = video(mp4, ffprobe, ffmpeg)
    ticks = np.asarray([row["tick"] for row in ledger])
    if len(ticks) != replay["decoded_frames"] or ticks.min() < 0 or ticks.max() >= len(link_rows):
        raise ValueError("Movie frames disagree with the solver timestamp coverage")
    render_tallies = Counter(row["render"]["sha256"] for row in ledger)
    max_pose_error = max(float(np.abs(np.asarray(row["rigid_physx_xyzw"][name]) -
                                    link_rows[tick]["links_xyzw"][name]).max())
                         for row, tick in zip(ledger, ticks, strict=True) for name in LINKS)
    max_usd_translation_error_m = max(float(np.linalg.norm(np.asarray(row["rigid_physx_xyzw"][name][:3]) -
                                                          row["rigid_live_usd_xyzw"][name][:3]))
                                      for row in ledger for name in LINKS)
    png_checks = [sha256(run / row["render"]["file"]) == row["render"]["sha256"] for row in ledger]
    index_steps = np.diff([row["render"]["hydra_frame_number"] for row in ledger])
    center_rays = [row["render"].get("room_mesh_hits_before_robot_center_m") for row in ledger]
    sampled_configurations = [
        dict(tick=row["tick"], **row["render"]["render_configuration"])
        for row in ledger if "render_configuration" in row["render"]
    ]
    for state in sampled_configurations:
        video_size = [replay["width"], replay["height"]]
        captured_size = state.get("texture_resolution", state.get("output_buffer_resolution_verified_by_capture"))
        if (state["viewport_resolution"] != video_size or captured_size != video_size
                or state["resolution_scale"] != 1
                or state.get("usd_product_resolution") not in (None, video_size)):
            raise ValueError(f"Native resolution configuration differs at tick {state['tick']}")
    sampled = []
    for idx in sorted({0, len(ledger)//4, len(ledger)//2, 3*len(ledger)//4, len(ledger)-1}):
        args = [str(ffmpeg), "-v", "error", "-i", str(mp4), "-vf", f"select=eq(n\\,{idx})",
                "-frames:v", "1", "-c:v", "png", "-threads", "1", "-f", "image2pipe", "-"]
        decoded = cv2.imdecode(np.frombuffer(subprocess.check_output(args), dtype=np.uint8), cv2.IMREAD_COLOR)
        raw = cv2.imread(str(run / ledger[idx]["render"]["file"]), cv2.IMREAD_COLOR)
        if raw.shape != decoded.shape:
            raise ValueError("Encoded frame differs in size from source PNG")
        residual = decoded.astype(np.float32) - raw
        sampled.append(dict(frame=idx, tick=int(ticks[idx]), rgb_abs_mae=float(np.abs(residual).mean())))
    return replay | dict(
        audited_against="live native frame PNGs, capture ledger, and solver rigid-link readback",
        exact_link_pose_max_delta=max_pose_error, physx_vs_live_usd_translation_max_m=max_usd_translation_error_m,
        ticks=[int(ticks[0]), int(ticks[-1])], tick_stride_unique=np.unique(np.diff(ticks)).tolist(),
        expected_ticks_per_frame=rate/replay["fps"], png_hashes_valid=sum(png_checks),
        hydra_numbers_strictly_increasing=bool((index_steps > 0).all()),
        distinct_png_hashes=len(render_tallies), sampled_mp4_vs_png=sampled,
        shot_frames=dict(Counter(row["render"]["shot"] for row in ledger)),
        robot_center_occluded_frames=sum(map(bool, center_rays)) if all(ray is not None for ray in center_rays) else None,
        native_render_configuration_samples=sampled_configurations,
    )


def main(args):
    gate = load_json(args.gates)
    result, links = motion(args.run, args.assets, gate)
    if args.mp4:
        result["native_media"] = native(args.run, links, args.mp4, args.ffprobe, args.ffmpeg, gate["physics_rate_hz"])
    if args.compare:
        before = load_json(args.compare)
        limits = gate["relative_t2_against_t0"]
        checks = dict(
            same_controllers=before["controller"] == result["controller"],
            same_physics_assets=before["physics_asset_hashes"] == result["physics_asset_hashes"],
            distinct_solver_launch_records=before["process_start_utc"] != result["process_start_utc"],
            same_solver_log_bytes=before["log_hashes"] == result["log_hashes"],
            tracking_rmse_increase_m=result["tracking_rmse_m"]-before["tracking_rmse_m"],
            terminal_error_increase_m=result["terminal_error_m"]-before["terminal_error_m"],
            path_length_relative_delta=abs(result["distance_m"] / before["distance_m"] - 1),
            wheel_slip_p95_increase=result["slip_abs_p95"]-before["slip_abs_p95"],
        )
        metric_names = {
            "tracking_rmse_increase_max_m": "tracking_rmse_increase_m",
            "terminal_error_increase_max_m": "terminal_error_increase_m",
            "path_length_relative_delta_max": "path_length_relative_delta",
            "wheel_slip_p95_increase_max": "wheel_slip_p95_increase",
        }
        checks["pair_tolerances_pass"] = all(checks[metric_names[name]] <= value for name, value in limits.items())
        result["pair"] = checks
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "assets", "gates", "output"):
        parser.add_argument(name, type=Path)
    for name in ("compare", "mp4", "ffprobe", "ffmpeg"):
        parser.add_argument("--" + name, type=Path)
    parsed = parser.parse_args()
    if parsed.mp4 and (not parsed.ffprobe or not parsed.ffmpeg):
        parser.error("--mp4 requires --ffprobe and --ffmpeg")
    main(parsed)
