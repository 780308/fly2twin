"""Independently inspect solved contacts, native Hydra frames and movie alignment."""

from collections import Counter
import subprocess

import cv2
import numpy as np

from scripts.phase10.film.geometry import camera_from_hydra
from scripts.phase10.film.media import decode

from .check_model import csv_rows, json_lines, relative_file, require, verify_hash
from .runtime import REPO, read, sha

GATES = REPO / "study/phase9/2026-12-11/P0_tum_3dgs/configs/tum_motion_gates.json"
FIELDS = ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")
LINKS = {"Base", "LeftWheel", "RightWheel", "Support0"}
SIZE = (1920, 1080)


def swept_net_lower_bound(xy, map_file):
    with np.load(map_file, allow_pickle=False) as grid:
        state = grid["state_2d"]
        origin = grid["grid_origin_m"][:2]
        cell = float(grid["resolution_m"])
        radius = float(grid["envelope_radius_m"])
    blocked_centers = origin + (np.argwhere(state != 0) + .5) * cell
    upper = origin + np.asarray(state.shape) * cell
    distances = []
    for start in range(0, len(xy), 64):
        points = xy[start:start + 64]
        box_min, box_max = points.min(0) - .6, points.max(0) + .6
        centers = blocked_centers[((blocked_centers >= box_min) & (blocked_centers <= box_max)).all(axis=1)]
        border = np.minimum((points - origin).min(1), (upper - points).min(1))
        if len(centers):
            delta = np.maximum(np.abs(points[:, None] - centers[None, :]) - cell / 2, 0.)
            distances.extend(np.minimum(border, np.sqrt(np.square(delta).sum(-1)).min(1)))
        else:
            distances.extend(np.minimum(border, .5))
    distances = np.minimum(np.asarray(distances), .5)
    half_segment = np.linalg.norm(np.diff(xy, axis=0), axis=1) / 2
    return float((np.minimum(distances[:-1], distances[1:]) - half_segment - radius).min())


def load_motion(folder, package):
    gate = read(GATES)
    limits = gate["absolute"]
    physics_path = folder / "physics_validation.json"
    physics = read(physics_path)
    case_path = folder / "case_spec.json"
    case = read(case_path)
    assets = read(package / "package_receipt.json")["sha256"]
    require(physics["status"] == "PASS" and all(physics["criteria"].values())
            and physics["trajectory_rate_hz"] == gate["physics_rate_hz"] == 120
            and "CPU" in physics["engine"] and "PhysX" in physics["engine"]
            and "force drives" in physics["motion_source"] and physics["stage_assets_sha256"] == assets
            and case["assets"] == assets, f"PhysX did not solve the reopened package: {folder}")
    route = read(package / "route.json")
    waypoints = route["waypoints_xy_m"]
    require(physics["planned_waypoints_xy_m"] == case["case"]["waypoints_xy_m"] == waypoints,
            f"The solver did not use the fixed route: {folder}")
    metrics = physics["native_metrics"]
    poses_path = relative_file(folder, metrics["trajectory_file"])
    contact_path = relative_file(folder, metrics["contact_file"])
    links_path = relative_file(folder, physics["raw_rigid_link_poses_file"])
    events_path = relative_file(folder, physics["events_file"])
    trajectory_hash = verify_hash(poses_path, metrics["trajectory_sha256"])
    links_hash = verify_hash(links_path, physics["raw_rigid_link_poses_sha256"])
    if "contact_sha256" in metrics:
        verify_hash(contact_path, metrics["contact_sha256"])
    rows, contacts = csv_rows(poses_path), csv_rows(contact_path)
    events, links = read(events_path)["events"], json_lines(links_path)
    times = np.asarray([float(row["t_s"]) for row in rows])
    poses = np.asarray([[float(row[name]) for name in FIELDS] for row in rows])
    n = len(times)
    require(n > 2 and len(links) == n and np.isfinite(poses).all() and
            np.array_equal([int(row["tick"]) for row in rows], np.arange(n)) and
            np.allclose(times, np.arange(n) / 120, rtol=0, atol=1e-6), f"Incomplete 120 Hz solver ledger: {folder}")
    require(all(row["tick"] == i and row["t_s"] == times[i] and set(row["links_xyzw"]) == LINKS
                for i, row in enumerate(links)), f"Rigid links do not cover every solver tick: {folder}")
    link_poses = np.asarray([[row["links_xyzw"][name] for name in sorted(LINKS)] for row in links])
    require(np.isfinite(link_poses).all() and np.array_equal(link_poses[:, 0, :], poses),
            f"PhysX base pose does not match the trajectory: {folder}")
    xy = poses[:, :2]
    distance = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
    terminal_error = float(np.linalg.norm(xy[-1] - waypoints[-1]))
    terminal = [row for row in rows if float(row["t_s"]) >= times[-1] - .5]
    terminal_speed = max(float(row["speed_m_s"]) for row in terminal)
    terminal_yaw_rate = max(abs(float(row["wz_rad_s"])) for row in terminal)
    non_support_positive = sum(row["kind"] != "ground" and float(row["normal_impulse_N_s"]) > 0 for row in contacts)
    support = [row for row in rows if row["phase"] != "settle"]
    support_fraction = sum(float(row["floor_force_N"]) > .01 for row in support) / len(support)
    stopped = sum("guard" in row["event"] and "stop" in row["event"] for row in events)
    reached = [row["waypoint_xy_m"] for row in events if row["event"] == "waypoint_reached"]
    recorded_clearance = min(float(row["map_swept_clearance_m"]) for row in rows)
    computed_clearance = swept_net_lower_bound(xy, package / "costmap.npz")
    delta = abs(distance / route["reference_traveled_m"] - 1)
    drive = [row for row in rows if row["phase"] == "drive"]
    turns_moved = [row for row in drive
                   if max(abs(float(row[field])) for field in ("left_target_rad_s", "right_target_rad_s")) > .5]
    require(non_support_positive <= limits["positive_nonsupport_contact_rows_max"] and
            stopped <= limits["guard_stops_max"] and metrics["guard_stops_n"] == 0 and
            min(recorded_clearance, computed_clearance) >= limits["ground_swept_clearance_min_m"] and
            terminal_error <= limits["terminal_xy_error_max_m"] and terminal_speed <= limits["terminal_speed_max_m_s"] and
            terminal_yaw_rate <= limits["terminal_yaw_rate_max_rad_s"] and
            support_fraction >= limits["settled_support_fraction_min"] and reached == waypoints[1:] and
            events[-1]["event"] == "final_stop" and not events[-1]["termination"] and bool(turns_moved) and
            delta <= route["reference_traveled_relative_tolerance"] and abs(metrics["path_length_m"] - distance) < 1e-8,
            f"Fixed-route replay fails contact, stop, clearance, travel or wheel-drive gates: {folder}")
    return {
        "states": n, "solver_hz": 120, "duration_s": float(times[-1]), "distance_m": distance,
        "distance_relative_delta": delta, "clearance_m": computed_clearance,
        "recorded_clearance_m": recorded_clearance, "terminal_error_m": terminal_error,
        "terminal_peak_speed_m_s": terminal_speed, "terminal_peak_yaw_rate_rad_s": terminal_yaw_rate,
        "non_support_positive_contacts": non_support_positive, "guard_stops": stopped,
        "settled_support_fraction": support_fraction, "waypoints_reached": len(reached),
        "trajectory_sha256": trajectory_hash, "links_sha256": links_hash, "contacts_sha256": sha(contact_path),
        "physics_validation_sha256": sha(physics_path),
    }, rows, links


def decoded_samples(movie, ffmpeg, frames):
    indices = sorted({0, frames // 2, frames - 1})
    select = "+".join(f"eq(n\\,{i})" for i in indices)
    command = [str(ffmpeg), "-v", "error", "-i", str(movie), "-vf", f"select={select}",
               "-fps_mode", "passthrough", "-frames:v", str(len(indices)), "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-threads", "1", "-"]
    data = np.frombuffer(subprocess.check_output(command), dtype=np.uint8).reshape(-1, SIZE[1], SIZE[0], 3)
    require(len(data) == len(indices), f"Cannot retrieve required actual MP4 frames: {movie}")
    return dict(zip(indices, data, strict=True))


def model_camera(frame, plan):
    tick = frame["tick"]
    render = frame["render"]
    pose, K = camera_from_hydra(render["hydra_view_matrix"], render["hydra_projection_matrix"], *SIZE)
    shot = plan["shots"][int(tick >= plan["end_tick"])]
    target = plan.get("interpolated_optical_c2w_by_tick", {}).get(str(tick), shot["optical_c2w"])
    focal = plan.get("interpolated_focal_by_tick", {}).get(str(tick), plan["focal_mm_at_36mm_aperture"])
    require(np.isfinite(pose).all() and np.allclose(pose, target, atol=1e-7, rtol=0) and
            np.allclose(np.diag(K)[:2], focal * SIZE[0] / 36., atol=.001, rtol=0) and
            render["camera_prim"] == "/World/PhaseXFilm/Camera" and render["view_matrix_max_abs_delta"] <= 1e-8,
            f"Actual native Hydra camera differs from the frozen pose or focal length at tick {tick}")
    return pose, K


def check_take(run, arm, ffmpeg, ffprobe):
    variant, source = arm.split("_")
    package = run / variant / source
    folder = run / f"film_{arm}"
    audit = run / f"audit_{arm}/take_audit.json"
    media_dir = run / f"media_{arm}"
    media_receipt_path = media_dir / "media_receipt.json"
    media = read(media_receipt_path)
    capture_path = folder / "capture_receipt.json"
    capture = read(capture_path)
    audit_report = read(audit)
    motion, rows, links = load_motion(folder, package)
    require(audit_report["status"] == "PASS" and all(audit_report["tests"].values()) and
            audit_report["arm"] == capture["arm"] == media["arm"] == arm and
            capture["mode"] == "production" and capture["capture_resolution"] == list(SIZE) and
            capture["native_capture_fps"] == 30 and capture["frame_tick_stride"] == 4 and
            "Hydra RTX viewport LdrColor" in capture["renderer"] and
            motion["trajectory_sha256"] == capture["trajectory_sha256"] and
            motion["physics_validation_sha256"] == capture["physics_validation_sha256"],
            f"Missing verified production native capture: {arm}")
    expected_geometry = {"mesh": sha(run / "survey/registered_rgbd_tsdf.ply"),
                         "layout": sha(run / "layout/layout.npz")}
    require(all(audit_report["input_sha256"][key] == value for key, value in expected_geometry.items()),
            f"Native visibility audit used unrelated reconstruction evidence: {arm}")
    verify_hash(audit, media["audit_sha256"])
    verify_hash(capture_path, media["capture_receipt_sha256"])
    ledger = relative_file(folder, capture["frame_ledger_file"])
    ledger_hash = verify_hash(ledger, capture["frame_ledger_sha256"])
    frames = json_lines(ledger)
    ticks = list(range(0, len(rows), 4))
    require([frame["tick"] for frame in frames] == ticks and
            [frame["index"] for frame in frames] == list(range(len(ticks))) and
            capture["frame_count"] == audit_report["frames"] == len(ticks) and
            [capture["start_tick"], capture["end_tick"]] == [ticks[0], ticks[-1]],
            f"Production frames do not cover the complete solved timeline: {arm}")
    report_hash = sha(run / "cameras/camera_plan.json")
    film_cfg = read(folder / "film_config.json")
    require(film_cfg["camera_plan_sha256"] == report_hash and film_cfg["arm"] == arm
            and film_cfg["layout_sha256"] == expected_geometry["layout"], f"Capture used a different camera or layout: {arm}")
    camera_plan = film_cfg["camera_plan"]
    require(camera_plan == read(run / "cameras/camera_plan.json"), f"Capture camera content changed: {arm}")
    hydra_numbers, png_paths, configs = [], [], []
    for frame in frames:
        tick = frame["tick"]
        actual = rows[tick]
        render = frame["render"]
        require(frame["rigid_physx_xyzw"] == links[tick]["links_xyzw"]
                and frame["phase"] == actual["phase"] and
                all(float(actual[name]) == frame[name] for name in ("t_s", *FIELDS)),
                f"Native frame does not match the solver tick in {arm}: {tick}")
        model_camera(frame, camera_plan)
        hydra_numbers.append(render["hydra_frame_number"])
        png = relative_file(folder, render["file"])
        verify_hash(png, render["sha256"])
        png_paths.append(png)
        if "render_configuration" in render:
            configs.append(render["render_configuration"])
        require("historical_lighting_control" not in render and "route_lighting_control" not in render,
                f"Production lighting was altered at tick {tick}")
        if "hidden_room_control" in render:
            require(tick == 0 and render["room_control_phase"] == "before_solve",
                    "Room diagnostic altered production visibility during the solve")
            for key in ("hidden_room_control", "visible_room_control"):
                verify_hash(relative_file(folder, render[key]["file"]), render[key]["sha256"])
    require(np.all(np.diff(hydra_numbers) > 0) and len(configs) > 1 and
            all(cfg["viewport_resolution"] == list(SIZE) and cfg["resolution_scale"] == 1
                and cfg["settings"] == film_cfg["native_settings"] and cfg["lighting_rects"] == film_cfg["lighting_rects"]
                and cfg["lighting_preset"] == film_cfg["lighting_preset"] for cfg in configs) and
            frames[0]["phase"] == "settle" and frames[-1]["phase"] == "brake",
            f"Native resolution, fixed-render configuration, or start/stop coverage differs: {arm}")
    movie = media_dir / "native_clean.mp4"
    decoded = decode(movie, ffmpeg, ffprobe, ticks)
    require(decoded == media["native_clean"], f"Full replay differs from the recorded movie receipt: {arm}")
    samples = []
    for index, image in decoded_samples(movie, ffmpeg, len(frames)).items():
        png = cv2.cvtColor(cv2.imread(str(png_paths[index]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        require(png.shape == image.shape, f"Encoded frame size differs from the original native image: {arm}/{index}")
        mae = float(np.abs(image.astype(np.int16) - png.astype(np.int16)).mean())
        require(mae < 6, f"Encoded frame differs materially from its native tick source: {arm}/{index}")
        samples.append({"index": index, "tick": ticks[index], "mean_absolute_8bit_error": mae})
    result = {
        **motion, "native_frames": len(ticks), "ticks": [ticks[0], ticks[-1]], "fps": 30,
        "movie": str(movie.relative_to(run)), "movie_sha256": decoded["sha256"],
        "decoded_against_native_png": samples, "native_frame_ledger_sha256": ledger_hash,
        "camera_plan_sha256": report_hash, "capture_receipt_sha256": sha(capture_path),
        "take_audit_sha256": sha(audit), "media_receipt_sha256": sha(media_receipt_path),
        "native_visible_cad_fraction_p05": audit_report["distributions"]["cad_visible_fraction"]["p05"],
        "native_visible_cad_fraction_min": audit_report["distributions"]["cad_visible_fraction"]["min"],
        "shot_frames": dict(Counter(frame["render"]["shot"] for frame in frames)),
    }
    return result, frames


def match_takes(first, second):
    require(len(first) == len(second), "Matched native take lengths differ")
    for a, b in zip(first, second, strict=True):
        require(a["tick"] == b["tick"] and a["rigid_physx_xyzw"] == b["rigid_physx_xyzw"] and
                all(a["render"].get(key) == b["render"].get(key) for key in (
                    "hydra_view_matrix", "hydra_projection_matrix", "render_configuration")),
                f"Matched cameras, settings, or live solve differ at tick {a['tick']}")


def check_pair(run, frames, ffmpeg, ffprobe):
    movie = run / "pair/native_old_new.mp4"
    packet = read(run / "pair/media_receipt.json")
    actual = decode(movie, ffmpeg, ffprobe, [frame["tick"] for frame in frames])
    require(actual == packet["video"] and [packet["old_arm"], packet["new_arm"]] == ["C0_RGB", "C0_H2"],
            "Comparison movie does not match the new baseline sources and ticks")
    return {"file": str(movie.relative_to(run)), "sha256": actual["sha256"], "frames": actual["decoded_frames"],
            "same_solved_ticks_and_live_cameras": True}
