"""Verify the GPU capture ledger, actual CAD occlusion, and measured-surface coverage."""
import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.phase9.visual.compare_motion import compare
from scripts.phase9.visual.input_data import digest
from scripts.phase10.film.geometry import MeasuredRoom, cad_parts, camera_from_hydra, visibility


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(line) for line in path.open()]


def load_frame(path, record, size):
    actual = path/record["file"]
    if digest(actual) != record["sha256"]:
        raise ValueError(f"Native pixel file hash differs at {actual}")
    with Image.open(actual) as im:
        if im.size != size:
            raise ValueError(f"Native dimensions differ at {actual}")
        return np.asarray(im.convert("RGB"))


def key_for(frame):
    render = frame["render"]
    return json.dumps([frame["tick"], frame["rigid_physx_xyzw"],
                       render["hydra_projection_matrix"], render["hydra_view_matrix"]],
                      sort_keys=True, separators=(",", ":"))


def render_pair_identity(candidate, baseline):
    captures = jsonl(baseline/"native_frames.jsonl")
    if len(captures) != len(candidate):
        raise ValueError("Pair capture lengths differ")
    for a, b in zip(candidate, captures):
        if key_for(a) != key_for(b):
            raise ValueError(f"Pair differs in live transforms or native optics at tick {a['tick']}")
        if a["render"].get("render_configuration") != b["render"].get("render_configuration"):
            raise ValueError(f"Paired native render settings differ at tick {a['tick']}")


def static_environment_delta(previous, current, assigned, previous_box, box):
    """Measure stability on identical optical rays, away from both silhouettes."""
    mask = assigned[::4, ::4].copy()
    height, width = assigned.shape
    for left, top, right, bottom in (previous_box, box):
        mask[max(0, top-32)//4:(min(height, bottom+32)+3)//4,
             max(0, left-32)//4:(min(width, right+32)+3)//4] = False
    delta = np.abs(current[::4, ::4][mask].astype("i2") - previous[::4, ::4][mask])
    return {"sampled_px": int(mask.sum()), "mean_abs_rgb_delta_8bit": float(delta.mean()),
            "rgb_any_channel_changed12_fraction": float((delta.max(axis=1)>12).mean())}


def run(source, reference, mesh, layout, cad, gates, output, geometry_cache, matched):
    output.mkdir()
    cache = read(geometry_cache) if geometry_cache else None
    input_hashes = {name: digest(path) for name, path in (("mesh",mesh), ("layout",layout), ("cad",cad))}
    if cache and cache["geometry_inputs_sha256"] != input_hashes:
        raise ValueError("Geometry input digests differ from visibility cache")
    capture = read(source/"capture_receipt.json")
    config = read(source/"film_config.json")
    if config.get("layout_sha256", input_hashes["layout"]) != input_hashes["layout"]:
        raise ValueError("Stage package and visibility audit use different atlas assignments")
    physics = read(source/"physics_validation.json")
    ledger = source/capture["frame_ledger_file"]
    traj = source/capture["trajectory_file"]
    contacts = source/physics["native_metrics"]["contact_file"]
    size = tuple(capture["capture_resolution"])
    if size != (1920, 1080) or capture["native_capture_fps"] != 30 or capture["frame_tick_stride"] != 4:
        raise ValueError("Expected native 1080p at 30 frames per second")
    if physics["status"] != "PASS" or digest(traj) != capture["trajectory_sha256"] or digest(ledger) != capture["frame_ledger_sha256"]:
        raise ValueError("Native solver/capture chain failed")
    history = {path.name: digest(path) == digest(reference/path.name)
               for path in (traj, contacts, source/"rigid_link_poses.jsonl")}
    if not all(history.values()):
        raise ValueError(f"Native live physics differs from frozen reference: {history}")
    compare(reference, source, gates, output/"physics_reference_pair", arm=capture["arm"])
    with traj.open(newline="") as rows:
        states = list(csv.DictReader(rows))
    links = jsonl(source/"rigid_link_poses.jsonl")
    frames = jsonl(ledger)
    expected = list(range(0, len(states), 4))
    if capture["mode"] in ("pilot", "preview"):
        expected = expected[:150]
    if capture["frame_count"] != len(frames) or [f["tick"] for f in frames] != expected:
        raise ValueError("Capture does not have a native frame every four solved ticks")
    hydra = [f["render"]["hydra_frame_number"] for f in frames]
    if any(b <= a for a, b in zip(hydra, hydra[1:])):
        raise ValueError("Hydra frame IDs do not strictly increase")
    if matched:
        pair_config = [read(run/"film_config.json") for run in (source, matched)]
        for field in ("camera_plan_sha256", "native_settings", "lighting_preset", "lighting_rects"):
            if pair_config[0][field] != pair_config[1][field]:
                raise ValueError(f"Pair differs in common film configuration: {field}")
        render_pair_identity(frames, matched)
        compare(matched, source, gates, output/"physics_native_pair", arm=capture["arm"])
    room, parts = MeasuredRoom(mesh, layout), cad_parts(cad)

    @lru_cache(maxsize=4)
    def room_view(key):
        pose, K = map(np.asarray, json.loads(key))
        return room.view(pose, K, *size)

    all_details, controls, unique, temporal = [], [], set(), []
    marker_rows = []
    previous_pixels, previous_camera, previous_box = None, None, None
    for i, (tick, frame) in enumerate(zip(expected, frames)):
        render = frame["render"]
        pixels = load_frame(source, render, size)
        if frame["index"] != i or frame["rigid_physx_xyzw"] != links[tick]["links_xyzw"] or frame["phase"] != states[tick]["phase"]:
            raise ValueError(f"Capture manifest disagrees with live solve at {tick}")
        if any(float(states[tick][field]) != frame[field] for field in ("t_s","x_m","y_m","z_m","qx","qy","qz","qw")):
            raise ValueError(f"Pose alignment failed at {tick}")
        pose, K = camera_from_hydra(render["hydra_view_matrix"], render["hydra_projection_matrix"], *size)
        camera_key = json.dumps([pose.tolist(), K.tolist()])
        request_has_control = "hidden_robot_control" in render
        identity = key_for(frame)
        if cache:
            entry = cache["frames"][i]
            if entry["identity"] != identity:
                raise ValueError(f"CAD/coverage cache differs in the actual native camera/robot pose at tick {tick}")
            geometry = entry["values"]
        if not cache or request_has_control:
            computed, (box, cad_mask) = visibility(parts, room_view(camera_key), frame["rigid_physx_xyzw"], pose, K, *size)
            if cache and computed != geometry:
                raise ValueError(f"Control reassessment differs from coverage cache at tick {tick}")
            geometry = computed
        unique.add(render["sha256"])
        all_details.append({"identity": identity, "values": geometry})
        bounds = geometry["cad_visible_bbox_xyxy"]
        height = bounds[3]-bounds[1] if bounds else 0
        margin = min(bounds[0], bounds[1], size[0]-bounds[2], size[1]-bounds[3]) if bounds else 0
        marker_rows.append({"index": i, "tick": tick, "hydra_frame": render["hydra_frame_number"], "phase": frame["phase"],
                            "shot": render["shot"], "native_file": render["file"], "native_sha256": render["sha256"],
                            "rgb_std": float(np.std(pixels, dtype=np.float32)), "cad_visible_height_px": height,
                            "cad_edge_clearance_px": margin, **geometry})
        if camera_key == previous_camera and bounds and previous_box:
            _, _, support, assigned = room_view(camera_key)
            temporal.append({"first_tick": frames[i-1]["tick"], "last_tick": tick, "shot": render["shot"],
                             **static_environment_delta(previous_pixels, pixels, support & assigned, previous_box, bounds)})
        previous_pixels, previous_camera, previous_box = pixels, camera_key, bounds
        if request_has_control:
            l,t,r,b = box
            restored = load_frame(source, render["visible_robot_control"], size)
            hidden = load_frame(source, render["hidden_robot_control"], size)
            mask = cad_mask
            compare_restored = np.abs(restored[t:b,l:r].astype("i2")-hidden[t:b,l:r]).max(axis=2)
            compare_original = np.abs(pixels[t:b,l:r].astype("i2")-hidden[t:b,l:r]).max(axis=2)
            restore_delta = np.abs(restored[t:b,l:r].astype("i2")-pixels[t:b,l:r]).max(axis=2)
            luminance = pixels[t:b,l:r][mask] @ [.2126,.7152,.0722]
            receipt = {"tick": tick, "visible_cad_px": int(mask.sum()),
                       "source_cad_p10_p50_p90_luma_8bit": np.percentile(luminance, [10,50,90]).tolist(),
                       "in_silhouette_original_changed12_fraction": float((compare_original[mask]>12).mean()),
                       "in_silhouette_restored_changed12_fraction": float((compare_restored[mask]>12).mean()),
                       "restored_to_original_inside_cad_mae8": float(restore_delta[mask].mean()),
                       "robot_visible": render["file"], "robot_hidden": render["hidden_robot_control"]["file"],
                       "robot_restored": render["visible_robot_control"]["file"]}
            if "historical_lighting_control" in render:
                prior = load_frame(source, render["historical_lighting_control"], size)
                focused = load_frame(source, render["route_lighting_control"], size)
                old_luma = prior[t:b,l:r][mask] @ [.2126,.7152,.0722]
                new_luma = focused[t:b,l:r][mask] @ [.2126,.7152,.0722]
                outside = np.ones(pixels.shape[:2], dtype=bool)
                outside[t:b,l:r] = ~mask
                delta = np.abs(prior.astype("i2")-focused)
                receipt["lighting_control"] = {
                    "historical_cad_p10_p50_p90_luma_8bit": np.percentile(old_luma, [10,50,90]).tolist(),
                    "route_cad_p10_p50_p90_luma_8bit": np.percentile(new_luma, [10,50,90]).tolist(),
                    "outside_cad_changed12_fraction": float((delta.max(axis=2)[outside]>12).mean()),
                    "historical": render["historical_lighting_control"]["file"],
                    "route": render["route_lighting_control"]["file"],
                }
            if "hidden_room_control" in render:
                blank = load_frame(source, render["hidden_room_control"], size)
                surface = load_frame(source, render["visible_room_control"], size)
                room_delta = np.abs(blank.astype("i2")-surface).max(axis=2)
                receipt.update(room_hidden=render["hidden_room_control"]["file"],
                               room_restored=render["visible_room_control"]["file"],
                               room_changed12_fraction=float((room_delta>12).mean()))
            if "diagnostic_wide_control" in render:
                diagnostic = render["diagnostic_wide_control"]
                load_frame(source, diagnostic, size)
                wide_pose, wide_k = camera_from_hydra(diagnostic["hydra_view_matrix"],
                                                      diagnostic["hydra_projection_matrix"], *size)
                wide_view = room_view(json.dumps([wide_pose.tolist(), wide_k.tolist()]))
                wide_stats, _ = visibility(parts, wide_view, frame["rigid_physx_xyzw"], wide_pose, wide_k, *size)
                receipt["wide_diagnostic"] = {"wide_file": diagnostic["file"], "presentation_file": render["file"],
                                               "wide_supported_screen_fraction": wide_stats["supported_screen_fraction"],
                                               "presentation_supported_screen_fraction": geometry["supported_screen_fraction"]}
            controls.append(receipt)
        if i % 90 == 0:
            print(f"Audited {capture['arm']} frame {i+1}/{len(frames)}, tick {tick}, supported screen {geometry['supported_screen_fraction']:.3f}", flush=True)
    with (output/"frame_visibility.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=marker_rows[0])
        writer.writeheader()
        writer.writerows(marker_rows)
    if temporal:
        with (output/"static_environment_temporal.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=temporal[0])
            writer.writeheader()
            writer.writerows(temporal)
    if not cache:
        (output/"geometry_cache.json").write_text(json.dumps({"geometry_inputs_sha256": input_hashes, "frames": all_details},
                                                              separators=(",", ":"))+"\n")
    distributions = {key: dict(zip(("min", "p05", "p50", "p95", "max"),
                                   np.percentile([r[key] for r in marker_rows], [0,5,50,95,100]).tolist()))
                     for key in ("cad_visible_px", "cad_visible_fraction", "cad_clipped_px", "cad_visible_height_px",
                                 "cad_edge_clearance_px",
                                 "supported_screen_fraction", "supported_screen_with_robot_fraction",
                                 "atlas_screen_fraction", "rgb_std")}
    support_total = sum(r["supported_px"] for r in marker_rows)
    assigned_total = sum(r["atlas_assigned_px"] for r in marker_rows)
    environment_total = sum(r["environment_px"] for r in marker_rows)
    support_ratio = assigned_total / support_total
    min_assigned_ratio = min(r["atlas_assigned_px"]/r["supported_px"] for r in marker_rows)
    tests = dict(decoded_native_images=len(marker_rows) == len(expected),
                 valid_native_pixels=distributions["rgb_std"]["min"] > 8,
                 unique_image_hashes=len(unique) >= len(marker_rows)//2,
                 cad_visibility_p05=distributions["cad_visible_fraction"]["p05"] >= .80,
                 cad_visibility_minimum=distributions["cad_visible_fraction"]["min"] >= .50,
                 atlas_assigned_supported_env_fraction=support_ratio >= .95,
                 robot_native_visibility_controls=bool(controls) and
                     all(r["in_silhouette_original_changed12_fraction"] > .15 and
                         r["in_silhouette_restored_changed12_fraction"] > .15 for r in controls),
                 room_native_visibility_control=any(r.get("room_changed12_fraction",0) > .15 for r in controls))
    if config["camera_plan"].get("full_resolution_cpu_preflight"):
        tests.update(cad_never_clipped=distributions["cad_clipped_px"]["max"] == 0,
                     cad_height_at_least_80px=distributions["cad_visible_height_px"]["min"] >= 80,
                     original_diagnostic_camera=any("wide_diagnostic" in r for r in controls))
    path = physics["native_metrics"]["path_length_m"]
    result = {"status": "PASS" if all(tests.values()) else "FAIL", "arm": capture["arm"],
              "source": str(source.resolve()), "frames": len(marker_rows), "first_tick": expected[0], "last_tick": expected[-1],
              "original_rigid_contact_trajectory_hash_matches": history, "path_length_m": path,
              "paired_native_optics_and_solve_exact": bool(matched), "tests": tests, "distributions": distributions,
              "cad_clipped_frames": sum(r["cad_clipped_px"] > 0 for r in marker_rows),
              "coverage_totals": {"environment_px": environment_total, "supported_px": support_total,
                                  "atlas_assigned_px": assigned_total,
                                  "assigned_over_supported_fraction": support_ratio,
                                  "minimum_per_frame_assigned_over_supported_fraction": min_assigned_ratio,
                                  "supported_over_non_cad_output_fraction": support_total/environment_total},
              "controls": controls, "unique_image_hashes": len(unique), "input_sha256": input_hashes,
              "geometry_method": "First ray hit of each 1920x1080 pixel through actual Hydra matrices. Room uses the measured TSDF faces in atlas order. Burger uses rigid-link CAD and world solver poses. Support sphere tessellated at resolution 16.",
              "coverage_denominator": "Every non-CAD output pixel. Out-of-survey and unhit pixels remain in the denominator. Assigned and all training-supported face counts are recorded separately.",
              "visibility_denominator": "Rendered CAD-only silhouette on the full camera pixel grid expanded to its projected bounds. Reported separately for cropping and measured environment depth occlusion."}
    if temporal:
        result["static_environment_temporal"] = {
            "paired_adjacent_frames": len(temporal), "sampled_pixels_total": sum(r["sampled_px"] for r in temporal),
            "mean_pair_mae_rgb_8bit": float(np.mean([r["mean_abs_rgb_delta_8bit"] for r in temporal])),
            "p95_pair_mae_rgb_8bit": float(np.percentile([r["mean_abs_rgb_delta_8bit"] for r in temporal], 95)),
            "worst": max(temporal, key=lambda row: row["mean_abs_rgb_delta_8bit"]),
            "mask": "Adjacent identical Hydra cameras. A 4x4 native-pixel grid sampled on training-supported atlas faces, excluding both CAD bounds and a 32-pixel guard. Moving camera pairs excluded."}
    (output/"take_audit.json").write_text(json.dumps(result, indent=2)+"\n")
    if result["status"] != "PASS":
        raise ValueError(f"Native pixel validation failed: {tests}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "reference", "mesh", "layout", "cad", "gates", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--geometry-cache", type=Path)
    p.add_argument("--matched", type=Path)
    run(**vars(p.parse_args()))
