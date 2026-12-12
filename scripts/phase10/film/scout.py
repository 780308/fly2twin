"""Choose and prerecord the Phase X camera schedule against the actual frozen route."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.phase10.film.geometry import MeasuredRoom, blend_camera, cad_parts, camera_k, visibility


def framing(first, second, tick, mode, start, end, focal, zoom, pan, tilt):
    if tick <= start and (mode != "cut" or tick < start):
        return first, focal
    if tick >= end:
        return second, focal
    u = (tick-start)/(end-start)
    pose = blend_camera(first, second, u)
    envelope = (4*u*(1-u))**3
    rotation = Rotation.from_euler("xy", [tilt*envelope, pan*envelope], degrees=True)
    pose[:3, :3] = pose[:3, :3] @ rotation.as_matrix()
    return pose, focal+zoom*envelope


def assess(room, cad, states, first, second, width, height, stride, mode, start, end, focal,
           zoom=0., pan=0., tilt=0.):
    @lru_cache(maxsize=2)
    def fixed(index):
        pose = (first, second)[index]
        K = camera_k(width, height, focal)
        return pose, K, room.view(pose, K, width, height)

    frames = []
    for row in states[::stride]:
        tick = row["tick"]
        if mode == "smooth" and start < tick < end:
            pose, lens = framing(first, second, tick, mode, start, end, focal, zoom, pan, tilt)
            K = camera_k(width, height, lens)
            view = room.view(pose, K, width, height)
        else:
            pose, K, view = fixed(int(tick >= end))
        try:
            row_result, _ = visibility(cad, view, row["links_xyzw"], pose, K, width, height)
        except ValueError as exc:
            return {"mode": mode, "start": start, "end": end, "focal": focal, "error": str(exc)}
        frames.append({"tick": tick, **row_result})
    boxes = [row["cad_visible_bbox_xyxy"] for row in frames]
    heights = [(box[3]-box[1]) if box else 0 for box in boxes]
    edge = [min(box[0], box[1], width-box[2], height-box[3]) if box else 0 for box in boxes]
    return {"mode": mode, "start": start, "end": end, "focal": focal, "zoom": zoom, "pan": pan,
            "tilt": tilt, "frames": len(frames), "cad_visible_height_min_px": min(heights),
            "cad_visible_height_p05_px": float(np.percentile(heights, 5)), "cad_edge_clearance_min_px": min(edge),
            "visibility_fraction_p05": float(np.percentile([row["cad_visible_fraction"] for row in frames], 5)),
            "visibility_fraction_min": min(row["cad_visible_fraction"] for row in frames),
            "zero_visibility_frames": sum(row["cad_visible_px"] == 0 for row in frames),
            "clipped_frames": sum(row["cad_clipped_px"] > 0 for row in frames),
            "cad_visible_px_min": min(row["cad_visible_px"] for row in frames),
            "lowest_support_frames": sorted(frames, key=lambda row: row["supported_screen_fraction"])[:3],
            "lowest_visibility_frames": sorted(frames, key=lambda row: row["cad_visible_fraction"])[:3],
            "support_fraction_min": min(row["supported_screen_fraction"] for row in frames),
            "support_fraction_mean": float(np.mean([row["supported_screen_fraction"] for row in frames]))}


def run(package, trajectory, mesh, layout, cad, out, pilot_plan=None, full_preflight=False):
    original = json.loads((package/"survey_film.json").read_text())["shots"]
    first, second = (np.asarray(s["pose_camera_to_world_optical"]) for s in original)
    states = [json.loads(line) for line in trajectory.open()]
    room, parts = MeasuredRoom(mesh, layout), cad_parts(cad)
    # Hold the surveyed horizontal FOV at the anchor cameras, with a 16:9 vertical crop.
    # The old pilot instead held the vertical FOV, adding uncovered peripheral rays.
    focal = float(original[0]["focal_mm_at_36mm_aperture"])
    candidates = []
    variants = [("smooth", 96, 720, .75*focal, 0., 0., 0.),
                ("smooth", 96, 720, focal, 0., 0., 0.),
                ("cut", 448, 448, 26., 0., 0., 0.)]
    variants += [("smooth", start, end, focal, zoom, pan, tilt)
                 for start, end, zoom, pan, tilt in ((220, 660, 14., 0., 0.), (220, 660, 14., -2., 2.),
                    (220, 660, 14., -4., 3.5), (220, 660, 18., -3., 1.5), (220, 660, 22., -3., 0.),
                    (180, 600, 14., -3., 2.), (180, 600, 18., -3., 2.), (160, 580, 18., -3., 2.),
                    (220, 610, 14., -3., 2.5), (240, 640, 14., -3., 2.5))]
    for variant in variants:
        result = assess(room, parts, states, first, second, 384, 216, 4, *variant)
        candidates.append(result)
        print({k:v for k,v in result.items() if not k.startswith("lowest")}, flush=True)
    passing = [row for row in candidates if row.get("visibility_fraction_min", 0) >= .92
               and not row["clipped_frames"] and row["support_fraction_mean"] >= .95
               and row["cad_visible_height_min_px"] >= 16]
    if not passing:
        raise ValueError("Measured camera schedule does not cover the live CAD and room")
    chosen = max(passing, key=lambda row:(row["mode"] == "smooth", row["support_fraction_min"],
                                           row["support_fraction_mean"], row["cad_visible_height_min_px"]))
    lenses = tuple(chosen[k] for k in ("mode", "start", "end", "focal", "zoom", "pan", "tilt"))
    plan = {"mode": chosen["mode"], "capture_resolution": [1920, 1080],
            "start_tick": chosen["start"], "end_tick": chosen["end"],
            "focal_mm_at_36mm_aperture": chosen["focal"],
            "camera_convention": "Metric Z-up optical c2w; native 16:9; horizontal surveyed FOV at smooth-shot anchors; equal horizontal/vertical pixel focal length.",
            "shots": [{"survey_frame": s["survey_frame"], "optical_c2w": s["pose_camera_to_world_optical"]} for s in original],
            "selected": chosen, "candidates": candidates, "scout_size_px": [384,216], "scout_stride_ticks": 4,
            "selection": "Keep zero CAD clipping, at least 92% visible CAD per frame, at least 80 px vehicle height scaled to 1080p, and at least 95% average supported non-CAD screen. Prefer a smooth shot and maximize its worst supported screen fraction."}
    if chosen["mode"] == "smooth":
        schedule = {tick: framing(first, second, tick, *lenses)
                    for tick in range(chosen["start"]+4, chosen["end"], 4)}
        plan["interpolated_optical_c2w_by_tick"] = {k:p.tolist() for k,(p,_) in schedule.items()}
        plan["interpolated_focal_by_tick"] = {k:f for k,(_,f) in schedule.items()}
    if pilot_plan:
        diagnosis = json.loads(pilot_plan.read_text())
        tick = int(diagnosis["selected"]["lowest_support_frames"][0]["tick"])
        plan["diagnostic_wide_view"] = {"tick": tick,
            "optical_c2w": diagnosis["interpolated_optical_c2w_by_tick"][str(tick)],
            "focal_mm_at_36mm_aperture": diagnosis["focal_mm_at_36mm_aperture"],
            "purpose": "Repeat the original pilot's least-supported wide view at its live solver tick."}
    if full_preflight:
        preflight = assess(room, parts, states, first, second, 1920, 1080, 4, *lenses)
        plan["full_resolution_cpu_preflight"] = preflight
        if preflight["clipped_frames"] or preflight["visibility_fraction_min"] < .92:
            raise ValueError(f"The selected camera did not pass the full native grid check: {preflight}")
    with out.open("x") as stream:
        json.dump(plan, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "trajectory", "mesh", "layout", "cad", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot-plan", type=Path)
    p.add_argument("--full-preflight", action="store_true")
    run(**vars(p.parse_args()))
