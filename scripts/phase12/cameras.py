"""Recover the frozen optical shots and run a full-grid visibility check before filming."""
import json
import os
from pathlib import Path

from scripts.phase9.visual.compare_motion import case_result
from scripts.phase10.film.scout import assess, cad_parts, framing, MeasuredRoom
from .model_survey import open_surveys
from .runtime import HERE, REPO, read, sha, write

GATES = REPO / "study/phase9/2026-12-11/P0_tum_3dgs/configs/tum_motion_gates.json"
DIAGNOSTICS = REPO / "scripts/phase10/audit/diagnostics.json"
FIXED = HERE / "fixed/cameras.json"


def development(surveys, fixed):
    protocol = read(DIAGNOSTICS)
    frames = []
    for split, frozen in fixed["views"].items():
        data = surveys["extra" if split == "extra" else "legacy"]
        ids = data.train if split == "train" else data.holdout
        by_time = sorted(map(int, ids), key=lambda i: float(data.rows[i]["rgb_s"]))
        strata = [] if split == "train" else [by_time[(2*i+1)*len(ids)//16] for i in range(8)]
        named = protocol["known_views"].get(split, {})
        if sorted(set(strata) | set(map(int, named))) != frozen or not set(frozen) <= set(by_time):
            raise ValueError(f"Regenerated split differs from the fixed native cameras for {split}")
        for i in frozen:
            note = named.get(f"{i:03}", {})
            frames.append(dict(label=f"{split}_{i:03}", split=split, frame=i,
                               rgb=data.rows[i]["rgb"], timestamp_s=float(data.rows[i]["rgb_s"]),
                               pose_camera_to_world_optical=data.rgb_poses[i].tolist(), intrinsic=data.K.tolist(),
                               stratified_known_dev=i in strata, purpose=note.get("purpose"),
                               diagnostic_roi=note.get("crops", [])))
    return {"resolution": [640, 480], "roi_scale": 2, "frames": frames,
            "scope": "20 known development views. Three training views reported separately.",
            "common_center_native_xyxy": [2*x for x in protocol["common_center_crop_xyxy"]],
            "fixed_camera_sha256": sha(FIXED), "diagnostic_rois_sha256": sha(DIAGNOSTICS)}


def camera_plan(data, fixed):
    anchors = fixed["anchors"]
    if not set(anchors) <= data.train_set:
        raise ValueError("An anchor is no longer on the training side")
    first, second = data.rgb_poses[anchors]
    lenses = fixed["smooth"]
    mode, start, end, focal = lenses[:4]
    schedule = {tick: framing(first, second, tick, *lenses) for tick in range(start + 4, end, 4)}
    wide_tick = fixed["wide_tick"]
    wide, wide_focal = framing(first, second, wide_tick, *fixed["wide_control"])
    plan = {"mode": mode, "capture_resolution": [1920, 1080],
            "start_tick": start, "end_tick": end, "focal_mm_at_36mm_aperture": focal,
            "camera_convention": "Metric Z-up optical c2w, equal pixel focal lengths, 16:9 crop.",
            "shots": [{"survey_frame": i, "optical_c2w": data.rgb_poses[i].tolist()} for i in anchors],
            "interpolated_optical_c2w_by_tick": {k: p.tolist() for k, (p, _) in schedule.items()},
            "interpolated_focal_by_tick": {k: f for k, (_, f) in schedule.items()},
            "diagnostic_wide_view": {"tick": wide_tick, "optical_c2w": wide.tolist(),
                                     "focal_mm_at_36mm_aperture": wide_focal},
            "fixed_camera_sha256": sha(FIXED)}
    return plan


def generate(run, raw):
    fixed = read(FIXED)
    surveys = open_surveys(run, raw)
    dev = development(surveys, fixed)
    plan = camera_plan(surveys["legacy"], fixed)
    _, physics = case_result(run / "dry", read(GATES))
    if not all(physics["gates"].values()) or abs(physics["scored_values"]["path_length_m"]/1.517112-1) > .01:
        raise ValueError(f"The independent PhysX pass failed the frozen gates: {physics}")
    states = [json.loads(line) for line in (run / "dry/rigid_link_poses.jsonl").read_text().splitlines()]
    mesh = run / "survey/registered_rgbd_tsdf.ply"
    layout = run / "layout/layout.npz"
    robot = Path(os.environ["TUM_ROBOT"]) / "cad_parts.npz"
    first, second = surveys["legacy"].rgb_poses[fixed["anchors"]]
    print("Checking every scheduled 1080p pose against the measured room and solved CAD", flush=True)
    check = assess(MeasuredRoom(mesh, layout), cad_parts(robot), states, first, second,
                   *plan["capture_resolution"], 4, *fixed["smooth"])
    if (check.get("visibility_fraction_min", 0.) < .92 or check["clipped_frames"]
            or check["cad_visible_height_min_px"] < 80 or check["support_fraction_mean"] < .95):
        raise ValueError(f"Fixed native camera preflight failed: {check}")
    plan["full_resolution_cpu_preflight"] = check
    plan["evidence"] = {"physics": physics, "input_sha256": {p.name: sha(p) for p in
                        (mesh, layout, robot, GATES, run / "dry/rigid_link_poses.jsonl")}}
    dest = run / "cameras"
    pilot = [frame for frame in dev["frames"] if frame["label"] in fixed["pilot"]]
    if [frame["label"] for frame in pilot] != fixed["pilot"]:
        raise ValueError("Representative views unavailable")
    for directory, views in ((dest, dev["frames"]), (dest / "pilot", pilot)):
        write(directory / "camera_plan.json", plan)
        write(directory / "dev_plan.json", {**dev, "frames": views})
    print("Ready", len(dev["frames"]), "views,", check["frames"], "native camera poses", flush=True)
