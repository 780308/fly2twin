"""Verify complete-field native RGB witnesses and the short Isaac Sim 6 live take."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.phase9.visual.compare_motion import compare
from scripts.phase9.visual.input_data import digest
from scripts.phase10.film.audit_take import jsonl, load_frame, read
from scripts.phase10.film.geometry import SIZE, MeasuredRoom, cad_parts, camera_from_hydra, ray_silhouette
from scripts.phase10.film.media import codec, decode
import subprocess


def camera_match(record, images):
    for item in images:
        for key in ("hydra_view_matrix", "hydra_projection_matrix"):
            if not np.allclose(item[key], record[key], atol=1e-8, rtol=0):
                raise ValueError(f"Particle witness changed camera or optics: {item['file']}")


def change(first, second):
    return np.abs(first.astype("i2") - second.astype("i2")).max(axis=2) > 12


def fraction(mask, support):
    return {"changed_px": int((mask & support).sum()), "denominator_px": int(support.sum()),
            "fraction": float(mask[support].mean())}


def run(source, reference, gates, plan, mesh, layout, cad, out, ffmpeg, ffprobe):
    out.mkdir()
    config = read(source/"film_config.json")
    capture = read(source/"capture_receipt.json")
    dev = read(source/"particle_development_capture.json")
    if not config["particle_counts"] or not dev["passed"] or dev["field_reenabled_between_on_cameras"]:
        raise ValueError("Expected persistent full SH3 field across all three calibrated witnesses")
    if dev["dev_plan_sha256"] != digest(plan):
        raise ValueError("Development camera plan changed")
    names = {f["label"]: f for f in read(plan)["frames"]}
    room = MeasuredRoom(mesh, layout)
    receipts = {}
    for name, control in dev["controls"].items():
        original = names[name]
        size = tuple(dev["known_dev_resolution"])
        optic, K = camera_from_hydra(control["on"]["hydra_view_matrix"], control["on"]["hydra_projection_matrix"], *size)
        if not np.allclose(optic, original["pose_camera_to_world_optical"], atol=1e-6, rtol=0) or not np.allclose(K, original["intrinsic"], atol=1e-3, rtol=0):
            raise ValueError(f"Changed {name} optical camera")
        camera_match(control["on"], [control["mesh"], control["off"]])
        on, off, measured = (load_frame(source, control[key], size) for key in ("on","off","mesh"))
        _, _, support, _ = room.view(optic, K, *size)
        mask = change(on, off)
        if abs(float(mask.mean()) - control["changed12_fraction"]) > 1e-12 or mask.mean() < .15:
            raise ValueError(f"Native field failed held-resident same-camera visibility: {name}")
        receipts[name] = {"field_changed12": fraction(mask,np.ones_like(mask)),
                          "field_changed12_in_measured_support": fraction(mask,support),
                          "mesh_changed12_in_measured_support": fraction(change(measured,off),support),
                          "files": {key: control[key]["file"] for key in ("on","off","mesh")}}
    compare(reference, source, gates, out/"physics_same_isaac6_reference", arm=capture["arm"])
    frames = jsonl(source/capture["frame_ledger_file"])
    states = jsonl(source/"rigid_link_poses.jsonl")
    track = source/capture["trajectory_file"]
    with track.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    ticks = [f["tick"] for f in frames]
    if (tuple(capture["capture_resolution"]) != SIZE or capture["native_capture_fps"] != 30
            or ticks != list(range(0,len(states),4))[:150] or len(frames) != 150
            or capture["trajectory_sha256"] != digest(track)
            or capture["frame_ledger_sha256"] != digest(source/capture["frame_ledger_file"])):
        raise ValueError("Native full-field pilot pixel shape, timing, or solver file identity differs")
    final = frames[-1]
    last = final["render"]
    without_robot = last["hidden_robot_control"]
    without_field = last["particle_hidden_robot_visible_control"]
    empty = last["particle_hidden_robot_hidden_control"]
    camera_match(last, [without_robot, without_field, empty])
    images = [load_frame(source, item, SIZE) for item in (last, without_robot, without_field, empty)]
    on_robot, on_empty, off_robot, off_empty = images
    optic, K = camera_from_hydra(last["hydra_view_matrix"], last["hydra_projection_matrix"], *SIZE)
    robot, box, full_cad = ray_silhouette(cad_parts(cad), final["rigid_physx_xyzw"], optic, K, *SIZE)
    l,t,r,b = box
    silhouette = np.zeros((SIZE[1],SIZE[0]), dtype=bool)
    silhouette[t:b,l:r] = np.isfinite(robot)
    observed = change(on_robot, on_empty)
    isolation = change(off_robot, off_empty)
    _, _, supported, _ = room.view(optic, K, *SIZE)
    field_moving = change(on_empty,off_empty)
    robot_fraction = fraction(observed,silhouette)
    control = {"tick": final["tick"], "cad_isolated_ray_px": full_cad,
               "native_robot_on_field_in_CAD_silhouette": robot_fraction,
               "native_isolated_robot_in_CAD_silhouette": fraction(isolation,silhouette),
               "native_robot_retained_vs_native_isolated": fraction(observed,isolation & silhouette),
               "field_changed12_over_screen": fraction(field_moving, np.ones_like(field_moving)),
               "field_changed12_in_measured_support_excluding_CAD": fraction(field_moving, supported & ~silhouette),
               "same_tick_png": {name: item["file"] for name,item in
                    zip(("field_and_robot","field_only","robot_only","empty"),(last,without_robot,without_field,empty))}}
    native_rgb_std = []
    distinct = set()
    for i, frame in enumerate(frames):
        tick = frame["tick"]
        if frame["index"] != i or frame["rigid_physx_xyzw"] != states[tick]["links_xyzw"] or frame["phase"] != rows[tick]["phase"]:
            raise ValueError(f"Capture and live solve differ at tick {tick}")
        if any(frame[key] != float(rows[tick][key]) for key in ("x_m","y_m","z_m","qx","qy","qz","qw","t_s")):
            raise ValueError(f"Capture pose and live trajectory differ at tick {tick}")
        pixels = load_frame(source, frame["render"], SIZE)
        native_rgb_std.append(float(np.std(pixels,dtype="f4")))
        distinct.add(frame["render"]["sha256"])
    base_state = read(reference/"physics_validation.json")
    candidate = read(source/"physics_validation.json")
    expected_hashes = {key: digest(source/key) == digest(reference/key)
                       for key in ("trajectory_tum_patrol.csv","contacts_tum_patrol.csv","rigid_link_poses.jsonl")}
    result = {"status": "PASS" if control["field_changed12_over_screen"]["fraction"] >= .15
              and robot_fraction["fraction"] >= .50 and min(native_rgb_std) > 8 and len(distinct) >= 75 else "FAIL",
              "native_particle_counts": config["particle_counts"], "source_ply": config["particle_ply_sha256"],
              "frames": len(frames), "full_field_fixed_dev_visibility": receipts,
              "same_tick_motion_visibility": control, "minimum_frame_rgb_std": min(native_rgb_std),
              "identical_raw_to_same_engine_reference": expected_hashes,
              "native_actual_xy_m": candidate["native_metrics"]["path_length_m"],
              "reference_actual_xy_m": base_state["native_metrics"]["path_length_m"],
              "support_scope": "Conservative >12 RGB-change coverage against the measured, atlas-certified support rays. CAD overlay excluded from the motion denominator. Native field translucency can render a support pixel without clearing the color threshold."}
    (out/"particle_native_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    if result["status"] != "PASS":
        raise ValueError("Native field did not pass the motion RGB witness")
    movie = out/"native_particle_pilot.mp4"
    subprocess.run([str(ffmpeg),"-v","error","-framerate","30","-i",str(source/"frames/%06d.png"),
                    "-frames:v",str(len(frames)),*codec(),str(movie)],check=True)
    (out/"media_receipt.json").write_text(json.dumps(decode(movie,ffmpeg,ffprobe,ticks),indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","reference","gates","plan","mesh","layout","cad","out","ffmpeg","ffprobe"):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
