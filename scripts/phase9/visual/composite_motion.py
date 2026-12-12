"""Composite the authored robot CAD into fixed P0 plates using exact solver poses."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess

import cv2
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from recon.io.common import dump
from scripts.phase9.visual.input_data import backproject, digest
from scripts.phase9.visual.render_views import mesh_renderer


def trimesh(vertices, faces):
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.core.Tensor(vertices), o3d.core.Tensor(faces.astype("u4")))
    return scene


def bbox(points):
    lower, upper = points.min(axis=0), points.max(axis=0)
    return np.array([[x, y, z] for x in (lower[0], upper[0]) for y in (lower[1], upper[1]) for z in (lower[2], upper[2])])


def cad_parts(path):
    parts = []
    with np.load(path, allow_pickle=False) as cad:
        for key in sorted(cad.files):
            if not key.endswith("_color"):
                continue
            uid = key.removesuffix("_color")
            body = uid.split("_", 1)[0]
            if f"{uid}_ball" in cad:
                x, y, z, radius = cad[f"{uid}_ball"]
                sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=16)
                sphere.translate([x, y, z])
                vertices = np.asarray(sphere.vertices).astype("f4")
                faces = np.asarray(sphere.triangles)
                colors = np.repeat(cad[key], len(faces), axis=0)
            else:
                vertices, faces, colors = (cad[f"{uid}_points"], cad[f"{uid}_faces"], cad[key])
            parts.append((body, trimesh(vertices, faces), bbox(vertices), colors))
    if {part[0] for part in parts} != {"Base", "LeftWheel", "RightWheel", "Support0"}:
        raise ValueError("The collision-package rigid link visuals did not all export")
    return parts


def linear_to_srgb(value):
    return np.where(value <= .0031308, 12.92*value, 1.055*value**(1/2.4)-.055)


def draw_robot(parts, link_poses, rays_world, camera, K):
    height, width = rays_world.shape[:2]
    rgb = np.zeros((height, width, 3), dtype="f4")
    depth = np.full((height, width), np.inf, dtype="f4")
    eye = camera[:3, 3]
    light = camera[:3, :3] @ np.array([-.25, -.4, -.85])
    light /= np.linalg.norm(light)
    for body, scene, corners, colors in parts:
        posed = np.asarray(link_poses[body])
        matrix = Rotation.from_quat(posed[3:]).as_matrix()
        origin = posed[:3]
        world_corners = corners @ matrix.T + origin
        oriented = (world_corners - eye) @ camera[:3, :3]
        if (oriented[:, 2] <= .01).any():
            raise ValueError("Robot crossed the selected camera plane")
        pixel = oriented @ K.T
        xy = pixel[:, :2] / pixel[:, 2:3]
        x0, y0 = np.maximum(0, np.floor(xy.min(axis=0) - 2).astype(int))
        x1, y1 = np.minimum([width, height], np.ceil(xy.max(axis=0) + 2).astype(int))
        if x0 >= x1 or y0 >= y1:
            continue
        crop = np.s_[y0:y1, x0:x1]
        local_ray = rays_world[crop] @ matrix
        local_eye = np.broadcast_to((eye - origin) @ matrix, local_ray.shape)
        rays = o3d.core.Tensor(np.concatenate([local_eye, local_ray], axis=-1).astype("f4"))
        hit = scene.cast_rays(rays, nthreads=2)
        z = hit["t_hit"].numpy()
        nearer = z < depth[crop]
        if nearer.any():
            normal = hit["primitive_normals"].numpy()[nearer] @ matrix.T
            shading = .60 + .37*np.maximum(0., normal @ light)
            radiance = shading[:, None] * colors[hit["primitive_ids"].numpy()[nearer]]
            rgb[crop][nearer] = linear_to_srgb(radiance)
            depth[crop][nearer] = z[nearer]
    return rgb, depth


def read_shots(camera_file, plate, tsdf, occlusion):
    info = json.loads(camera_file.read_text())
    shots = info["shots"] if "shots" in info else [dict(info, first_tick=0)]
    width, height = shots[0]["capture_resolution"]
    for selected in shots:
        if selected["capture_resolution"] != [width, height] or selected["film_rate_hz"] != shots[0]["film_rate_hz"]:
            raise ValueError("Multi-camera take changed resolution or rate")
        K = np.array(selected["intrinsic"], dtype="f4")
        camera = np.array(selected["pose_camera_to_world_optical"], dtype="f4")
        rays = backproject(width, height, K).astype("f4")
        world_rays = rays @ camera[:3, :3].T
        mesh_render, _ = mesh_renderer(tsdf, rays)
        t0_rgb, t0_depth, t0_alpha = mesh_render(camera)
        selected_plate = plate / f"{selected['survey_frame']:03d}.npz" if plate.is_dir() else plate
        with np.load(selected_plate, allow_pickle=False) as t2:
            if t2["frame"] != selected["survey_frame"]:
                raise ValueError("Wrong Gaussian plate camera")
            t2_rgb, t2_depth, t2_alpha = t2["rgb"], t2["depth"], t2["alpha"]
        if occlusion == "shared-measured-surface":
            t2_depth, t2_alpha = t0_depth, t0_alpha
        selected.update(
            plates=((t0_rgb, t0_depth, t0_alpha), (t2_rgb, t2_depth, t2_alpha)),
            camera=camera, K=K, world_rays=world_rays, plate_path=selected_plate,
        )
    return shots


def run(camera_file, cad, tsdf, plate, motion, output, ffmpeg, ffprobe, font, occlusion, matching_t0, arm="T2"):
    cv2.setNumThreads(2)
    shots = read_shots(camera_file, plate, tsdf, occlusion)
    width, height = shots[0]["capture_resolution"]
    if occlusion == "shared-measured-surface":
        method = "两臂均使用冻结实测 TSDF 首命中遮挡"
    else:
        method = f"各自深度遮挡 · {arm} 同相机期望光轴深度"
    parts = cad_parts(cad)
    states = [json.loads(line) for line in (motion / "rigid_link_poses.jsonl").open()]
    data = json.loads((motion / "physics_validation.json").read_text())
    trajectory = motion / data["native_metrics"]["trajectory_file"]
    if data["native_metrics"]["trajectory_sha256"] != digest(trajectory):
        raise ValueError("Solver pose CSV identity changed")
    with trajectory.open(newline="") as csv_file:
        timeline = list(csv.DictReader(csv_file))
    if len(states) != len(timeline) or data["raw_rigid_link_poses_sha256"] != digest(motion / "rigid_link_poses.jsonl"):
        raise ValueError("Solver rigid-body receipts do not match the trajectory")

    same_solver_files = {}
    if matching_t0:
        for name in ("rigid_link_poses.jsonl", "trajectory_tum_patrol.csv", "contacts_tum_patrol.csv"):
            left, right = digest(matching_t0 / name), digest(motion / name)
            if left != right:
                raise ValueError(f"Paired actual solver states differ for {name}")
            same_solver_files[name] = left

    frames = output / "frames"
    frames.mkdir(parents=True)
    title = ImageFont.truetype(str(font), 24)
    foot = ImageFont.truetype(str(font), 18)
    idle_canvas = Image.new("RGB", (width*2, height+70), "#181c21")
    draw = ImageDraw.Draw(idle_canvas)
    draw.text((18, 8), "T0 · 彩色 TSDF + 实测求解 TurtleBot3", font=title, fill="#eff3f4")
    draw.text((width+18, 8), f"{arm} · RGB-D Gaussian + 实测求解 TurtleBot3", font=title, fill="#eff3f4")
    draw.text((18, height+49), f"离线合成 · {method}", font=foot, fill="#c7cdd1")
    rate = int(shots[0]["film_rate_hz"])
    step = 120 // rate
    ledger = []
    active_shot = 0
    for index, tick in enumerate(range(0, len(states), step)):
        if active_shot+1 < len(shots) and tick >= shots[active_shot+1]["first_tick"]:
            active_shot += 1
        selected = shots[active_shot]
        frozen = states[tick]
        require = frozen["tick"] == tick and int(timeline[tick]["tick"]) == tick
        if not require or not math.isclose(frozen["t_s"], float(timeline[tick]["t_s"]), abs_tol=1e-11):
            raise ValueError(f"State or timestamp mismatch at solver tick {tick}")
        robot, z = draw_robot(parts, frozen["links_xyzw"], selected["world_rays"], selected["camera"], selected["K"])
        silhouette = np.isfinite(z)
        frame = idle_canvas.copy()
        if not silhouette.any():
            raise ValueError(f"Robot left the observed fixed camera at solver tick {tick}")
        masks = []
        for column, (rgb, background_z, alpha) in enumerate(selected["plates"]):
            visible = silhouette & ((alpha < .6) | (z < background_z))
            out = np.where(visible[..., None], robot, rgb)
            frame.paste(Image.fromarray(np.rint(np.clip(out, 0, 1)*255).astype("u1")), (column*width, 41))
            masks.append(int(visible.sum()))
        draw = ImageDraw.Draw(frame)
        draw.text((width+18, height+49), f"实拍机位 {selected['survey_frame']:03d} · {frozen['t_s']:.2f} 秒 · tick {tick}",
                  font=foot, fill="#c7cdd1")
        file = frames / f"{index:06}.png"
        frame.save(file)
        ledger.append({"index": index, "tick": tick, "time_s": frozen["t_s"],
                       "camera_frame": selected["survey_frame"], "actual_base_xyzw": frozen["links_xyzw"]["Base"], "robot_silhouette_pixels": int(silhouette.sum()),
                       "visible_robot_pixels_t0": masks[0], f"visible_robot_pixels_{arm.lower()}": masks[1], "sha256": digest(file)})
    manifest = output / "composite_frames.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in ledger))
    mp4 = output / f"tum_t0_{arm.lower()}_physx_composite.mp4"
    subprocess.run([str(ffmpeg), "-v", "error", "-framerate", str(rate), "-i", str(frames / "%06d.png"),
                    "-c:v", "libx264", "-threads", "3", "-crf", "19", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(mp4)], check=True)
    probe = json.loads(subprocess.check_output([str(ffprobe), "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=codec_name,width,height,nb_read_frames,r_frame_rate:format=duration", "-of", "json", str(mp4)]))
    if int(probe["streams"][0]["nb_read_frames"]) != len(ledger):
        raise ValueError("Composite video decode failed the frame count")
    dump(output / "composite_receipt.json", {
        "camera_frames": [dict(frame=shot["survey_frame"], first_tick=shot["first_tick"]) for shot in shots],
        "movie": mp4.name, "movie_sha256": digest(mp4),
        "decoded": probe, "solver": data["engine"], "solver_states": len(states), "solver_tick_stride": step,
        "first_and_last_tick": [ledger[0]["tick"], ledger[-1]["tick"]], "frame_ledger_sha256": digest(manifest),
        "input_sha256": {str(path): digest(path) for path in
                         (camera_file, cad, tsdf, trajectory, motion/"rigid_link_poses.jsonl", *(shot["plate_path"] for shot in shots))},
        f"paired_t0_{arm.lower()}_same_solver_files_sha256": same_solver_files,
        "role": "Offline CAD composites from unchanged measured collision and live-solver link states, not a native Isaac Sim render",
        "occlusion": ("Both arms use the same measured TSDF first optical-z hit; Gaussian is the appearance plate only"
                      if occlusion == "shared-measured-surface" else
                      f"T0 mesh first optical-z hit; {arm} alpha >=0.6 expected optical z, approximate at semi-transparent boundaries"),
        f"robot_visible_pixels_min_t0_{arm.lower()}": [min(row[f"visible_robot_pixels_{key}"] for row in ledger) for key in ("t0", arm.lower())],
        f"robot_visible_frames_t0_{arm.lower()}": [sum(row[f"visible_robot_pixels_{key}"] > 0 for row in ledger) for key in ("t0", arm.lower())],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("camera", "cad", "tsdf", "plate", "motion", "output", "ffmpeg", "ffprobe", "font"):
        parser.add_argument(path, type=Path)
    parser.add_argument("--occlusion", choices=("own-geometry", "shared-measured-surface"), default="own-geometry")
    parser.add_argument("--matching-t0", type=Path)
    parser.add_argument("--arm", choices=("T2", "T3"), default="T2")
    args = parser.parse_args()
    run(args.camera, args.cad, args.tsdf, args.plate, args.motion, args.output, args.ffmpeg, args.ffprobe, args.font,
        args.occlusion, args.matching_t0, args.arm)
