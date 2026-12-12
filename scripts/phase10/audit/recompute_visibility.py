"""Read Hydra camera matrices and trace measured room/CAD visibility independently."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

from scripts.phase9.visual.composite_motion import cad_parts
from .recompute_motion import load_jsonl
from .recompute_views import sha256


def xy_grid(width, height, box=None):
    left, top, right, bottom = box or (0, 0, width, height)
    x, y = np.meshgrid(np.arange(left, right), np.arange(top, bottom))
    return np.stack((x, y, np.ones_like(x)), axis=-1)


def camera_from_capture(render, width, height):
    inverse_view = np.linalg.inv(np.asarray(render["hydra_view_matrix"]).T)
    c2w = inverse_view @ np.diag([1, -1, -1, 1])
    projection = np.asarray(render["hydra_projection_matrix"]).T
    if not np.allclose(projection[3], [0., 0., -1., 0.], atol=1e-8, rtol=0):
        raise ValueError("Native camera projection is not a perspective camera")
    # Reproject three optical rays through the readback, including two off-axis samples.
    optics = np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]])
    homogeneous = np.column_stack([optics * [1, -1, -1], np.ones(3)])
    clip = homogeneous @ projection.T
    ndc = clip[:, :2] / clip[:, 3:4]
    image = (ndc * [1, -1] + 1) * [width / 2, height / 2] - .5
    fx, fy = image[1, 0] - image[0, 0], image[2, 1] - image[0, 1]
    K = np.array([[fx, 0., image[0, 0]], [0., fy, image[0, 1]], [0., 0., 1.]])
    return c2w, K


def cast(scene, point, directions):
    origin = np.broadcast_to(point, directions.shape)
    rays = o3d.core.Tensor(np.concatenate((origin, directions), axis=-1).astype(np.float32))
    info = scene.cast_rays(rays, nthreads=2)
    return info["t_hit"].numpy(), info["primitive_ids"].numpy()


def cad_depth(parts, links, optical, K, width, height):
    rotations, frames = {}, []
    eye, axes = optical[:3, 3], optical[:3, :3]
    for body, _, corners, _ in parts:
        pose = np.asarray(links[body])
        rotation = Rotation.from_quat(pose[3:]).as_matrix()
        rotations[body] = (pose[:3], rotation)
        view = (corners @ rotation.T + pose[:3] - eye) @ axes
        if np.any(view[:, 2] <= .015):
            raise ValueError("Robot CAD projection intersects the native near plane")
        fractions = view[:, :2] / view[:, 2, None]
        frames.append(fractions @ K[:2, :2].T + K[:2, 2])
    bounds = np.concatenate(frames)
    xmin, ymin = (np.floor(bounds.min(0)) - 1).astype(int)
    xmax, ymax = (np.ceil(bounds.max(0)) + 2).astype(int)
    if (xmax - xmin) * (ymax - ymin) > 3 * width * height:
        raise ValueError("Robot silhouette projected to an unexpectedly large ray box")
    directions = xy_grid(width, height, (xmin, ymin, xmax, ymax)) @ np.linalg.inv(K).T @ axes.T
    first = np.full(directions.shape[:2], np.inf, np.float32)
    for body, scene, _, _ in parts:
        t, R = rotations[body]
        z, _ = cast(scene, (eye - t) @ R, directions @ R)
        np.minimum(first, z, out=first)
    denominator = int(np.isfinite(first).sum())
    left, top, right, bottom = max(0, xmin), max(0, ymin), min(width, xmax), min(height, ymax)
    if right <= left or bottom <= top:
        return np.empty((0, 0), np.float32), np.s_[0:0, 0:0], denominator
    local = first[top-ymin:bottom-ymin, left-xmin:right-xmin]
    return local, np.s_[top:bottom, left:right], denominator


def compare_controls(run, frame, robot_visible):
    choice = frame["render"]
    fields = ("hidden_robot_control", "visible_robot_control", "hidden_room_control", "visible_room_control")
    controls = {key: choice[key] for key in fields if key in choice}
    if not controls:
        return None
    for item in controls.values():
        if sha256(run / item["file"]) != item["sha256"]:
            raise ValueError(f"Control PNG changed: {item['file']}")
        for key in ("hydra_view_matrix", "hydra_projection_matrix"):
            np.testing.assert_allclose(item[key], choice[key], rtol=0, atol=1e-6)

    def image(key):
        return cv2.imread(str(run / controls[key]["file"]), cv2.IMREAD_COLOR).astype(np.int16)

    result = {}
    for label in ("robot", "room"):
        if f"hidden_{label}_control" not in controls:
            continue
        difference = np.max(np.abs(image(f"hidden_{label}_control") - image(f"visible_{label}_control")), axis=-1)
        changed = difference > 12
        result[label] = {"changed_pixels": int(changed.sum()), "total_pixels": int(changed.size)}
        if label == "robot":
            result[label].update(difference_in_predicted_cad=int((changed & robot_visible).sum()),
                                 ray_visible_n=int(robot_visible.sum()))
    return result


def run(args):
    cv2.setNumThreads(1)
    mesh = o3d.io.read_triangle_mesh(str(args.mesh))
    room = o3d.t.geometry.RaycastingScene(nthreads=2)
    room.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    with np.load(args.layout, allow_pickle=False) as atlas:
        np.testing.assert_array_equal(np.asarray(mesh.triangles), atlas["faces"])
        support, assigned, area = atlas["supported"], atlas["labels"] >= 0, atlas["area_m2"]
    if (assigned & ~support).any():
        raise ValueError("The atlas assigns unobserved surface faces")
    parts = cad_parts(args.cad)
    config = json.loads((args.run / "film_config.json").read_text())
    plan = config["camera_plan"]
    w, h = config["capture_size_px"]
    states = load_jsonl(args.run / "rigid_link_poses.jsonl")
    ledger = load_jsonl(args.run / "native_frames.jsonl")
    capture = json.loads((args.run / "capture_receipt.json").read_text())
    expected_ticks = list(range(0, len(states), 4))
    if capture["mode"] == "pilot":
        expected_ticks = expected_ticks[:150]
    if [frame["tick"] for frame in ledger] != expected_ticks:
        raise ValueError("Native capture did not cover its declared span at 30 FPS against a 120 Hz solver")
    film_rays = xy_grid(w, h)

    @lru_cache(maxsize=3)
    def room_view(camera_parameter, intrinsic_parameter):
        optical = np.array(camera_parameter).reshape(4, 4)
        K = np.array(intrinsic_parameter).reshape(3, 3)
        z, face_id = cast(room, optical[:3, 3], film_rays @ np.linalg.inv(K).T @ optical[:3, :3].T)
        visible_room = (z >= .015) & (z <= 30)
        z[~visible_room] = np.inf
        return z, visible_room, face_id

    visited = []
    for frame in ledger:
        tick = frame["tick"]
        shot = plan["shots"][int(tick >= plan["end_tick"])]
        expected = plan.get("interpolated_optical_c2w_by_tick", {}).get(str(tick), shot["optical_c2w"])
        optical, K = camera_from_capture(frame["render"], w, h)
        view_delta = float(np.max(np.abs(optical - expected)))
        focal_mm = plan.get("interpolated_focal_by_tick", {}).get(str(tick), plan["focal_mm_at_36mm_aperture"])
        fx = focal_mm / 36 * w
        k_delta = float(np.max(np.abs(K - [[fx, 0, (w-1)/2], [0, fx, (h-1)/2], [0, 0, 1]])))
        if view_delta > 2e-5 or k_delta > .001:
            raise ValueError(f"Camera schedule differs from native output at tick {tick}: {view_delta}, {k_delta}")
        state = states[tick]["links_xyzw"]
        if frame["rigid_physx_xyzw"] != state:
            raise ValueError(f"Native readback link transform differs at tick {tick}")

        z_room, room_hit, id_room = room_view(tuple(optical.round(7).ravel()), tuple(K.round(7).ravel()))
        z_robot, box, isolated_n = cad_depth(parts, state, optical, K, w, h)
        if isolated_n <= 0:
            raise ValueError(f"No isolated robot can be evaluated at tick {tick}")
        in_frame = np.isfinite(z_robot)
        local_visible = in_frame & (z_robot < z_room[box])
        visible = np.zeros((h, w), dtype=bool)
        visible[box] = local_visible
        remaining = room_hit & ~visible
        final_faces = id_room[remaining]
        supported_n = int(support[final_faces].sum())
        assigned_n = int(assigned[final_faces].sum())
        visible_n = int(local_visible.sum())
        visible_scanlines = np.flatnonzero(local_visible.any(axis=1))
        height_px = int(visible_scanlines[-1] - visible_scanlines[0] + 1) if visible_n else 0
        visited.append(dict(
            tick=tick, view_delta=view_delta, intrinsic_delta=k_delta, isolated_robot_n=isolated_n,
            clipped_robot_n=isolated_n-int(in_frame.sum()), visible_robot_n=visible_n,
            visible_robot_fraction=visible_n/isolated_n, visible_robot_height_px=height_px,
            environment_px=w*h-visible_n,
            room_n=int(remaining.sum()), supported_n=supported_n, assigned_n=assigned_n,
            matched_controls=compare_controls(args.run, frame, visible),
        ))
    ratios = [row["visible_robot_fraction"] for row in visited]
    all_supported = sum(row["supported_n"] for row in visited)
    all_assigned = sum(row["assigned_n"] for row in visited)
    all_environment = sum(row["environment_px"] for row in visited)
    evidence = dict(
        source_sha256={str(path): sha256(path) for path in (
            args.cad, args.mesh, args.layout, args.run / "film_config.json", args.run / "native_frames.jsonl",
            args.run / "rigid_link_poses.jsonl",
        )},
        cameras=[w, h], mode=capture["mode"], frames=len(visited),
        clipped_frames=sum(row["clipped_robot_n"] > 0 for row in visited),
        visibility_p05=float(np.percentile(ratios, 5)), visibility_min=min(ratios),
        visibility_min_tick=min(visited, key=lambda row: row["visible_robot_fraction"])["tick"],
        minimum_visible_robot_height_px=min(row["visible_robot_height_px"] for row in visited),
        total_face_area_m2=float(area.sum()), support_area_m2=float(area[support].sum()),
        assigned_area_m2=float(area[assigned].sum()), fraction_supported_area_assigned=float(area[assigned].sum()/area[support].sum()),
        supported_visible_environment_px=all_supported, assigned_visible_environment_px=all_assigned,
        total_visible_environment_px=all_environment, fraction_supported_environment_assigned=all_assigned/all_supported,
        fraction_of_screen_environment_with_support=all_supported/all_environment,
        minimum_per_frame_fraction_supported_environment_assigned=min(row["assigned_n"]/row["supported_n"] for row in visited),
        per_frame=visited,
    )
    with args.output.open("x") as handle:
        json.dump(evidence, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "mesh", "layout", "cad", "output"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
