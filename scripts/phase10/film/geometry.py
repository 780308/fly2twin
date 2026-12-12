"""Ray test the measured surface and each live rigid-link appearance at pixel centers."""
from functools import lru_cache

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation, Slerp

from scripts.phase9.visual.composite_motion import cad_parts
from scripts.phase9.visual.input_data import backproject

SIZE = (1920, 1080)
APT = 36.


def camera_k(width, height, focal):
    f = focal / APT * width
    return np.array([[f, 0., (width - 1) / 2], [0., f, (height - 1) / 2], [0., 0., 1.]])


def camera_from_hydra(view, projection, width, height):
    usd_to_optical = np.diag([1., -1., -1., 1.])
    optical = np.linalg.inv(np.asarray(view)).T @ usd_to_optical
    matrix = np.asarray(projection)
    if not np.isclose(matrix[2, 3], -1.) or not np.isclose(matrix[3, 3], 0.):
        raise ValueError(f"Expected perspective Hydra projection: {matrix}")
    K = np.array([[matrix[0, 0] * width / 2, 0., (1 - matrix[2, 0]) * width / 2 - .5],
                  [0., matrix[1, 1] * height / 2, (1 + matrix[2, 1]) * height / 2 - .5],
                  [0., 0., 1.]])
    return optical, K


def blend_camera(first, second, fraction):
    smooth = fraction**3 * (10 - 15*fraction + 6*fraction**2)
    pose = np.eye(4)
    keys = np.stack([first[:3, :3], second[:3, :3]])
    pose[:3, :3] = Slerp([0., 1.], Rotation.from_matrix(keys))([smooth]).as_matrix()[0]
    pose[:3, 3] = (1. - smooth) * first[:3, 3] + smooth * second[:3, 3]
    return pose


@lru_cache(maxsize=4)
def base_rays(width, height, intrinsic):
    return backproject(width, height, np.asarray(intrinsic).reshape(3, 3))


class MeasuredRoom:
    def __init__(self, path, layout):
        self.mesh = o3d.io.read_triangle_mesh(str(path))
        self.scene = o3d.t.geometry.RaycastingScene(nthreads=2)
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(self.mesh))
        with np.load(layout) as data:
            if not np.array_equal(data["faces"], np.asarray(self.mesh.triangles)):
                raise ValueError("Atlas faces no longer match the measured surface")
            self.supported = data["supported"].copy()
            self.assigned = data["labels"] >= 0

    def cast(self, eye, directions):
        rays = np.empty((*directions.shape[:-1], 6), dtype="f4")
        rays[..., :3] = eye
        rays[..., 3:] = directions
        value = self.scene.cast_rays(o3d.core.Tensor(rays), nthreads=2)
        return value["t_hit"].numpy(), value["primitive_ids"].numpy()

    def view(self, pose, K, width, height):
        depth, ids = self.cast(pose[:3, 3], base_rays(width, height, tuple(K.ravel())) @ pose[:3, :3].T)
        hit = np.isfinite(depth) & (depth >= .015) & (depth <= 30.)
        depth[~hit] = np.inf
        support, texture = hit.copy(), hit.copy()
        support[hit] = self.supported[ids[hit]]
        texture[hit] = self.assigned[ids[hit]]
        return depth, hit, support, texture


def ray_silhouette(parts, rigid, pose, K, width, height):
    eye = pose[:3, 3]
    camera_r = pose[:3, :3]
    pixel_boxes, prepared = [], []
    for body, scene, corners, _ in parts:
        p = np.asarray(rigid[body])
        rotation = Rotation.from_quat(p[3:]).as_matrix()
        optical = (corners @ rotation.T + p[:3] - eye) @ camera_r
        if (optical[:, 2] <= .015).any():
            raise ValueError("A CAD bound crossed the film near plane")
        uvw = optical @ K.T
        pixel_boxes.append(uvw[:, :2] / uvw[:, 2:])
        prepared.append((scene, p[:3], rotation))
    corners = np.concatenate(pixel_boxes)
    left, top = np.floor(corners.min(axis=0)-1).astype(int)
    right, bottom = np.ceil(corners.max(axis=0)+2).astype(int)
    if (right-left)*(bottom-top) > 3*width*height:
        raise ValueError("CAD bound exceeds the camera projection")
    K_crop = K.copy()
    K_crop[:2, 2] -= [left, top]
    directions = backproject(right-left, bottom-top, K_crop) @ camera_r.T
    depth = np.full(directions.shape[:2], np.inf, dtype="f4")
    for scene, origin, rotation in prepared:
        local = directions @ rotation
        rays = np.concatenate([np.broadcast_to((eye-origin) @ rotation, local.shape), local], axis=-1)
        hit = scene.cast_rays(o3d.core.Tensor(rays.astype("f4")), nthreads=2)
        np.minimum(depth, hit["t_hit"].numpy(), out=depth)
    box = [max(0, left), max(0, top), min(width, right), min(height, bottom)]
    l, t, r, b = box
    total = int(np.isfinite(depth).sum())
    if l >= r or t >= b:
        return np.empty((0, 0), "f4"), [0, 0, 0, 0], total
    return depth[t-top:b-top, l-left:r-left], box, total


def visibility(parts, room_view, rigid, pose, K, width, height):
    depth, hit, support, texture = room_view
    robot, box, total = ray_silhouette(parts, rigid, pose, K, width, height)
    l, t, r, b = box
    crop = np.s_[t:b, l:r]
    inside = np.isfinite(robot)
    visible = inside & (robot < depth[crop])
    rows, cols = np.nonzero(visible)
    n = int(visible.sum())
    pixel_count = width*height
    env_count = pixel_count - n
    room_count = int(hit.sum()) - int((hit[crop] & visible).sum())
    support_count = int(support.sum()) - int((support[crop] & visible).sum())
    texture_count = int(texture.sum()) - int((texture[crop] & visible).sum())
    return {
        "cad_px": total, "cad_in_frame_px": int(inside.sum()), "cad_visible_px": n,
        "cad_occluded_px": int(inside.sum())-n, "cad_clipped_px": total-int(inside.sum()),
        "cad_visible_fraction": n / max(1, total),
        "cad_visible_bbox_xyxy": [int(l+cols.min()), int(t+rows.min()), int(l+cols.max()+1), int(t+rows.max()+1)] if n else None,
        "environment_px": env_count, "room_hit_px": room_count, "supported_px": support_count,
        "atlas_assigned_px": texture_count, "supported_screen_fraction": support_count / env_count,
        "atlas_screen_fraction": texture_count / env_count,
        "supported_screen_with_robot_fraction": support_count / pixel_count,
        "supported_room_fraction": support_count / max(1, room_count),
    }, (box, visible)
