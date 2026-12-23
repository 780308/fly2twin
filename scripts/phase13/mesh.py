"""Unlit USD emissive texture sensor. Return host RGB8 and optical z in metres."""
import cv2
import numpy as np
import open3d as o3d

from scripts.phase10.audit.reopen_assets import usd_stage
from scripts.phase12.appearance_package import check_shader

NEAR, FAR = .05, 10.


def rays(width, height, K):
    y, x = np.mgrid[:height, :width].astype(np.float32)
    return np.dstack(((x - K[0, 2])/K[0, 0], (y - K[1, 2])/K[1, 1], np.ones_like(x)))


def raycast(scene, c2w, directions):
    # Start at the near plane. No unit normalization: t measures optical z, not range.
    world = directions @ np.asarray(c2w[:3, :3], np.float32).T
    start = np.asarray(c2w[:3, 3], np.float32) + NEAR * world
    result = scene.cast_rays(o3d.core.Tensor.from_numpy(np.concatenate([start, world], axis=2)), nthreads=4)
    z = result["t_hit"].numpy() + NEAR
    ok = (z >= NEAR) & (z <= FAR)
    return result, np.where(ok, z, 0), ok


def triangles(points, faces):
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.core.Tensor(np.asarray(points, "f4")), o3d.core.Tensor(np.asarray(faces, "u4")))
    return scene


class Mesh:
    backend = "Open3D CPU, USD emissive sRGB, bilinear in linear light"
    depth_source = "visual USD triangles, first intersection optical z"

    def __init__(self, path):
        stage, surface, points, faces, tex, deps = usd_stage(path)
        self.shader = check_shader(stage, surface, tex)
        self.deps = deps
        self.uv = tex["uv"].reshape((-1, 3, 2)).copy()
        self.scene = triangles(points, faces)
        self.cache = {}
        srgb = np.arange(256, dtype=np.float32)/255
        lut = np.where(srgb <= .04045, srgb/12.92, ((srgb+.055)/1.055)**2.4)
        self.texture = lut[cv2.imread(tex["path"])[:, :, ::-1]]

    def __call__(self, c2w, K, width, height):
        key = (width, height, K.tobytes())
        if key not in self.cache:
            self.cache[key] = rays(width, height, K)
        result, z, valid = raycast(self.scene, c2w, self.cache[key])
        weights = result["primitive_uvs"].numpy()[valid]
        corners = self.uv[result["primitive_ids"].numpy()[valid]]
        uv = corners[:, 0] + ((corners[:, 1]-corners[:, 0])*weights[:, :1]
                             + (corners[:, 2]-corners[:, 0])*weights[:, 1:])
        uv[:, 1] = 1 - uv[:, 1]
        xy = np.zeros((height, width, 2), dtype=np.float32)
        xy[valid] = uv*self.texture.shape[1::-1] - .5
        rgb = cv2.remap(self.texture, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        rgb[~valid] = 0
        srgb = np.where(rgb <= .0031308, 12.92*rgb, 1.055*rgb**(1/2.4)-.055)
        return np.rint(np.clip(srgb, 0, 1)*255).astype("u1"), z, valid.astype(np.float32)

