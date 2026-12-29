"""CPU first-hit camera for the official Habitat King's Hall textured scan."""

from io import BytesIO
import json
from pathlib import Path
import struct

import numpy as np
import open3d as o3d
from PIL import Image

from scripts.phase12.runtime import sha
from scripts.phase14.sensor.scene import pixel_rays, tensor


SCENE = "kings_hall"
ASSET = "skokloster-castle.glb"
SHA256 = "b14e29e17f5e31d86a1002eefd77b7d345b265006481739ae480a847e6623f56"
SOURCE = (
    "https://huggingface.co/datasets/ai-habitat/habitat_test_scenes/resolve/"
    "910c783fb954da8497ea5f811b843a76590ddddc/" + ASSET
)
THREADS = 4
COLOR_ENCODED = np.linspace(0, 1, 256, dtype=np.float32)
LINEAR_COLOR = np.where(COLOR_ENCODED <= .04045, COLOR_ENCODED / 12.92,
                        ((COLOR_ENCODED + .055) / 1.055) ** 2.4)


def tessellation(path):
    """Read the SHA-pinned asset's single opaque triangle primitive and embedded JPEG."""
    if sha(path) != SHA256:
        raise ValueError(f"Wrong Habitat release asset: {path}")
    with path.open("rb") as stream:
        magic, version, length, size, kind = struct.unpack("<4s4I", stream.read(20))
        if (magic, version, length, kind) != (b"glTF", 2, path.stat().st_size, 0x4E4F534A):
            raise ValueError("Invalid GLB 2.0 header")
        gltf = json.loads(stream.read(size))
        size, kind = struct.unpack("<2I", stream.read(8))
        if kind != 0x004E4942 or stream.tell() + size != length:
            raise ValueError("Expected embedded GLB binary data")
        binary = stream.read(size)

    def view(index):
        record = gltf["bufferViews"][index]
        if record["buffer"] != 0 or "byteStride" in record:
            raise ValueError("Expected tightly packed embedded GLB buffers")
        start = record.get("byteOffset", 0)
        return memoryview(binary)[start:start + record["byteLength"]]

    def attribute(index, name, numeric, shape):
        record = gltf["accessors"][index]
        if (record["type"], record["componentType"]) != (name, numeric) or "sparse" in record:
            raise ValueError("Unexpected GLB accessor")
        data_type = {5125: "<u4", 5126: "<f4"}[numeric]
        return np.frombuffer(view(record["bufferView"]), dtype=data_type,
                             offset=record.get("byteOffset", 0), count=record["count"] * shape
                             ).reshape((-1, shape))

    if gltf["scenes"][gltf["scene"]]["nodes"] != [0] or len(gltf["nodes"]) != 2:
        raise ValueError("Unexpected GLB scene hierarchy")
    parent, child = gltf["nodes"]
    if (set(parent) != {"name", "children"} or parent["children"] != [1]
            or set(child) != {"name", "mesh"} or child["mesh"] != 0):
        raise ValueError("Unexpected GLB transform")
    primitive, = gltf["meshes"][0]["primitives"]
    material = gltf["materials"][primitive["material"]]
    pbr = material["pbrMetallicRoughness"]
    texture = gltf["textures"][pbr["baseColorTexture"]["index"]]
    image = gltf["images"][texture["source"]]
    if (primitive["mode"] != 4 or material.get("alphaMode", "OPAQUE") != "OPAQUE"
            or gltf["samplers"][texture["sampler"]] != {} or image["mimeType"] != "image/jpeg"
            or pbr != {"baseColorTexture": {"index": 0}}
            or material["extensions"] != {"KHR_materials_unlit": {}}):
        raise ValueError("Unexpected glTF material or sampler")
    vertices = attribute(primitive["attributes"]["POSITION"], "VEC3", 5126, 3)
    uv = attribute(primitive["attributes"]["TEXCOORD_0"], "VEC2", 5126, 2)
    faces = attribute(primitive["indices"], "SCALAR", 5125, 1).reshape((-1, 3))
    if (len(uv) != len(vertices) or faces.max() >= len(vertices) or len(faces) != 999_983
            or not np.isfinite(vertices).all() or not np.isfinite(uv).all()):
        raise ValueError("Unexpected GLB geometry or UVs")
    return vertices, faces, uv, bytes(view(image["bufferView"]))


def sample_texture(texture, uv):
    """One repeat-wrapped bilinear sRGB texture lookup, interpolated in linear light."""
    rows, cols = texture.shape[:2]
    pixel = uv.astype(np.float64) * (cols, rows) - .5
    base = np.floor(pixel).astype(int)
    u, v = (pixel - base).astype(np.float32).T
    x, y = base.T
    x0, x1, y0, y1 = x % cols, (x + 1) % cols, y % rows, (y + 1) % rows
    top = LINEAR_COLOR[texture[y0, x0]] * (1 - u[:, None]) + LINEAR_COLOR[texture[y0, x1]] * u[:, None]
    bottom = LINEAR_COLOR[texture[y1, x0]] * (1 - u[:, None]) + LINEAR_COLOR[texture[y1, x1]] * u[:, None]
    lin = top * (1 - v[:, None]) + bottom * v[:, None]
    srgb = np.where(lin <= .0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - .055)
    return np.rint(np.clip(srgb * 255, 0, 255)).astype(np.uint8)


class Room:
    def __init__(self, path, color=False):
        self.path = Path(path)
        self.vertices, self.faces, self.uv, jpeg = tessellation(self.path)
        self.scene = o3d.t.geometry.RaycastingScene(nthreads=THREADS)
        self.scene.add_triangles(tensor(self.vertices), o3d.core.Tensor(self.faces))
        self.texture = None
        if color:
            with Image.open(BytesIO(jpeg)) as image:
                self.texture = np.asarray(image.convert("RGB"))

    def rays(self, origins, directions):
        requests = np.concatenate((np.broadcast_to(origins, directions.shape), directions), axis=-1)
        return {k: v.numpy() for k, v in self.scene.cast_rays(tensor(requests), nthreads=THREADS).items()}

    def render(self, K, pose):
        direction = pixel_rays(K, 640, 480) @ pose[:3, :3].astype(np.float32).T
        hits = self.rays(pose[:3, 3], direction)
        z = hits["t_hit"]
        valid = np.isfinite(z) & (z > 0)
        rgb = np.zeros((480, 640, 3), np.uint8)
        a, b = hits["primitive_uvs"][valid].T
        weights = np.stack((1 - a - b, a, b), axis=-1)
        uv = (weights[..., None] * self.uv[self.faces[hits["primitive_ids"][valid]]]).sum(axis=1)
        rgb[valid] = sample_texture(self.texture, uv)
        return rgb, np.where(valid, z, np.float32(0))

    def clearance(self, xyz):
        return self.scene.compute_distance(tensor(xyz), nthreads=THREADS).numpy()
