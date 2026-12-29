"""Pinned W inputs for Phase XVII's independent data preparation."""
from io import BytesIO
import json
from pathlib import Path
import struct

import numpy as np
import open3d as o3d
from PIL import Image

from scripts.phase12.runtime import sha
from scripts.phase14.sensor.scene import Scene, tensor
from scripts.phase15.room_sensor import sample_texture

THREADS = 4
VAN_GOGH_SHA256 = "24570d71c3ca9802e8642aa7ecd2479eb7fdda5b925259e27d9aa59760f39e84"
VAN_GOGH_REVISION = "910c783fb954da8497ea5f811b843a76590ddddc"
VAN_GOGH_SOURCE = (
    "https://huggingface.co/datasets/ai-habitat/habitat_test_scenes/resolve/"
    f"{VAN_GOGH_REVISION}/van-gogh-room.glb"
)


def glb(path):
    with path.open("rb") as stream:
        magic, version, length, count, kind = struct.unpack("<4s4I", stream.read(20))
        if (magic, version, length, kind) != (b"glTF", 2, path.stat().st_size, 0x4E4F534A):
            raise ValueError("Expected a complete GLB 2.0 file")
        metadata = json.loads(stream.read(count))
        size, kind = struct.unpack("<2I", stream.read(8))
        if kind != 0x004E4942 or stream.tell() + size != length:
            raise ValueError("Expected one embedded GLB binary buffer")
        return metadata, stream.read(size)


class VanGogh:
    """The released Z-up, unit-scale, unlit Habitat GLB with embedded UV textures."""

    def __init__(self, path, color=False):
        self.digest = sha(path)
        if self.digest != VAN_GOGH_SHA256:
            raise ValueError("Wrong Habitat release of Van Gogh Room")
        metadata, data = glb(path)
        nodes = metadata["nodes"]
        if (metadata["scenes"][metadata["scene"]]["nodes"] != [0]
                or set(nodes[0]) != {"name", "children"}
                or nodes[0]["children"] != list(range(1, 16))
                or any(set(node) != {"name", "mesh"} for node in nodes[1:])):
            raise ValueError("Unexpected GLB hierarchy or transform")

        def view(index):
            row = metadata["bufferViews"][index]
            if row["buffer"] != 0 or "byteStride" in row:
                raise ValueError("Expected tightly packed GLB buffer")
            start = row.get("byteOffset", 0)
            return memoryview(data)[start:start + row["byteLength"]]

        def read(index, kind, size):
            row = metadata["accessors"][index]
            if row["type"] != kind or "sparse" in row or row.get("normalized"):
                raise ValueError("Unsupported GLB accessor")
            dtype = {5123: "<u2", 5125: "<u4", 5126: "<f4"}[row["componentType"]]
            return np.frombuffer(view(row["bufferView"]), dtype=dtype,
                                 offset=row.get("byteOffset", 0),
                                 count=row["count"] * size).reshape((-1, size))

        self.cast = o3d.t.geometry.RaycastingScene(nthreads=THREADS)
        self.parts, geometries = [], []
        for node in nodes[1:]:
            primitive, = metadata["meshes"][node["mesh"]]["primitives"]
            attr = primitive["attributes"]
            vertices = read(attr["POSITION"], "VEC3", 3)
            faces = read(primitive["indices"], "SCALAR", 1).reshape((-1, 3)).astype("u4")
            uv = read(attr["TEXCOORD_0"], "VEC2", 2)
            material = metadata["materials"][primitive["material"]]
            pbr = material["pbrMetallicRoughness"]
            if (primitive.get("mode", 4) != 4 or faces.max() >= len(vertices)
                    or not np.isfinite(vertices).all() or not np.isfinite(uv).all()
                    or material.get("extensions") != {"KHR_materials_unlit": {}}
                    or material.get("alphaMode", "OPAQUE") != "OPAQUE"):
                raise ValueError("Expected finite, opaque unlit triangle geometry")
            texture = pbr["baseColorTexture"]
            sampler = metadata["textures"][texture["index"]]
            if texture.get("texCoord", 0) != 0 or metadata["samplers"][sampler["sampler"]] != {}:
                raise ValueError("Expected original TEXCOORD_0 and repeat sampler")
            image = metadata["images"][sampler["source"]]
            pixels = None
            with Image.open(BytesIO(view(image["bufferView"]))) as handle:
                dimensions = list(handle.size)
                if color:
                    pixels = np.asarray(handle.convert("RGB"))
            index = self.cast.add_triangles(tensor(vertices), o3d.core.Tensor(faces))
            assert index == len(self.parts)
            self.parts.append((faces, uv, pixels))
            geometries.append((node["name"], vertices, faces, dimensions))
        self.vertices = np.concatenate([vertices for _, vertices, _, _ in geometries])
        self.corners = np.concatenate([vertices[faces] for _, vertices, faces, _ in geometries])
        floor, = [vertices for name, vertices, _, _ in geometries if name == "FLOOR"]
        self.identity = {
            "source": VAN_GOGH_SOURCE, "sha256": self.digest, "source_up_axis": "Z",
            "units": "m", "scale": 1., "floor_z_span_m": [float(floor[:, 2].min()), float(floor[:, 2].max())],
            "bounds_m": [self.vertices.min(axis=0).tolist(), self.vertices.max(axis=0).tolist()],
            "primitives": [{"name": name, "vertices": len(vertices), "triangles": len(faces),
                            "texture_px": size}
                           for name, vertices, faces, size in geometries],
        }

    def render(self, rays, pose):
        direction = rays @ pose[:3, :3].astype("f4").T
        hits = cast(self, pose[:3, 3], direction)
        z = hits["t_hit"]
        valid = np.isfinite(z) & (z > 0)
        rgb = np.zeros((*z.shape, 3), np.uint8)
        geometry_ids = hits["geometry_ids"]
        for index in np.unique(geometry_ids[valid]):
            use = valid & (geometry_ids == index)
            faces, uv, pixels = self.parts[index]
            if pixels is None:
                raise ValueError("This W was opened for geometry only")
            corners = uv[faces[hits["primitive_ids"][use]]]
            u, v = hits["primitive_uvs"][use].T
            uv_at_hits = corners[:, 0] + (corners[:, 1] - corners[:, 0]) * u[:, None]
            uv_at_hits += (corners[:, 2] - corners[:, 0]) * v[:, None]
            rgb[use] = sample_texture(pixels, uv_at_hits)
        return rgb, np.where(valid, z, np.float32(0)), None


def cast(scene, origins, directions):
    requests = np.concatenate((np.broadcast_to(origins, directions.shape), directions), axis=-1)
    return {name: value.numpy() for name, value in
            scene.cast.cast_rays(tensor(requests), nthreads=THREADS).items()}


def clearance(scene, xyz):
    return scene.cast.compute_distance(tensor(xyz), nthreads=THREADS).numpy()


def open_icl(history, color=False):
    return Scene(history / "icl/reference_001/raw",
                 history / "physical/run_001/official_pov_001/living_room_code.tgz",
                 history / "icl/run_001/survey/world.json", THREADS, color=color)
