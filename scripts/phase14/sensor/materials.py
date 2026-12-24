"""Diffuse approximation of the original ICL-NUIM baked material declarations."""

from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np


# Original material UV scale, Z rotation and Y offset from living_room_POV_mat.inc.
IMAGE_PIGMENTS = {
    "room_floor": ("parquet-1.jpg", .2, 0, 0),
    "room_wall1": ("diva-wall-hand_skip_troweled_stucco.jpg", .07, 0, 0),
    "room_walls": ("diva-wall-hand_skip_troweled_stucco.jpg", .045, 0, 0),
    "wall_pic1": ("Taiwan_TV_News_Simulation_1.jpg", 1, 0, 0),
    "wall_pic2": ("tierra-14.jpg", 1, 0, 0),
    "wall_pic3": ("tierra-13d.jpg", 1, 0, 0),
    "wall_pic2_frame": ("diva-wood-cherry-2.jpg", .1, 0, 0),
    "wall_pic3_frame": ("diva-wood-cherry-2.jpg", .1, 0, 0),
    "stand": ("diva-wood-cherry-2.jpg", .1, 0, 0),
    "table_board": ("diva-wood-cherry-2.jpg", .1, 90, 0),
    "balcony_floor": ("suelos-or1.jpg", .5, 0, 0),
    "balcony_wall": ("varied-reddish-bricks-9181165.jpg", .4, 0, .0075),
    "curtains": ("white_fabric.jpg", .2, 0, 0),
    "sofa1": ("white_fabric.jpg", .1, 0, 0),
    "sofa2": ("white_fabric.jpg", .1, 0, 0),
    "foot_lamp_shade1": ("cortina.png", .1, 0, 0),
    "foot_lamp_shade2": ("cortina.png", .1, 0, 0),
    "palm_pot": ("diva-wall-hand_skip_troweled_stucco.jpg", .5, 0, 0),
    "vase1": ("diva-wall-hand_skip_troweled_stucco.jpg", .5, 0, 0),
    "palm1": ("banana_leaf.jpg", .25, 0, 0),
    "cushion": ("flame-bl.jpg", .1, 0, 0),
    "cushion2": ("flame-br.jpg", .1, 0, 0),
    "cushion3": ("flame-gr.jpg", .1, 0, 0),
    "rug": ("soft_rug.jpg", .5, -90, 0),
}
WHEAT = {"chair1_seat", "chair2_seat"}
METAL = {"chair1_legs", "chair2_legs", "sofa1_legs", "sofa2_legs", "foot_lamp1",
         "foot_lamp2", "spots_metal", "windows_frames", "curtain_rail", "plate"}
FIXED_FILM_EXPOSURE = 1.


def srgb_to_linear(value):
    return np.where(value <= .04045, value / 12.92, ((value + .055) / 1.055) ** 2.4)


def linear_to_rgb8(value):
    value = np.clip(value, 0, 1)
    encoded = np.where(value <= .0031308, 12.92 * value, 1.055 * value ** (1 / 2.4) - .055)
    return np.rint(encoded * 255).astype(np.uint8)


def sample_rgb(texture, uv, repeat):
    """Vectorized texel-center bilinear sample; OBJ/POV v=0 is the image bottom."""
    height, width = texture.shape[:2]
    x = uv[:, 0] * width - .5
    y = (1 - uv[:, 1]) * height - .5
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx, fy = (x - x0).astype(np.float32)[:, None], (y - y0).astype(np.float32)[:, None]
    if repeat:
        x0, x1 = x0 % width, (x0 + 1) % width
        y0, y1 = y0 % height, (y0 + 1) % height
    else:
        x0, x1 = x0.clip(0, width - 1), (x0 + 1).clip(0, width - 1)
        y0, y1 = y0.clip(0, height - 1), (y0 + 1).clip(0, height - 1)
    return (1 - fy) * ((1 - fx) * texture[y0, x0] + fx * texture[y0, x1]) + (
        fy * ((1 - fx) * texture[y1, x0] + fx * texture[y1, x1])
    )


def resolve_mtl(root):
    """Return material paths and a corrected MTL copy; published inputs are read-only."""
    repairs = {"balcony_celiing_.exr": "balcony_ceiling_.exr",
               "window_frames.exr": "windows_frames_.exr"}
    mapped = {}
    changes = []
    rewritten = []
    material = None
    for line in (root / "living-room.mtl").read_text().splitlines():
        fields = line.split()
        if fields and fields[0] == "newmtl":
            material = fields[1]
            if material in mapped:
                raise ValueError(f"Duplicate ICL material: {material}")
            mapped[material] = None
        if fields and fields[0] == "map_Kd":
            original = Path(fields[1])
            if len(fields) != 2 or original.parent != Path("lightmaps") or original.suffix != ".exr":
                raise ValueError(f"Unexpected ICL MTL image map: {line}")
            filename = repairs.get(original.name, original.name)
            if not (root / original.parent / filename).is_file():
                filename = f"{original.stem}_.exr"
            target = original.with_name(filename)
            if not (root / target).resolve(strict=True).is_relative_to(root):
                raise ValueError(f"MTL path outside source: {target}")
            mapped[material] = root / target
            if target != original:
                changes.append({"material": material, "published": str(original), "corrected": str(target)})
                line = f"map_Kd {target}"
        rewritten.append(line)
    return mapped, changes, "\n".join(rewritten) + "\n"


class MaterialSet:
    def __init__(self, root, archive, names):
        mapped, self.repairs, self.corrected = resolve_mtl(root)
        texture_names = set(name for name, *_ in IMAGE_PIGMENTS.values())
        diffuse = {}
        self.albedo_info = {}
        for name in sorted(texture_names):
            data = archive.extractfile(f"imagemaps/{name}").read()
            pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if pixels is None:
                raise ValueError(f"Cannot decode original ICL albedo: {name}")
            diffuse[name] = pixels[:, :, ::-1].astype(np.float32) / 255
            self.albedo_info[name] = {"size": list(pixels.shape[:2][::-1]),
                                      "sha256": sha256(data).hexdigest()}
        self.albedos = {}
        self.lightmaps = {}
        self.lightmap_info = {}
        for name in names:
            key = name
            path = mapped[key]
            if path is None:
                if name != "enclosure":
                    raise ValueError(f"Missing original lightmap: {name}")
            else:
                obj_pack_data = path.read_bytes()
                packed = archive.extractfile(path.relative_to(root).as_posix()).read()
                pixels = cv2.imdecode(np.frombuffer(packed, np.uint8), cv2.IMREAD_UNCHANGED)
                if (pixels is None or pixels.ndim != 3 or pixels.shape[2] not in (3, 4)
                        or pixels.dtype != np.float32 or not np.isfinite(pixels).all()):
                    raise ValueError(f"Expected finite linear EXR channels: {path}")
                self.lightmaps[name] = np.ascontiguousarray(pixels[:, :, [2, 1, 0]])
                self.lightmap_info[name] = {
                    "file": str(path.relative_to(root)), "size": list(pixels.shape[:2][::-1]),
                    "sha256": sha256(packed).hexdigest(), "source": "living_room_code.tgz",
                    "obj_pack_sha256": sha256(obj_pack_data).hexdigest(),
                    "identical_to_obj_pack": packed == obj_pack_data,
                    "min": float(pixels[:, :, :3].min()), "max": float(pixels[:, :, :3].max()),
                }
            if name in IMAGE_PIGMENTS:
                filename, scale, angle, shift = IMAGE_PIGMENTS[name]
                theta = np.deg2rad(angle)
                cosine, sine = np.cos(theta), np.sin(theta)
                transform = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float32) / scale
                image = diffuse[filename]
                if name not in {"room_wall1", "room_walls"}:  # POV explicit gamma 1 on walls
                    image = srgb_to_linear(image)
                self.albedos[name] = image, transform, np.array([0, shift], dtype=np.float32)
        if set(mapped) - {"default2", "enclosure"} != set(self.lightmaps):
            raise ValueError("The POV mesh names and corrected OBJ material list disagree")

    def radiance(self, name, uv, reverse_v=False):
        light_uv = uv.copy()
        if reverse_v:
            light_uv[:, 1] = 1 - light_uv[:, 1]
            uv = light_uv
        if name == "spots_light":
            return np.ones((len(uv), 3), dtype=np.float32)
        if name == "enclosure":
            return np.ones((len(uv), 3), dtype=np.float32)
        if name in self.albedos:
            image, transform, offset = self.albedos[name]
            albedo = sample_rgb(image, (uv - offset) @ transform, repeat=True)
        elif name in METAL:
            albedo = .1
        elif name in WHEAT:
            albedo = np.array([.847059, .847059, .749020], dtype=np.float32)
        elif name == "wall_pic1_frame":
            albedo = .025
        else:
            albedo = 1.
        if name == "wall_pic1":
            return 2 * albedo
        return albedo * sample_rgb(self.lightmaps[name], light_uv, repeat=False)

    def rgb8(self, name, uv, reverse_v=False):
        exposed = np.maximum(0, self.radiance(name, uv, reverse_v)) * FIXED_FILM_EXPOSURE
        return linear_to_rgb8(exposed)
