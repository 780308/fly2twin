"""Independent spot check of one predetermined pixel of the first published camera."""
from pathlib import Path
import numpy as np
from PIL import Image
import json


def read(path):
    return json.loads(path.read_bytes())


def ray_check(repo, previous, calibration):
    # Independently parse the source OBJ with face fanning. The source polygon of
    # the nearest intersection is recorded so this check can be reproduced.
    obj = previous / "icl/reference_001/raw/living-room.obj"
    vertices, triangles, metadata = [], [], []
    material = None
    with obj.open() as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "v":
                vertices.append(tuple(map(float, fields[1:4])))
            elif fields[0] == "usemtl":
                material = fields[1]
            elif fields[0] == "f":
                indices = [int(f.split("/")[0]) for f in fields[1:]]
                indices = [i - 1 if i > 0 else len(vertices) + i for i in indices]
                for j in range(1, len(indices) - 1):
                    triangles.append((indices[0], indices[j], indices[j+1]))
                    metadata.append((line_number, material, len(indices)))
    raw = previous / "icl/input_001/raw"
    camera = read(calibration / "published.json")
    frame = next(x for x in camera["frames"] if x["id"] == "published_1")
    # Recover the camera from the raw global trajectory and published negative fy.
    global_pose = np.loadtxt(raw / "livingRoom0n.gt.sim")[:3]
    u, _, vt = np.linalg.svd(global_pose[:, :3])
    rot = u @ vt
    published_k = np.array(camera["K"])
    uv1 = np.array([157, 361, 1])
    ray_camera = np.linalg.solve(published_k, uv1)
    ray_global = rot @ (ray_camera * [1, -1, 1])
    world = np.array(read(previous / "icl/run_001/survey/world.json")["world_from_global"])
    obj_to_global = np.array(read(repo / "study/phase13/physical/icl_obj_basis.json")["global_from_obj"])
    origin = (np.linalg.inv(obj_to_global) @ np.r_[global_pose[:, 3], 1])[:3]
    ray = np.linalg.solve(obj_to_global[:3, :3], ray_global)
    registered = np.array(frame["c2w"])
    delta_origin = np.linalg.norm(world @ np.r_[global_pose[:, 3], 1] - registered[:, 3])
    delta_ray = np.linalg.norm(world[:3, :3] @ ray_global - registered[:3, :3] @ ray_camera)
    assert delta_origin < 1e-9 and delta_ray < 1e-6
    # Intersect planes first, then perform a barycentric containment test in each plane.
    a, b, c = np.asarray(vertices)[triangles].transpose(1, 0, 2)
    edge1, edge2 = b-a, c-a
    n = np.cross(edge1, edge2)
    den = n @ ray
    active = np.flatnonzero(abs(den) > 1e-12)
    z = np.einsum("ij,ij->i", n[active], a[active] - origin) / den[active]
    p = origin + z[:, None] * ray - a[active]
    scale = np.einsum("ij,ij->i", n[active], n[active])
    s = np.einsum("ij,ij->i", np.cross(p, edge2[active]), n[active]) / scale
    t = np.einsum("ij,ij->i", np.cross(edge1[active], p), n[active]) / scale
    mask = (z > 0) & (s >= 0) & (t >= 0) & (s+t <= 1)
    pick = np.flatnonzero(mask)[np.argmin(z[mask])]
    obj_z = float(z[pick])
    source_line, source_material, polygon_vertices = metadata[active[pick]]
    x, y = map(int, uv1[:2])
    with Image.open(raw / frame["source"]["depth"]) as im:
        published_z = im.getpixel((x, y)) / 5000.
    sensor_z = float(np.load(calibration/"published/z/published_1.npy", mmap_mode="r")[y, x])
    assert abs(sensor_z - obj_z) < .005 and abs(published_z - obj_z) < .04
    return dict(frame=frame["id"], pixel_uv=[x, y], xyz_obj_m=(origin + obj_z*ray).tolist(),
                obj_z_m=obj_z, sensor_z_m=sensor_z, published_z_m=published_z,
                obj_range_m=obj_z*float(np.linalg.norm(ray_camera)),
                origin_residual_m=delta_origin, ray_direction_residual=delta_ray,
                source=frame["source"]["depth"], obj_line=source_line, material=source_material,
                hit_polygon_vertices=polygon_vertices, fan_u=float(s[pick]), fan_v=float(t[pick]),
                interpretation="One off-axis pixel, first published camera. OBJ polygons use fan triangulation.")
