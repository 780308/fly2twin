"""Build a measured support and obstacle map for the Habitat King's Hall scan."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

from numba import njit
import numpy as np
import open3d as o3d
from scipy import ndimage


def glb(path):
    with path.open("rb") as stream:
        magic, version, size = struct.unpack("<4sII", stream.read(12))
        n, kind = struct.unpack("<I4s", stream.read(8))
        doc = json.loads(stream.read(n))
        length, binary_kind = struct.unpack("<I4s", stream.read(8))
        payload = stream.read(length)
    if (magic, version, kind, binary_kind) != (b"glTF", 2, b"JSON", b"BIN\0") or size != path.stat().st_size:
        raise ValueError("Unsupported metric GLB")
    if any(any(key in node for key in ("matrix", "rotation", "scale", "translation")) for node in doc["nodes"]):
        raise ValueError("The King's Hall GLB is expected to have identity node transforms")
    primitive, = doc["meshes"][0]["primitives"]

    def view(index):
        info = doc["bufferViews"][index]
        return memoryview(payload)[info["byteOffset"]:info["byteOffset"] + info["byteLength"]]

    def array(index, dtype, columns):
        entry = doc["accessors"][index]
        raw = np.frombuffer(view(entry["bufferView"]), dtype=dtype, offset=entry.get("byteOffset", 0))
        return raw[:entry["count"] * columns].reshape((-1, columns)).copy()

    points = array(primitive["attributes"]["POSITION"], "<f4", 3)
    uv = array(primitive["attributes"]["TEXCOORD_0"], "<f4", 2)
    faces = array(primitive["indices"], "<u4", 1).reshape((-1, 3)).astype("i4")
    image, = doc["images"]
    return points, faces, uv, bytes(view(image["bufferView"]))


def detour(path):
    """Read the single-tile Detour v7 base polygons from the upstream MSET v1."""
    content = path.read_bytes()
    magic, version, tiles = struct.unpack_from("<4sII", content)
    tile_ref, tile_bytes = struct.unpack_from("<II", content, 40)
    header = struct.unpack_from("<4s14i10f", content, 48)
    if (magic, version, tiles, header[0], header[1]) != (b"TESM", 1, 1, b"VAND", 7):
        raise ValueError("Expected upstream single-tile Detour v7 base polygons")
    if not tile_ref or tile_bytes + 48 != len(content):
        raise ValueError("Invalid navmesh tile size")
    count, verts = header[6:8]
    points = np.frombuffer(content, "<f4", 3 * verts, offset=148).reshape((-1, 3))
    # Right-handed Habitat (x, y up, z) -> native scan (x, -z, y up).
    points = points[:, [0, 2, 1]] * [1., -1., 1.]
    offset = 148 + 12 * verts
    faces = []
    for i in range(count):
        poly = struct.unpack_from("<I13H2B", content, offset + 32 * i)
        size = poly[-2]
        if not 3 <= size <= 6 or max(poly[1:1 + size]) >= verts:
            raise ValueError("Unexpected Detour polygon vertex count")
        if poly[-1] >> 6 == 0:
            faces.extend((poly[1], poly[j], poly[j + 1]) for j in range(2, size))
    return points, np.asarray(faces)


@njit
def raster_polygon(vertices, faces, origin, cell, nav):
    for f in faces:
        a, b, c = vertices[f]
        lo = np.floor((np.minimum(np.minimum(a, b), c)[:2] - origin) / cell).astype(np.int64)
        hi = np.floor((np.maximum(np.maximum(a, b), c)[:2] - origin) / cell).astype(np.int64)
        ab, ac = b - a, c - a
        determinant = ab[0] * ac[1] - ab[1] * ac[0]
        if abs(determinant) < 1e-10:
            continue
        for i in range(max(0, lo[0]), min(nav.shape[0] - 1, hi[0]) + 1):
            x = origin[0] + (i + .5) * cell
            for j in range(max(0, lo[1]), min(nav.shape[1] - 1, hi[1]) + 1):
                y = origin[1] + (j + .5) * cell
                u = ((x - a[0]) * ac[1] - (y - a[1]) * ac[0]) / determinant
                v = (ab[0] * (y - a[1]) - ab[1] * (x - a[0])) / determinant
                if min(u, v, 1 - u - v) >= -1e-9:
                    z = a[2] + u * ab[2] + v * ac[2]
                    if np.isnan(nav[i, j]) or abs(z) < abs(nav[i, j]):
                        nav[i, j] = z


@njit
def raster_bounds(points, faces, origin, cell, mask):
    for f in faces:
        a, b, c = points[f]
        lo = np.floor((np.minimum(np.minimum(a, b), c)[:2] - origin) / cell).astype(np.int64)
        hi = np.floor((np.maximum(np.maximum(a, b), c)[:2] - origin) / cell).astype(np.int64)
        for i in range(max(0, lo[0]), min(mask.shape[0] - 1, hi[0]) + 1):
            for j in range(max(0, lo[1]), min(mask.shape[1] - 1, hi[1]) + 1):
                mask[i, j] = True


def read_floor(scene, centers, z_nav, cell):
    z_values, slope_values = [], []
    for dx, dy in ((0., 0.), (-.45, -.45), (-.45, .45), (.45, -.45), (.45, .45)):
        rays = np.column_stack((centers + cell * np.array([dx, dy]), z_nav + .22,
                                np.zeros((len(centers), 2)), np.full(len(centers), -1.)))
        result = scene.cast_rays(o3d.core.Tensor(rays.astype("f4")), nthreads=4)
        hit = z_nav + .22 - result["t_hit"].numpy()
        normal = result["primitive_normals"].numpy()[:, 2]
        slope = np.degrees(np.arccos(np.clip(normal, 0., 1.)))
        z_values.append(hit)
        slope_values.append(slope)
    return np.asarray(z_values), np.asarray(slope_values)


def run(args):
    args.output.mkdir()
    points, faces, uv, image = glb(args.glb)
    nav_points, nav_faces = detour(args.navmesh)
    cfg = json.loads(args.config.read_text())
    cell = cfg["resolution_m"]
    origin = np.floor(points.min(axis=0)[:2] / cell) * cell - cell
    upper = np.ceil(points.max(axis=0)[:2] / cell) * cell + cell
    shape = tuple(np.rint((upper - origin) / cell).astype(int).tolist())
    nav = np.full(shape, np.nan)
    raster_polygon(nav_points, nav_faces, origin, cell, nav)
    domain = np.isfinite(nav) & (abs(nav) <= .24)
    centers = np.argwhere(domain) * cell + origin + cell / 2
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.core.Tensor(points), o3d.core.Tensor(faces.astype("u4")))
    floor, slope = read_floor(scene, centers, nav[domain], cell)
    finite = np.all(np.isfinite(floor), axis=0)
    supported = np.zeros(shape, dtype=bool)
    accept = (finite & (np.max(slope, axis=0) <= cfg["max_floor_slope_deg"]))
    finite_indices = np.flatnonzero(finite)
    accept[finite_indices] &= (np.ptp(floor[:, finite], axis=0) <= cfg["max_height_variation_inside_cell_m"])
    accept &= np.all(abs(floor) <= cfg["floor_range_m"], axis=0)
    supported[domain] = accept
    floor_z = np.full(shape, np.nan)
    floor_z[domain] = np.where(accept, floor[0], np.nan)
    floor_slope = np.full(shape, np.nan)
    floor_slope[domain] = np.where(accept, np.max(slope, axis=0), np.nan)
    tri_z = points[faces, 2]
    tri = points[faces]
    face_normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    face_length = np.linalg.norm(face_normal, axis=1)
    upward = face_normal[:, 2] > np.cos(np.deg2rad(cfg["max_floor_slope_deg"])) * face_length
    in_floor = (abs(tri_z) <= cfg["floor_range_m"]).all(axis=1) & upward
    # Scan triangles intersecting any part of the vehicle height band are
    # conservatively blocked with their projected bounding boxes.
    obstacle = ((tri_z.max(axis=1) >= cfg["obstacle_lowest_z_m"]) &
                (tri_z.min(axis=1) <= cfg["obstacle_highest_z_m"]) & ~in_floor)
    blocked = np.zeros(shape, dtype=bool)
    raster_bounds(points, faces[obstacle], origin, cell, blocked)
    state = np.full(shape, -1, dtype="i1")
    state[supported & ~blocked] = 0
    state[blocked] = 1
    clearance = np.maximum(0., ndimage.distance_transform_edt(np.pad(state == 0, 1))[1:-1, 1:-1]
                           * cell - cell / np.sqrt(2)) - cfg["radius_m"]
    allowed = (state == 0) & (clearance >= cfg["min_margin_m"] + cfg["planning_reserve_m"])
    labels, _ = ndimage.label(allowed)
    np.savez_compressed(args.output / "conservative_navigation_map.npz", state_2d=state, grid_origin_m=origin,
                        resolution_m=cell, envelope_radius_m=cfg["radius_m"], min_margin_m=cfg["min_margin_m"],
                        center_clearance_m=clearance, center_allowed=allowed, components=labels)
    np.savez_compressed(args.output / "observed_scan_map.npz", state_2d=state, grid_origin_m=origin,
                        resolution_m=cell, measured_floor_supported=supported, floor_z_m=floor_z,
                        floor_slope_deg=floor_slope, projected_obstacle=blocked, navmesh_z_m=nav)
    np.savez_compressed(args.output / "scan_geometry.npz", vertices=points, faces=faces, uv=uv,
                        physical_floor_faces=faces[in_floor & (face_length > 1e-10)],
                        physical_obstacle_faces=faces[obstacle & (face_length > 1e-10)])
    (args.output / "scan_texture.jpg").write_bytes(image)

    def digest(path):
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()

    record = {"scan": str(args.glb), "navigation_mesh": str(args.navmesh),
              "input_sha256": {p.name: digest(p) for p in (args.glb, args.navmesh, args.config)},
              "units": "m", "scan_frame": "right-handed Z-up identity", "habitat_to_scan_axis": "(x,-z,y)",
              "vertices": len(points), "triangles": len(faces), "bounds_m": [points.min(0).tolist(), points.max(0).tolist()],
              "floor_physical_triangles": int(in_floor.sum()), "obstacle_physical_triangles": int(obstacle.sum()),
              "navmesh_vertices": len(nav_points), "navmesh_triangles": len(nav_faces),
              "navmesh_xy_cells_near_main_floor": int(domain.sum()), "support_cells": int(supported.sum()),
              "state_counts": {str(i): int((state == i).sum()) for i in (-1, 0, 1)},
              "center_components": sorted(np.bincount(labels.ravel())[1:].tolist(), reverse=True), "config": cfg}
    (args.output / "map_summary.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("glb", "navmesh", "config", "output"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
