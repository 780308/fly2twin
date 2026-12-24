"""Original ICL geometry and pinhole sensor. The production camera is OpenCV c2w."""

from hashlib import sha256
import json
import re
import tarfile
from collections import deque

import numpy as np
import open3d as o3d

from .materials import MaterialSet


DEPTH_SCALE = 5000
BUILD_MIN, BUILD_MAX = .5, 6.
CAMERA_NEAR = .05
MESH = r"#declare living_room_(\w+)_\s*=\s*mesh2\s*\{(.*?)inside_vector"
SECTION = r"(vertex_vectors|uv_vectors|face_indices|uv_indices)\s*\{\s*(\d+)\s*,(.*?)\}"


def read_pov_meshes(source):
    """Read the publisher's already-triangulated PoseRay mesh2 and its per-corner UVs."""
    text = source.decode("ascii")
    result = {}
    for name, body in re.findall(MESH, text, flags=re.S):
        sections = {}
        for section, count, values in re.findall(SECTION, body, flags=re.S):
            data = np.array([value.split(",") for value in re.findall("<([^<>]*)>", values)],
                            dtype=np.int32 if section.endswith("indices") else np.float64)
            columns = 2 if section == "uv_vectors" else 3
            if data.shape != (int(count), columns) or not np.isfinite(data).all():
                raise ValueError(f"Invalid {section} on official mesh {name}")
            sections[section] = data
        vertices, indices = sections["vertex_vectors"], sections["face_indices"]
        if indices.min() < 0 or indices.max() >= len(vertices) or name in result:
            raise ValueError(f"Invalid official geometry indices: {name}")
        if name == "enclosure":
            uv = np.zeros((len(indices), 3, 2))
        else:
            uv_indices, uv_vectors = sections["uv_indices"], sections["uv_vectors"]
            if (uv_indices.shape != indices.shape or uv_indices.min() < 0
                    or uv_indices.max() >= len(uv_vectors)):
                raise ValueError(f"Invalid official UV indices: {name}")
            uv = uv_vectors[uv_indices]
        result[name] = (vertices, indices, uv.astype(np.float32))
    if len(result) != 43 or sum(len(i) for _, i, _ in result.values()) != 48794:
        raise ValueError("Expected all 43 published triangle meshes and 48,794 faces")
    return result


def read_world(path):
    matrix = np.asarray(json.loads(path.read_text())["world_from_global"], dtype=float)
    r = matrix[:3, :3]
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-10)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-8)
            or not np.isclose(np.linalg.det(r), -1, atol=1e-8)):
        raise ValueError("Expected the Phase XIII ICL metric world_from_global reflection")
    return matrix


def pixel_rays(k, width, height):
    y, x = np.mgrid[:height, :width]
    return (np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(k).T).astype(np.float32)


def tensor(array):
    return o3d.core.Tensor(np.ascontiguousarray(array, dtype=np.float32))


def metric_depth_png(z):
    valid = (z >= BUILD_MIN) & (z <= BUILD_MAX)
    return np.where(valid, np.rint(z * DEPTH_SCALE), 0).astype(np.uint16)


class Scene:
    def __init__(self, raw, archive, world, threads, color=True):
        self.world = read_world(world)
        self.threads = threads
        self.cast = o3d.t.geometry.RaycastingScene(nthreads=threads)
        self.corners = []
        self.uv = []
        self.names = []
        self.meshes = {}
        with tarfile.open(archive, mode="r:gz") as package:
            source = package.extractfile("living_room_POV_geom.inc").read()
            for name, (vertices, facets, uv) in read_pov_meshes(source).items():
                vertices = vertices @ self.world[:3, :3].T + self.world[:3, 3]
                # The global-to-world reflection reverses winding. Keep UV corner order in sync.
                order = [0, 2, 1]
                faces = facets[:, order]
                geometry = self.cast.add_triangles(tensor(vertices), o3d.core.Tensor(faces.astype(np.uint32)))
                if geometry != len(self.names):
                    raise RuntimeError("Unexpected Open3D geometry ID sequence")
                self.names.append(name)
                self.uv.append(uv[:, order])
                self.corners.append(vertices[faces])
                self.meshes[name] = (vertices, faces)
            self.materials = MaterialSet(raw, package, self.names) if color else None
        self.corners = np.concatenate(self.corners)
        self.lower = self.corners.min(axis=1)
        self.upper = self.corners.max(axis=1)
        self.identity = {
            "geometry_sha256": sha256(source).hexdigest(),
            "meshes": len(self.names),
            "triangles": len(self.corners),
            "world_bounds_m": [self.lower.min(axis=0).tolist(), self.upper.max(axis=0).tolist()],
            "world_from_global": self.world.tolist(),
            "world_from_obj": (self.world @ np.diag([-1., 1., 1., 1.])).tolist(),
        }

    def render(self, rays, pose, reverse_v=False):
        directions = rays @ pose[:3, :3].astype(np.float32).T
        requests = np.concatenate((np.broadcast_to(pose[:3, 3], directions.shape), directions), axis=-1)
        hit = self.cast.cast_rays(tensor(requests), nthreads=self.threads)
        z = hit["t_hit"].numpy()
        valid = np.isfinite(z) & (z > 0)
        z = np.where(valid, z, np.float32(0))
        rgb = np.zeros((*z.shape, 3), np.uint8)
        geometry = hit["geometry_ids"].numpy()
        primitive = hit["primitive_ids"].numpy()
        bary = hit["primitive_uvs"].numpy()
        counts = {}
        for mesh in np.unique(geometry[valid]):
            key = valid & (geometry == mesh)
            indices = primitive[key]
            u, v = bary[key].T
            weights = np.stack((1 - u - v, u, v), axis=-1)
            uv = np.einsum("pi,pij->pj", weights, self.uv[mesh][indices])
            name = self.names[mesh]
            rgb[key] = self.materials.rgb8(name, uv, reverse_v)
            counts[name] = int(key.sum())
        return rgb, z, counts

    def inspect(self, k, width, height, poses):
        """Test the continuous near frustum and proximity to meshes, including between pixel rays."""
        x = np.array([-.5, width - .5, -.5, width - .5])
        y = np.array([-.5, -.5, height - .5, height - .5])
        frustum_rays = np.column_stack((x, y, np.ones(4))) @ np.linalg.inv(k).T
        uv_min, uv_max = frustum_rays[:, :2].min(axis=0), frustum_rays[:, :2].max(axis=0)
        normal = np.array([
            [0, 0, 1], [0, 0, -1], [1, 0, -uv_min[0]], [-1, 0, uv_max[0]],
            [0, 1, -uv_min[1]], [0, -1, uv_max[1]],
        ])
        offset = np.array([0, CAMERA_NEAR, 0, 0, 0, 0])
        centers = np.stack([p[:3, 3] for p in poses])
        nearest = self.cast.compute_distance(tensor(centers), nthreads=self.threads).numpy()
        probes = occupancy(self.meshes, centers, self.threads)
        rows = []
        for pose, center, distance, interior in zip(poses, centers, nearest, probes, strict=True):
            extremes = frustum_rays @ pose[:3, :3].T * CAMERA_NEAR
            lo = center + np.minimum(extremes.min(axis=0), 0)
            hi = center + np.maximum(extremes.max(axis=0), 0)
            candidate = np.all((self.upper >= lo) & (self.lower <= hi), axis=1)
            triangles = (self.corners[candidate] - center) @ pose[:3, :3]
            count = sum(intersects_polyhedron(t, normal, offset) for t in triangles)
            rows.append({
                "center_clearance_m": float(distance), "near_frustum_intersections": int(count),
                "inside_closed_components": interior,
                "status": "PASS" if distance >= CAMERA_NEAR and count == 0 and not interior else "REJECT",
            })
        return rows


def intersects_polyhedron(triangle, normals, offsets):
    """Clip a triangle against the inward-facing planes of a convex volume."""
    polygon = triangle
    for normal, offset in zip(normals, offsets, strict=True):
        distance = polygon @ normal + offset
        within = distance >= -1e-10
        if within.all():
            continue
        if not within.any():
            return False
        clipped = []
        for i, point in enumerate(polygon):
            j = (i + 1) % len(polygon)
            if within[i]:
                clipped.append(point)
            if within[i] != within[j]:
                alpha = distance[i] / (distance[i] - distance[j])
                clipped.append(point + (polygon[j] - point) * alpha)
        polygon = np.asarray(clipped)
    return True


def closed_components(faces):
    """Return only edge-connected components with exactly two faces at every edge."""
    edge_faces = {}
    for index, (a, b, c) in enumerate(faces.tolist()):
        for edge in ((a, b), (b, c), (c, a)):
            edge_faces.setdefault(tuple(sorted(edge)), []).append(index)
    neighbors = [[] for _ in faces]
    manifold = np.ones(len(faces), dtype=bool)
    for sharing in edge_faces.values():
        a, *tail = sharing
        if len(sharing) != 2:
            manifold[sharing] = False
        for b in tail:
            neighbors[a].append(b)
            neighbors[b].append(a)
    visited = set()
    for i in range(len(faces)):
        if i in visited:
            continue
        component = [i]
        visited.add(i)
        pending = deque([i])
        while pending:
            a = pending.popleft()
            for b in neighbors[a]:
                if b not in visited:
                    visited.add(b)
                    component.append(b)
                    pending.append(b)
        if manifold[component].all():
            yield faces[component]


def occupancy(meshes, centers, threads):
    results = [[] for _ in centers]
    for name, (vertices, faces) in meshes.items():
        possible = np.all((centers > vertices.min(axis=0)) & (centers < vertices.max(axis=0)), axis=1)
        if not possible.any():
            continue
        for number, component in enumerate(closed_components(faces)):
            xyz = vertices[np.unique(component)]
            candidate = np.flatnonzero(np.all((centers > xyz.min(axis=0)) & (centers < xyz.max(axis=0)), axis=1))
            if not len(candidate):
                continue
            obj = o3d.t.geometry.RaycastingScene(nthreads=threads)
            obj.add_triangles(tensor(vertices), o3d.core.Tensor(component.astype(np.uint32)))
            inside = obj.compute_occupancy(tensor(centers[candidate]), nthreads=threads, nsamples=3).numpy()
            for index in candidate[inside == 1]:
                results[index].append(f"{name}/{number}")
    return results
