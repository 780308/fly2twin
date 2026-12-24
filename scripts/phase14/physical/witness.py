"""Post-score surface and support audit for one public regression path."""

from collections import Counter
from time import perf_counter

import numpy as np

from .common import RADII, digest, load, read_manifest, write_frozen


def segment_first_hit(origin, direction, length, triangles):
    """Float64, two-sided finite Möller–Trumbore test over original triangles."""
    a, b, c = triangles.transpose(1, 0, 2)
    e1, e2 = b - a, c - a
    cross = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, cross)
    active = abs(det) > 1e-10
    inverse = np.divide(1., det, out=np.zeros_like(det), where=active)
    tvec = origin - a
    u = np.einsum("ij,ij->i", tvec, cross) * inverse
    q = np.cross(tvec, e1)
    v = (q @ direction) * inverse
    distance = np.einsum("ij,ij->i", e2, q) * inverse
    positive = active & (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8) & (distance >= 0) & (distance <= length)
    if not positive.any():
        return None
    nearest = int(np.argmin(np.where(positive, distance, np.inf)))
    return nearest, float(distance[nearest])


def original_obj_faces(obj, vertex_indices):
    wanted = set(vertex_indices)
    face_number = vertex_count = 0
    material = group = None
    matches = []
    with obj.open() as stream:
        for line in stream:
            fields = line.split("#", 1)[0].split()
            if not fields:
                continue
            tag, *items = fields
            if tag == "v":
                vertex_count += 1
            elif tag == "usemtl":
                material = " ".join(items)
            elif tag in ("o", "g"):
                group = " ".join(items)
            elif tag == "f":
                face_integer = [int(item.split("/", 1)[0]) for item in items]
                candidates = {i - 1 if i > 0 else vertex_count + i for i in face_integer}
                if wanted <= candidates:
                    matches.append({"source_face_zero_based": face_number, "material": material, "group": group,
                                    "source_polygon_vertices": len(face_integer)})
                face_number += 1
    return matches


def reference_points(reference, path, obj, world, basis, out):
    from scripts.phase13.physical.reference import read_reference, support_reference

    start = perf_counter()
    doc = load(reference)
    if doc["split"] != "regression" or doc["status"] != "PASS":
        raise ValueError("Only a previously adjudicated public regression may supply witness geometry")
    row, = [row for row in doc["paths"] if row["id"] == path]
    if not all(row["reference"][name]["status"] == "BLOCKED" for name in RADII):
        raise ValueError("Expected a collision under both frozen radii")
    vertices, faces, identity = read_reference(obj, world, basis)
    for field in ("obj_sha256", "world_transform_sha256", "obj_basis_sha256"):
        if identity[field] != doc["reference_source"][field]:
            raise ValueError(f"Witness uses a different independent OBJ registration: {field}")
    all_tri = vertices[faces]
    ground, _ = support_reference(all_tri)
    obstacles = all_tri[~ground]
    old_witness = row["reference"]["body"]["nearest_triangle"]
    xyz = np.asarray([row["start"], row["goal"]])
    ray_length = float(np.linalg.norm(xyz[1] - xyz[0]))
    direction = (xyz[1] - xyz[0]) / ray_length
    cross_track = np.cross(direction, [0, 0, 1.])
    local = (obstacles.max(axis=1) >= xyz.min(axis=0) - [.06, .06, .02]).all(axis=1)
    local &= (obstacles.min(axis=1) <= xyz.max(axis=0) + [.06, .06, .20]).all(axis=1)
    indices = np.flatnonzero(local)
    points = []
    for offset in (-.05, -.025, 0., .025, .05):
        for height in (np.arange(1, 38) * .005):
            origin = xyz[0] + offset * cross_track + [0., 0., height]
            hit = segment_first_hit(origin, direction, ray_length, obstacles[indices])
            if hit is None:
                continue
            index, distance = hit
            point = origin + distance * direction
            if np.linalg.norm(point[:2] - old_witness["surface_xy_m"]) > .06:
                continue
            points.append({"world_xyz_m": point.tolist(), "origin_xyz_m": origin.tolist(), "offset_m": offset,
                           "segment_hit_m": distance, "obstacle_triangle": int(indices[index])})
    if not points:
        raise ValueError("Independent original triangles did not reproduce the fixed-path intersection")
    exact = obstacles[old_witness["obstacle_triangle"]]
    original = original_obj_faces(obj, faces[~ground][old_witness["obstacle_triangle"]])
    write_frozen(out / "witness.json", {"path_id": path, "split": "regression", "start": row["start"], "goal": row["goal"],
        "reference_sha256": digest(reference), "ref_sweep_witness": old_witness, "ref_triangle_vertices_m": exact.tolist(),
        "original_obj_faces": original,
        "ref_triangle_z_range_m": [float(exact[:, 2].min()), float(exact[:, 2].max())],
        "ray_direction_world": direction.tolist(), "segment_length_m": ray_length, "samples": points,
        "heights_grid_m": [.005, .185, .005], "lateral_offsets_m": [-.05, -.025, 0., .025, .05], "seconds": perf_counter() - start})


def depth_votes(manifest, k, poses, xyz):
    import cv2
    from scripts.phase13.support_audit import TOLS

    cv2.setNumThreads(1)
    pairs, by_height, states = {}, {}, Counter()
    for row, pose in zip(manifest["frames"], poses, strict=True):
        path = manifest["root"] / row["depth"]
        if digest(path) != row["sha256"]["depth"]:
            raise ValueError(f"Changed producing depth bytes: {path}")
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None or image.dtype != np.uint16 or image.shape != (480, 640):
            raise ValueError(f"Invalid original RGB-D depth layout: {path}")
        local = (xyz - pose[:3, 3]) @ pose[:3, :3]
        z = local[:, 2]
        uv = local @ k.T
        valid_z = z > 0
        pixel = np.rint(np.divide(uv[:, :2], z[:, None], out=np.zeros_like(uv[:, :2]),
                                 where=valid_z[:, None])).astype(int)
        visible = valid_z & ((pixel >= 0) & (pixel < [640, 480])).all(axis=1)
        eligible = visible & (z >= .5) & (z <= 6.)
        u, v = pixel[eligible].T
        observed = image[v, u] / 5000.
        valid = (observed >= .5) & (observed <= 6.)
        for i, point in enumerate(np.flatnonzero(eligible)):
            if valid[i]:
                pairs.setdefault(int(point), []).append({"id": row["id"], "height_m": row["height_m"],
                    "pixel_uv": [int(u[i]), int(v[i])], "z_m": float(z[point]), "depth_m": float(observed[i]),
                    "delta_m": float(observed[i] - z[point])})
        counts = {"behind_or_outside": int((~visible).sum()), "visible_nearer_than_0_5m": int((visible & (z < .5)).sum()),
                  "visible_beyond_6m": int((visible & (z > 6.)).sum()), "depth_invalid": int((~valid).sum()),
                  "comparable": int(valid.sum())}
        if sum(counts.values()) != len(xyz):
            raise ValueError("Witness visibility counts do not partition all samples")
        states.update(counts)
        by_height.setdefault(str(row["height_m"]), Counter()).update(counts)
    return states, by_height, TOLS, pairs


def cast(triangles, origins, direction, length):
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    flat = triangles.reshape(-1, 3).astype("f4")
    faces = np.arange(len(flat), dtype="u4").reshape(-1, 3)
    scene.add_triangles(o3d.core.Tensor(flat), o3d.core.Tensor(faces))
    result = scene.cast_rays(o3d.core.Tensor(np.c_[origins, np.broadcast_to(direction, origins.shape)].astype("f4")), nthreads=2)
    ids = result["primitive_ids"].numpy()
    t = result["t_hit"].numpy()
    return [(int(i), float(d)) if 0 <= d <= length else None for i, d in zip(ids, t, strict=True)]


def trace(witness, manifest, tsdf, asset, out):
    from scripts.phase8.scene.build_room import open_tsdf
    from scripts.phase13.physical.freeze import ObservationMap
    from scripts.phase13.physical.geometry import mesh_triangles
    from scripts.phase13.physical.grid import GridChecker

    started = perf_counter()
    w = load(witness)
    if w["split"] != "regression":
        raise ValueError("Only an independently adjudicated public regression witness may be traced")
    data, k, poses = read_manifest(manifest)
    build = load(asset / "build.json")
    if (digest(manifest) != build["manifest_sha256"] or digest(tsdf) != build["fusion_inputs"]["registered_rgbd_tsdf.ply"]
            or any(digest(asset / name) != expected for name, expected in build["assets"].items())):
        raise ValueError("Trace inputs must be exactly those that generated the original decisions")
    data["root"] = manifest.parent
    xyz = np.asarray([row["world_xyz_m"] for row in w["samples"]])
    origins = np.asarray([row["origin_xyz_m"] for row in w["samples"]])
    direction = np.asarray(w["ray_direction_world"])
    states, by_height, tolerances, pairs = depth_votes(data, k, poses, xyz)
    tolerance_counts = {}
    for tol in tolerances:
        counts = Counter()
        for i in range(len(xyz)):
            observations = pairs.get(i, [])
            deltas = np.asarray([row["delta_m"] for row in observations])
            support = abs(deltas) <= tol
            free = deltas > tol
            occluded = deltas < -tol
            counts.update({"support_votes": int(support.sum()), "free_votes": int(free.sum()), "occluded_votes": int(occluded.sum()),
                "points_any_support": int(support.any()), "points_at_least_3_supports": int(support.sum() >= 3),
                "points_at_least_3_free_without_support": int(free.sum() >= 3 and not support.any())})
        tolerance_counts[str(tol)] = dict(counts)
    points, _, _, faces = open_tsdf(tsdf)
    triangles = points[faces]
    floor, obstacles, _ = mesh_triangles(asset / "measured_collision.usdc")
    length = w["segment_length_m"]
    fused_hits = cast(triangles, origins, direction, length)
    loaded_hits = cast(obstacles, origins, direction, length)
    grid = GridChecker(ObservationMap.read(asset / "map/observed_free_map.npz"))
    paths = [w["start"], w["goal"]]
    strict_path = asset / "strict/observed_free_map.npz"
    with np.load(strict_path, allow_pickle=False) as strict:
        origin, cell = strict["grid_origin_m"], float(strict["resolution_m"])
        voxels = np.floor((xyz - origin) / cell).astype(int)
        ledger = {}
        for i, j, k_z in np.unique(voxels, axis=0):
            state = {key: int(strict[key][i, j, k_z]) for key in ("state", "free_frames", "hit_frames")}
            lo_z = origin[2] + cell * k_z
            ledger[str((int(i), int(j), int(k_z)))] = state | {"z_bounds_m": [lo_z, lo_z + cell],
                "in_strict_body_band": bool(strict["body_band"][k_z]), "strict_column_state": int(strict["state_2d"][i, j]),
                "final_column_state": int(grid.grid.state[i, j]), "floor_evidence_frames": int(grid.grid.floor_frames[i, j])}
    ray_records = []
    for i, (target, fused, loaded) in enumerate(zip(w["samples"], fused_hits, loaded_hits, strict=True)):
        kept = None
        if fused is not None:
            tri = triangles[fused[0]]
            normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            area2 = np.linalg.norm(normal)
            upward = normal[2] >= np.cos(np.deg2rad(15)) * area2
            zs = tri[:, 2]
            near_floor = upward and (abs(zs) <= .05).all() and area2 > 1e-10
            kept = dict(near_floor=bool(near_floor), above_0_025m=bool(zs.max() > .025), below_0_25m=bool(zs.min() <= .25),
                        passed=bool(not near_floor and zs.max() > .025 and zs.min() <= .25 and area2 > 1e-10),
                        z_bounds_m=[float(zs.min()), float(zs.max())])
        ray_records.append(target | {"pre_filter_tsdf": fused, "pre_filter_triangle_gate": kept,
                                    "loaded_obstacle_usd": loaded, "strict_voxel": [int(k) for k in voxels[i]],
                                    "depth_votes": pairs.get(i, [])})
    ray_totals = {}
    for method, hits in (("pre_filter_tsdf", fused_hits), ("loaded_obstacle_usd", loaded_hits)):
        count = sum(hit is not None for hit in hits)
        exact = sum(hit is not None and abs(hit[1] - target["segment_hit_m"]) <= .025
                    for hit, target in zip(hits, w["samples"], strict=True))
        ray_totals[method] = {"path_hit": count, "within_0_025m_of_reference_hit": exact}
    write_frozen(out / "trace.json", {"arm": build["arm"], "path_id": w["path_id"], "witness_sha256": digest(witness),
        "build_sha256": digest(asset / "build.json"), "manifest_sha256": digest(manifest), "rays": len(xyz),
        "vote_recap": dict(states), "visibility_by_height_m": by_height, "tolerance_counts_m": tolerance_counts,
        "finite_ray_hits": ray_totals, "strict_map_sha256": digest(strict_path),
        "strict_voxels": ledger, "grid_checks": {name: grid.sweep(paths, value) for name, value in RADII.items()},
        "loaded_support_faces": len(floor), "samples": ray_records, "seconds": perf_counter() - started})
