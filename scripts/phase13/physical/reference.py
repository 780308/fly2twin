"""Independent ICL OBJ evaluation using a published coordinate convention and RGB-D cross-check."""

from collections import Counter
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import shapely as shp

from .evaluate import RADII, load, query_split
from .freeze import MAX_SLOPE, digest, write_frozen
from .geometry import SurfaceChecker, normal_slopes


MIN_COVERAGE = .8
MAX_P50 = .04
MAX_P90 = .15
FLOOR_ANCHOR = .10
COPLANAR_TOLERANCE = .0001
DEPTH_UNITS_PER_M = 5000


def obj_triangles(obj):
    """Read OBJ geometry without material dependencies or dropping polygon faces."""
    vertices, source_faces, materials = [], [], []
    arities = Counter()
    material = ""
    with obj.open() as stream:
        for line in stream:
            fields = line.split("#", 1)[0].split()
            if not fields:
                continue
            if fields[0] == "v":
                vertices.append([float(value) for value in fields[1:4]])
            if fields[0] == "usemtl":
                material = " ".join(fields[1:])
            if fields[0] == "f":
                signed = [int(value.split("/", 1)[0]) for value in fields[1:]]
                if 0 in signed:
                    raise ValueError(f"OBJ vertex indices are one-based: {obj}")
                source_faces.append([value - 1 if value > 0 else len(vertices) + value for value in signed])
                arities[len(signed)] += 1
                materials.append(material)
    vertices = np.array(vertices, dtype=float)
    triangles = []
    face_ids = []
    alternate_projections = 0
    fan_triangulated = []
    nonarea = 0
    for face_id, face in enumerate(source_faces):
        if len(face) < 3 or not all(0 <= vertex < len(vertices) for vertex in face):
            raise ValueError(f"Malformed OBJ face {face_id}: {obj}")
        if len(face) == 3:
            triangles.append(face)
            face_ids.append(face_id)
            continue
        xyz = vertices[face]
        normal = np.cross(xyz, np.roll(xyz, -1, axis=0)).sum(axis=0)
        for choice, axis in enumerate(np.argsort(-abs(normal))):
            xy = np.delete(xyz, axis, axis=1)
            outline = shp.Polygon(xy)
            if outline.is_valid and outline.area > 1e-14:
                alternate_projections += int(choice > 0)
                break
        else:
            # The source contains twisted quads. Keep their original vertices and
            # documented face order, using the first vertex as the fan origin.
            fans = [[face[0], a, b] for a, b in zip(face[1:-1], face[2:])]
            _, areas, _ = normal_slopes(vertices[fans])
            active = np.flatnonzero(areas > 1e-14)
            if len(active):
                fan_triangulated.append({"source_face": face_id, "material": materials[face_id],
                                         "triangles": len(active)})
                triangles.extend(fans[i] for i in active)
                face_ids.extend([face_id] * len(active))
            else:
                nonarea += 1
            continue
        by_xy = dict(zip(map(tuple, xy), face))
        same_orientation = bool(shp.is_ccw(outline.exterior))
        for facet in shp.get_parts(shp.constrained_delaunay_triangles(outline)):
            indices = [by_xy[tuple(point)] for point in shp.get_coordinates(facet.exterior)[:3]]
            if bool(shp.is_ccw(facet.exterior)) != same_orientation:
                indices[1], indices[2] = indices[2], indices[1]
            triangles.append(indices)
            face_ids.append(face_id)
    info = {"source_polygon_sizes": dict(sorted(arities.items())), "zero_area_polygons": nonarea,
            "alternate_projections": alternate_projections, "fan_triangulated_non_simple_faces": fan_triangulated,
            "source_room_floor_polygons": materials.count("room_floor"),
            "triangulated_room_floor_faces": sum(materials[i] == "room_floor" for i in face_ids),
            "obj_import": "Original OBJ vertices and constrained triangulation of polygon faces; material pixels unused"}
    return vertices, np.asarray(triangles, dtype=int), info


def basis_matrix(value):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-9):
        raise ValueError("Expected a finite 4x4 affine transform")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-8):
        raise ValueError("Expected metric preserving rotation or axis reflection")
    return matrix


def read_reference(obj, transform, obj_basis=None):
    metadata = load(transform)
    source_frame = load(obj_basis) if obj_basis else {"global_from_obj": np.eye(4), "source": "Shared global and OBJ axes"}
    world_from_global = basis_matrix(metadata["world_from_global"])
    global_from_obj = basis_matrix(source_frame["global_from_obj"])
    matrix = world_from_global @ global_from_obj
    rotation = matrix[:3, :3]
    determinant = float(np.linalg.det(rotation))
    vertices, faces, import_info = obj_triangles(obj)
    if not vertices.size or not faces.size or not np.isfinite(vertices).all():
        raise ValueError(f"Unable to read finite ICL surface geometry: {obj}")
    world = vertices @ rotation.T + matrix[:3, 3]
    if determinant < 0:
        faces = faces[:, [0, 2, 1]]
    receipt = {"obj_source": str(obj), "obj_sha256": digest(obj), "vertices": len(world), "triangles": len(faces),
               "world_from_global": world_from_global.tolist(), "world_from_obj": matrix.tolist(),
               "global_from_obj": global_from_obj.tolist(), "obj_basis_source": source_frame["source"],
               "obj_basis_sha256": digest(obj_basis) if obj_basis else None, "determinant": determinant, "units": "m",
               "world_transform_source": metadata.get("source"), "world_transform_sha256": digest(transform),
               "obj_bounds": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
               "world_bounds_m": [world.min(axis=0).tolist(), world.max(axis=0).tolist()]}
    return world, faces, receipt | import_info


def support_reference(triangles):
    normals, area_twice, slopes = normal_slopes(triangles)
    height_m = triangles[..., 2]
    candidates = np.flatnonzero((slopes <= MAX_SLOPE) & (abs(height_m.mean(axis=1)) <= FLOOR_ANCHOR))
    if not len(candidates):
        return np.zeros(len(triangles), dtype=bool), {"status": "NO_NEAR_GROUND_SURFACE"}
    anchor = int(candidates[np.argmax(area_twice[candidates])])
    unit_normal = normals[anchor] / area_twice[anchor]
    if unit_normal[2] < 0:
        unit_normal *= -1
    plane_offset = float(-unit_normal @ triangles[anchor, 0])
    on_plane = (abs(triangles @ unit_normal + plane_offset).max(axis=1) <= COPLANAR_TOLERANCE) & (area_twice > 0)
    z = height_m[on_plane]
    return on_plane, {"status": "PASS", "anchor_triangle": anchor, "support_triangles": int(on_plane.sum()),
                      "projected_area_m2": float(abs(normals[on_plane, 2]).sum() / 2),
                      "support_height_world_m": [float(z.min()), float(np.median(z)), float(z.max())],
                      "world_plane": [*unit_normal, plane_offset], "world_slope_deg": float(slopes[anchor]),
                      "selection": "Largest near-ground horizontal triangle and its coplanar neighbors"}


def calibrate(world, faces, run):
    import open3d as o3d
    from PIL import Image

    run = run.resolve(strict=True)
    run_spec = run / "run.json"
    survey = run / "survey/survey.npz"
    roster_path = run / "survey/frames.csv"
    manifest = load(run_spec)
    raw = Path(manifest["raw"]).resolve(strict=True)
    with roster_path.open(newline="") as stream:
        roster = list(csv.DictReader(stream))
    with np.load(survey, allow_pickle=False) as survey_data:
        intrinsics = survey_data["K"]
        c2w = survey_data["depth_c2w"]
        train = survey_data["train"]
    if train.dtype == bool:
        train = np.flatnonzero(train)
    if train.ndim != 1 or len(train) == 0 or len(roster) != len(c2w) or (train < 0).any() or (train >= len(roster)).any():
        raise ValueError("Cannot match construction-only depth rows with survey pose arrays")
    selected = np.unique(train[np.linspace(0, len(train) - 1, num=min(3, len(train)), dtype=int)])
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    scene.add_triangles(o3d.core.Tensor(world, dtype=o3d.core.Dtype.Float32),
                        o3d.core.Tensor(faces, dtype=o3d.core.Dtype.UInt32))
    results = []
    for index in selected:
        depth_path = (raw / roster[index]["depth"]).resolve(strict=True)
        if not depth_path.is_relative_to(raw):
            raise ValueError(f"Depth path leaves construction raw root: {depth_path}")
        with Image.open(depth_path) as image:
            depth = np.asarray(image, dtype=float) / DEPTH_UNITS_PER_M
        h, w = depth.shape
        pixel_x = np.linspace(8, w - 9, 32, dtype=int)
        pixel_y = np.linspace(8, h - 9, 24, dtype=int)
        y, x = np.meshgrid(pixel_y, pixel_x, indexing="ij")
        measured = depth[y, x].ravel()
        rays_camera = np.c_[x.ravel(), y.ravel(), np.ones(x.size)] @ np.linalg.inv(intrinsics).T
        pose = c2w[index]
        rays_world = np.c_[np.broadcast_to(pose[:3, 3], (x.size, 3)), rays_camera @ pose[:3, :3].T]
        casters = o3d.core.Tensor(rays_world, dtype=o3d.core.Dtype.Float32)
        predicted = scene.cast_rays(casters, nthreads=1)["t_hit"].numpy()
        valid = (measured > 0) & np.isfinite(measured)
        paired = valid & np.isfinite(predicted)
        error = abs(measured[paired] - predicted[paired])
        radial_error = abs(measured[paired] - predicted[paired] * np.linalg.norm(rays_camera[paired], axis=1))
        p50, p90 = np.quantile(error, [.5, .9]).tolist() if len(error) else (None, None)
        coverage = float(paired.sum() / valid.sum()) if valid.any() else 0.
        passed = coverage >= MIN_COVERAGE and p50 <= MAX_P50 and p90 <= MAX_P90
        results.append({"construction_row": int(index), "depth": str(depth_path.relative_to(raw)),
                        "depth_sha256": digest(depth_path), "depth_camera_to_world": pose.tolist(),
                        "tested_pixels": len(valid), "valid_measured_pixels": int(valid.sum()),
                        "paired_pixels": int(paired.sum()), "coverage": coverage, "optical_z_abs_error_p50_m": p50,
                        "optical_z_abs_error_p90_m": p90,
                        "radial_depth_abs_error_p50_m_for_diagnosis": float(np.median(radial_error)) if len(radial_error) else None,
                        "status": "PASS" if passed else "FAIL"})
    return {"status": "PASS" if all(row["status"] == "PASS" for row in results) else "FAIL", "frames": results,
            "minimum_coverage": MIN_COVERAGE, "maximum_optical_z_abs_error_p50_m": MAX_P50,
            "maximum_optical_z_abs_error_p90_m": MAX_P90, "depth_png_units_per_m": DEPTH_UNITS_PER_M,
            "K": intrinsics.tolist(), "construction_survey_sha256": digest(survey), "construction_roster_sha256": digest(roster_path)}


def reference(queries, obj, transform, calibration_run, out, split, obj_basis=None):
    started = perf_counter()
    _, frozen = query_split(queries, split)
    world, faces, receipt = read_reference(obj, transform, obj_basis)
    triangles = world[faces]
    ground, terrain = support_reference(triangles)
    calibration = calibrate(world, faces, calibration_run)
    valid = terrain["status"] == calibration["status"] == "PASS"
    rows = []
    if valid:
        surface = SurfaceChecker(triangles[ground], triangles[~ground])
        for query in frozen:
            joined = [query["start"], query["goal"]]
            rows.append(query | {"reference": {name: surface.sweep(joined, radius) | {"execution": "EXECUTED"}
                                               for name, radius in RADII.items()}})
    else:
        for query in frozen:
            rows.append(query | {"reference": {name: {"status": "UNKNOWN", "execution": "REFERENCE_REGISTRATION_FAILED"}
                                               for name in RADII}})
    record = {"schema_version": 1, "frame": "Z_UP_m", "split": split, "queries_sha256": digest(queries),
              "status": "EXECUTED" if valid else "REFERENCE_REGISTRATION_FAILED", "reference_source": receipt,
              "coordinate_cross_check": calibration, "reference_ground": terrain, "paths": rows,
              "seconds": perf_counter() - started}
    write_frozen(out, record)
    print(json.dumps({"status": record["status"], "output": str(out), "coordinate_cross_check": calibration,
                      "reference_ground": terrain, "seconds": record["seconds"]}))
    return valid
