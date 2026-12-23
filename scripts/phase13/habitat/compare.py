"""Bake and query Habitat-GS navigation from the original Fly2Twin collision USD."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np


FRAME = "Z_UP_m"
HABITAT_FRAME = "Y_UP_m"
# Proper right-handed rotation by -90 degrees around the world X axis.
HABITAT_FROM_WORLD = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
COLLISION_PRIMS = (
    "/World/Collision/Floor",
    "/World/Collision/MeasuredObstacles",
)
MAX_VERTICAL_SNAP_M = 0.02
MAX_DIRECT_LATERAL_ERROR_M = 0.01


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def triangle_mesh(usd, destination):
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd))
    if not stage or UsdGeom.GetStageUpAxis(stage) != "Z" or UsdGeom.GetStageMetersPerUnit(stage) != 1:
        raise ValueError(f"Expected metric Z-up collision USD at {usd}")

    vertices, triangles = [], []
    records = {}
    offset = 0
    time = Usd.TimeCode.Default()
    for name in COLLISION_PRIMS:
        mesh = UsdGeom.Mesh.Get(stage, name)
        if not mesh or not mesh.GetPrim().HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError(f"Missing USD collision mesh {name} in {usd}")
        if not UsdPhysics.CollisionAPI(mesh.GetPrim()).GetCollisionEnabledAttr().Get(time):
            raise ValueError(f"Collision disabled on {name}")
        points = np.asarray(mesh.GetPointsAttr().Get(time), dtype=float)
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(time), dtype=int)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(time))
        if (points.ndim != 2 or points.shape[1] != 3 or not len(points) or
                not len(counts) or not np.all(counts == 3) or len(faces) != 3 * len(counts) or
                faces.min() < 0 or faces.max() >= len(points)):
            raise ValueError(f"Expected valid triangles in {name}")
        world_from_mesh = np.asarray(mesh.ComputeLocalToWorldTransform(time), dtype=float).T
        linear = world_from_mesh[:3, :3]
        determinant = np.linalg.det(linear)
        if not np.isfinite(determinant) or determinant == 0:
            raise ValueError(f"Invalid world transform for {name}")
        points = points @ linear.T + world_from_mesh[:3, 3]
        if not np.isfinite(points).all():
            raise ValueError(f"Non-finite world coordinates in {name}")
        faces = faces.reshape(-1, 3)
        left_handed = mesh.GetOrientationAttr().Get(time) == UsdGeom.Tokens.leftHanded
        if left_handed != (determinant < 0):
            faces = faces[:, ::-1]
        vertices.append(points @ HABITAT_FROM_WORLD.T)
        triangles.append(faces + offset)
        offset += len(points)
        records[name] = {
            "vertices": len(points),
            "triangles": len(faces),
            "world_bounds_m": [points.min(0).tolist(), points.max(0).tolist()],
        }
    with destination.open("x") as stream:
        stream.write(f"{offset} {sum(len(faces) for faces in triangles)}\n")
        np.savetxt(stream, np.concatenate(vertices), fmt="%.9g")
        np.savetxt(stream, np.concatenate(triangles), fmt="%d")
    return records


def load_paths(path, split):
    document = json.loads(path.read_text())
    if document["schema_version"] != 1 or document["frame"] != FRAME:
        raise ValueError(f"Expected schema 1 and {FRAME} in {path}")
    selected, ids = [], set()
    for row in document["paths"]:
        if row["split"] != split:
            continue
        if not isinstance(row["id"], str) or not row["id"] or row["id"] in ids:
            raise ValueError("Expected unique nonempty path IDs")
        ids.add(row["id"])
        for key in ("start", "goal"):
            point = np.asarray(row[key], dtype=float)
            if point.shape != (3,) or not np.isfinite(point).all():
                raise ValueError(f"Invalid {key} in {row['id']}")
        selected.append(row)
    if not selected:
        raise ValueError(f"No {split} queries in {path}")
    return selected


def compare_paths(executable, navmesh, input_paths, split, output):
    paths = load_paths(input_paths, split)
    converted = []
    for item in paths:
        converted.append({
            "id": item["id"],
            **{key: (HABITAT_FROM_WORLD @ item[key]).tolist() for key in ("start", "goal")},
        })
    queries = output / "habitat_queries.json"
    raw = output / "habitat_results.json"
    save(queries, {
        "frame": HABITAT_FRAME,
        "vertical_tolerance_m": MAX_VERTICAL_SNAP_M,
        "paths": converted,
    })
    subprocess.run([executable, "query", navmesh, queries, raw], check=True)
    habitat = json.loads(raw.read_text())
    result = []
    for requested, row in zip(paths, habitat["paths"], strict=True):
        if requested["id"] != row["id"]:
            raise ValueError("Habitat returned mismatched query IDs")
        reachable = row["official_find_path"] and row["start_navigable"] and row["goal_navigable"]
        for key in ("snapped_start", "snapped_goal", "direct_step_endpoint"):
            if row[key] is not None:
                row[key] = (HABITAT_FROM_WORLD.T @ row[key]).tolist()
        vertices = np.asarray(row["official_waypoints"], dtype=float).reshape(-1, 3) @ HABITAT_FROM_WORLD
        geodesic = row["official_geodesic_distance_m"]
        if row["official_find_path"] and (
                len(vertices) < 2 or geodesic is None or
                not math.isclose(float(np.linalg.norm(np.diff(vertices, axis=0), axis=1).sum()),
                                 geodesic, rel_tol=1e-4, abs_tol=1e-5)):
            raise ValueError(f"Inconsistent official path length in {row['id']}")
        row["official_waypoints"] = vertices.tolist()
        direct = row["direct_step_endpoint"]
        delta = None if direct is None else np.asarray(direct) - requested["goal"]
        result.append(requested | row | {
            "reachable": reachable,
            "waypoints": vertices.tolist() if reachable else [],
            "length_m": geodesic if reachable else None,
            "direct_segment_reachable": bool(
                delta is not None and np.linalg.norm(delta[:2]) <= MAX_DIRECT_LATERAL_ERROR_M and
                abs(delta[2]) <= MAX_VERTICAL_SNAP_M
            ),
        })
    save(output / "paths.json", {
        "schema_version": 1, "frame": FRAME, "split": split,
        "path_policy": "official_find_path and both original endpoints pass isNavigable",
        "max_vertical_endpoint_delta_m": MAX_VERTICAL_SNAP_M,
        "max_direct_lateral_error_m": MAX_DIRECT_LATERAL_ERROR_M,
        "navmesh_area_m2": habitat["navigable_area_m2"],
        "island_count": habitat["island_count"],
        "paths": result,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nav", required=True, type=Path)
    parser.add_argument("--paths", required=True, type=Path)
    parser.add_argument("--split", choices=("dev", "confirm"), required=True)
    parser.add_argument("--out", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--collision-usd", type=Path)
    source.add_argument("--navmesh", type=Path, help="Reuse a NavMesh from a previous split")
    args = parser.parse_args()

    args.out.mkdir()
    begin = perf_counter()
    meshes = None
    bake_s = None
    if args.collision_usd:
        triangles = args.out / "triangles_y_up.txt"
        meshes = triangle_mesh(args.collision_usd, triangles)
        navmesh = args.out / "tum.navmesh"
        print(f"Exported collision triangles to {triangles}", flush=True)
        start = perf_counter()
        subprocess.run([args.nav, "build", triangles, navmesh], check=True)
        bake_s = perf_counter() - start
    else:
        navmesh = args.navmesh
    start = perf_counter()
    compare_paths(args.nav, navmesh, args.paths, args.split, args.out)
    save(args.out / "receipt.json", {
        "status": "PASS",
        "elapsed_s": perf_counter() - begin,
        "pathfinder_build_wall_s": bake_s,
        "pathfinder_query_wall_s": perf_counter() - start,
        "source_usd": str(args.collision_usd) if args.collision_usd else None,
        "source_usd_sha256": sha256(args.collision_usd) if args.collision_usd else None,
        "source_prims": meshes,
        "queries_sha256": sha256(args.paths),
        "navmesh": str(navmesh),
        "navmesh_sha256": sha256(navmesh),
        "nav_executable_sha256": sha256(args.nav),
        "habitat_from_world_rotation": HABITAT_FROM_WORLD.tolist(),
    })


if __name__ == "__main__":
    main()
