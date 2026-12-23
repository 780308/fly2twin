"""Check frozen FR3 geometry identity and summarize a linked Recast trace."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import shapely as shp
from shapely.ops import nearest_points

from scripts.phase13.habitat.compare import HABITAT_FROM_WORLD, save, sha256, triangle_mesh
from scripts.phase13.physical.geometry import mesh_triangles


TARGETS = {"s4-13": 82615, "s4-04": 84379}


def csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def selected_cells(path, cells):
    with path.open() as stream:
        return [record for record in csv.DictReader(stream)
                if (int(record["x"]), int(record["z"])) in cells]


def stage_triangle_and_height(face, line):
    geometry = shp.Polygon(face[:, :2])
    center, obstacle = nearest_points(line, geometry)
    center = tuple(center.coords[0])
    obstacle = tuple(obstacle.coords[0])
    plane = np.linalg.solve(np.column_stack((face[:, :2], np.ones(3))), face[:, 2])
    elevation = float(plane @ (*obstacle, 1))
    return {"center": center, "obstacle": obstacle, "obstacle_z_m": elevation,
            "horizontal_distance_m": float(line.distance(geometry))}


def eroded_footprint(rows, line, config):
    # Footprint of retained 0–6 cm support spans close to the queried route.
    x = float(config["origin_x"]) + rows[:, 0] * float(config["cs"])
    y = -(float(config["origin_z"]) + rows[:, 1] * float(config["cs"]))
    dx = float(config["cs"])
    min_x, min_y, max_x, max_y = line.buffer(.25).bounds
    selected = ((rows[:, 2] <= 6) & (rows[:, 4] != 0) &
                (x + dx >= min_x) & (x <= max_x) & (y >= min_y) & (y - dx <= max_y))
    return shp.union_all(shp.box(x[selected], y[selected] - dx, x[selected] + dx, y[selected]))


def trace_polygons(rows, corridor):
    ids = [int(item) for item in corridor["corridor"].split("|")]
    return shp.union_all([shp.Polygon(rows[rows[:, 0] == p][:, [2, 4]] * [1, -1]) for p in ids])


def case_report(row, admission, primitive, floor_count, vertex, indices,
                obstacles, trace, grid, raster, merges, compact, polygons, corridors):
    global_face = floor_count + primitive
    face = obstacles[primitive]
    baked = vertex[indices[global_face]] @ HABITAT_FROM_WORLD
    if not np.array_equal(face, baked):
        raise ValueError(f"Reopened primitive {primitive} differs from the frozen bake")
    normal = np.cross(face[1] - face[0], face[2] - face[0])
    slope = math.degrees(math.acos(float(normal[2] / np.linalg.norm(normal))))
    reported = shp.LineString(np.asarray(row["waypoints"])[:, :2])
    original = shp.LineString(np.asarray([row["start"], row["goal"]])[:, :2])
    witnessed = [entry for entry in raster if int(entry["face"]) == global_face]
    cells = {(int(entry["x"]), int(entry["z"])) for entry in witnessed}
    stages = {file.stem: selected_cells(file, cells) for file in sorted(trace.glob("0[1-7]*.csv"))}
    requested_y_up = (np.array([row["start"], row["goal"]]) @ HABITAT_FROM_WORLD.T).ravel()
    goal_trace = [
        entry for entry in corridors
        if np.allclose(
            [float(entry[f"{position}_{axis}"]) for position in ("start", "goal") for axis in "xyz"],
            requested_y_up, atol=1e-6, rtol=0,
        )
    ]
    if len(goal_trace) != 1:
        raise ValueError(f"Expected one Detour corridor for {row['id']}")
    footprint = eroded_footprint(compact, reported, grid)
    triangle = shp.Polygon(face[:, :2])
    return {
        "id": row["id"],
        "primitive": primitive,
        "bake_face": global_face,
        "world_vertices_m": face.tolist(),
        "bake_vertices_m_y_up": vertex[indices[global_face]].tolist(),
        "face_slope_deg": slope,
        "closest_original": stage_triangle_and_height(face, original),
        "closest_reported_unbridged": stage_triangle_and_height(face, reported),
        "body_radius_m": 0.134,
        "horizontal_snap_m": [float(np.linalg.norm(
            np.asarray(row[f"snapped_{k}"])[:2] - np.asarray(row[k])[:2]))
            for k in ("start", "goal")],
        "path": row,
        "admission_body": admission["proposed_path_sweep"]["body"],
        "individual_face_raster": witnessed,
        "selected_raster_cell_replay": [r for r in merges if (int(r["x"]), int(r["z"])) in cells],
        "witness_spans_after_each_stage": stages,
        "detour": goal_trace[0],
        "triangle_distance_to_retained_low_grid_footprint_m": float(triangle.distance(footprint)),
        "triangle_distance_to_final_detour_corridor_m": float(triangle.distance(trace_polygons(polygons, goal_trace[0]))),
        "reported_xy_length_outside_retained_low_grid_m": float(reported.difference(footprint).length),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Phase 13 run root")
    parser.add_argument("out", type=Path, help="Diagnostic run containing trace_full")
    args = parser.parse_args()
    root, out = args.root, args.out
    original = root / "habitat/run_001/fr3_dev"
    scene = root / "fr3/run_001/A/scene/scene.usda"
    admission_file = root / "physical/admission_001/pass_01/fr3/dev/admission/admission.json"
    floor, obstacles, loaded = mesh_triangles(scene)
    trace = out / "trace_full"
    recreated = out / "reopened_triangles_y_up.txt"
    triangle_mesh(scene, recreated)
    frozen = original / "triangles_y_up.txt"
    if sha256(recreated) != sha256(frozen):
        raise ValueError("Re-exporting the actual A composition changed the frozen bake input")
    compared = {
        "triangles": (recreated, frozen),
        "navmesh": (out / "fr3_full_trace.navmesh", original / "tum.navmesh"),
        "queries": (out / "fr3_full_trace_paths.json", original / "habitat_results.json"),
    }
    for fresh, prior in compared.values():
        if sha256(fresh) != sha256(prior):
            raise ValueError(f"Frozen comparison changed: {prior}")
    with frozen.open() as stream:
        nvertices, nfaces = map(int, stream.readline().split())
        vertex = np.loadtxt(stream, max_rows=nvertices, dtype=np.float32)
        indices = np.loadtxt(stream, dtype=np.int32)
    if vertex.shape != (nvertices, 3) or indices.shape != (nfaces, 3) or nfaces != len(floor) + len(obstacles):
        raise ValueError("USD and Habitat counts do not agree")
    rows = {r["id"]: r for r in json.loads((original / "paths.json").read_text())["paths"]}
    admission = {r["id"]: r for r in json.loads(admission_file.read_text())["paths"]}
    grid = csv_rows(trace / "raster_config.csv")[0]
    raster = csv_rows(trace / "target_face_raster.csv")
    merges = csv_rows(trace / "target_cell_merges.csv")
    compact = np.loadtxt(trace / "06_erosion.csv", delimiter=",", skiprows=1, dtype=int)
    polygons = np.loadtxt(trace / "08_polygons.csv", delimiter=",", skiprows=1)
    corridors = csv_rows(trace / "10_detour_corridors.csv")
    save(out / "diagnostic.json", {
        "status": "PASS",
        "composed_collision": loaded,
        "admission_sha256": sha256(admission_file),
        "identical_replay_sha256": {key: sha256(pair[0]) for key, pair in compared.items()},
        "settings": {file.stem: csv_rows(file)[0] for file in sorted(trace.glob("*config.csv"))},
        "cases": [case_report(rows[id_], admission[id_], primitive, len(floor),
                              vertex, indices, obstacles, trace, grid, raster, merges,
                              compact, polygons, corridors) for id_, primitive in TARGETS.items()],
    })


if __name__ == "__main__":
    main()
