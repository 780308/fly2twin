"""Build a three-state metric grid and conservative triangle colliders from posed LiDAR returns."""

import argparse
import json
from pathlib import Path

from numba import njit
import numpy as np
from scipy import ndimage


RESOLUTION = 0.10
HIT_FRAMES = 2
FREE_FRAMES = 3
FLOOR_SEED_Z = -1.62
FLOOR_SEED_BAND = 0.13
FLOOR_SUPPORT_BAND = 0.08
FOOTPRINT_M = (0.32, 0.28, 0.42)
BODY_BOTTOM_M = 0.10
INFLATION_MARGIN_M = 0.05
UNKNOWN, FREE, OCCUPIED = -1, 0, 1


def fit_floor(points, packet):
    local = ((np.abs(points[:, 2] - FLOOR_SEED_Z) < FLOOR_SEED_BAND) &
             (points[:, 0] > -2) & (points[:, 0] < 14) &
             (points[:, 1] > -11) & (points[:, 1] < 3))
    # Fix a temporal test set before fitting. Coverage is also reported for every
    # spatial tile, to expose effects a whole-room residual can hide.
    test = packet // 50 % 5 == 4
    selected = points[local & ~test]
    rounded_xy = np.floor(selected[:, :2] / 0.30).astype("i4")
    _, index, inverse, count = np.unique(rounded_xy, return_index=True, return_inverse=True,
                                          return_counts=True, axis=0)
    median_xyz = np.zeros((len(index), 3))
    order = np.argsort(inverse, kind="stable")
    offset = 0
    for j, n in enumerate(count):
        median_xyz[j] = np.median(selected[order[offset:offset + n]], axis=0)
        offset += n
    samples = median_xyz[count >= 10]
    design = np.column_stack((samples[:, :2], np.ones(len(samples))))
    keep = np.ones(len(samples), dtype=bool)
    for _ in range(4):
        plane = np.linalg.lstsq(design[keep], samples[keep, 2], rcond=None)[0]
        keep = np.abs(samples[:, 2] - design @ plane) <= 0.06
    coeff = dict(slope_xy=plane[:2].tolist(), intercept_m=float(plane[2]),
                 normal_deviation_from_imu_up_deg=float(np.degrees(np.arctan(np.linalg.norm(plane[:2])))),
                 fit_tile_count=len(samples), inlier_tile_count=int(keep.sum()))
    for label, subset in (("train", points[local & ~test]), ("test", points[local & test])):
        error = np.abs(subset[:, 2] - (subset[:, :2] @ plane[:2] + plane[2]))
        coeff[label] = {"candidate_returns": len(error),
                        "residual_m_p50_p95_max": np.percentile(error, [50, 95, 100]).tolist(),
                        "support_8cm": int(np.count_nonzero(error <= FLOOR_SUPPORT_BAND))}
    return plane, coeff


@njit
def endpoint_evidence(endpoints, packets, shape, offset, resolution):
    counts = np.zeros(shape, dtype=np.uint16)
    last = np.full(shape, -1, dtype=np.int32)
    for i in range(len(endpoints)):
        x, y, z = np.floor((endpoints[i] - offset) / resolution).astype(np.int64)
        if 0 <= x < shape[0] and 0 <= y < shape[1] and 0 <= z < shape[2]:
            if last[x, y, z] != packets[i]:
                counts[x, y, z] += 1
                last[x, y, z] = packets[i]
    return counts


@njit
def floor_evidence(points, packets, floor_plane, offset, resolution, shape, band):
    counts = np.zeros(shape, dtype=np.uint16)
    last = np.full(shape, -1, dtype=np.int32)
    for i in range(len(points)):
        x, y, z = points[i]
        if abs(z - (floor_plane[0] * x + floor_plane[1] * y + floor_plane[2])) > band:
            continue
        a, b = np.floor((points[i, :2] - offset[:2]) / resolution).astype(np.int64)
        if 0 <= a < shape[0] and 0 <= b < shape[1] and last[a, b] != packets[i]:
            counts[a, b] += 1
            last[a, b] = packets[i]
    return counts


@njit
def ray_evidence(origins, endpoints, packets, hits, measured, offset, resolution):
    """Trace a finite line segment. Positive evidence stops on the first hit voxel."""
    shape = hits.shape
    counts = np.zeros(shape, dtype=np.uint16)
    last = np.full(shape, -1, dtype=np.int32)
    stopped = 0
    origin_vox = np.zeros(3, dtype=np.int64)
    next_boundary_t = np.empty(3)
    time_per_cell = np.empty(3)
    advance = np.empty(3, dtype=np.int64)
    guarded_segment = np.empty(3)
    for i in range(len(origins)):
        sensor = origins[i]
        ray = endpoints[i] - sensor
        length = np.sqrt(np.sum(ray * ray))
        # Preserve a 5 cm gap before the surface to accommodate return and pose error.
        # Start after the near-range blind band even for longer returns.
        if length <= 0.55:
            continue
        origin = sensor + ray * (0.50 / length)
        for j in range(3):
            origin_vox[j] = int(np.floor((origin[j] - offset[j]) / resolution))
            guarded_segment[j] = ray[j] * (1.0 - 0.55 / length)
            if guarded_segment[j] == 0.0:
                next_boundary_t[j] = np.inf
                time_per_cell[j] = np.inf
                advance[j] = 0
            else:
                advance[j] = 1 if guarded_segment[j] > 0 else -1
                side = origin_vox[j] + (1 if advance[j] == 1 else 0)
                next_boundary_t[j] = (offset[j] + side * resolution - origin[j]) / guarded_segment[j]
                time_per_cell[j] = abs(resolution / guarded_segment[j])

        # Only carve within the finite support interval. Never extend the end, and
        # never tunnel through an independently confirmed first occupied voxel.
        while True:
            u, v, w = origin_vox
            if 0 <= u < shape[0] and 0 <= v < shape[1] and 0 <= w < shape[2]:
                if measured[u, v, w]:
                    stopped += 1
                    break
                if hits[u, v, w] == 0 and last[u, v, w] != packets[i]:
                    counts[u, v, w] += 1
                    last[u, v, w] = packets[i]
            t = min(next_boundary_t)
            if t >= 1:
                break
            # A voxel only touched at a shared edge gains no along-ray coverage.
            for j in range(3):
                if next_boundary_t[j] <= t + 1e-12:
                    origin_vox[j] += advance[j]
                    next_boundary_t[j] += time_per_cell[j]
    return counts, stopped


def boundary_mesh(mask, offset):
    faces = (
        (0, -1, [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]),
        (0, 1, [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]),
        (1, -1, [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
        (1, 1, [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]),
        (2, -1, [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)]),
        (2, 1, [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
    )
    quads = []
    for dim, direction, corners in faces:
        shifted = np.roll(mask, -direction, axis=dim)
        boundary = [slice(None)] * 3
        boundary[dim] = -1 if direction == 1 else 0
        shifted[tuple(boundary)] = False
        edge = np.argwhere(mask & ~shifted)
        quads.append(edge[:, None, :] + np.asarray(corners)[None, :, :])
    as_integer = np.concatenate(quads)
    vertices, index = np.unique(as_integer.reshape(-1, 3), return_inverse=True, axis=0)
    triangles = index.reshape(-1, 4)[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
    return (vertices * RESOLUTION + offset).astype("f4"), triangles.astype("i4")


def ply_mesh(path, vertices, triangles):
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n"
              f"element face {len(triangles)}\nproperty list uchar int vertex_indices\nend_header\n")
    face_array = np.empty(len(triangles), dtype=[("count", "u1"), ("f", "<i4", (3,))])
    face_array["count"] = 3
    face_array["f"] = triangles
    with path.open("wb") as handle:
        handle.write(header.encode())
        vertices.astype("<f4", copy=False).tofile(handle)
        face_array.tofile(handle)


def run(recording_path, out, rgbd=False):
    out.mkdir(exist_ok=False, parents=True)
    data = np.load(recording_path / "rays.npz")
    endpoints, origins, packets = data["endpoints"], data["origins"], data["packet_index"]
    if rgbd:
        # The independent TUM survey already fitted and held out the floor in
        # the same metric coordinates that will be used to train the visual asset.
        plane = np.zeros(3)
        floor_stats = json.loads((recording_path / "floor.json").read_text())
        units = np.array([[-4, -4, -0.40], [4, 4, 3.20]])
        footprint, bottom, margin = (.22, .18, .30), .10, .04
    else:
        plane, floor_stats = fit_floor(endpoints, packets)
        units = np.array([[-4, -13, -0.40], [17, 5, 3.60]])
        footprint, bottom, margin = FOOTPRINT_M, BODY_BOTTOM_M, INFLATION_MARGIN_M
    # Keep IMU level as the authoritative Z direction. Translate the grid down to
    # the measured floor intercept without flattening the observed floor gradient.
    shift = np.array([0, 0, -plane[2]])
    world_from_level = np.eye(4)
    world_from_level[:3, 3] = shift
    level_from_lio = np.eye(4)
    if rgbd:
        level_from_lio = data["T_world_from_mocap"]
    else:
        level_from_lio[:3, :3] = data["world_R_from_lio"]
    origins += shift
    endpoints += shift
    pose_xyz = data["pose_xyz"] + shift
    plane[2] += shift[2]
    offset = units[0]
    shape = tuple(np.rint((units[1] - units[0]) / RESOLUTION).astype("i4").tolist())
    hit_frames = endpoint_evidence(endpoints, packets, shape, offset, RESOLUTION)
    measured = hit_frames >= HIT_FRAMES
    raw_free_frames, stopped = ray_evidence(origins, endpoints, packets, hit_frames, measured, offset, RESOLUTION)
    state = np.full(shape, UNKNOWN, dtype=np.int8)
    state[raw_free_frames >= FREE_FRAMES] = FREE
    state[measured] = OCCUPIED
    floors = floor_evidence(endpoints, packets, plane, offset, RESOLUTION, shape[:2], FLOOR_SUPPORT_BAND)
    floors_supported = floors >= 2
    coordinates = [(np.arange(n) + .5) * RESOLUTION + coord for n, coord in zip(shape, offset)]
    x, y, z = coordinates
    floor_map = x[:, None] * plane[0] + y[None, :] * plane[1]
    borders = z[None, None, :] - floor_map[..., None]
    body_range = ((borders > bottom - RESOLUTION / 2 + 1e-8) &
                  (borders < bottom + footprint[2] + RESOLUTION / 2 - 1e-8))
    occupied_nav = np.any((state == OCCUPIED) & body_range, axis=2)
    surveyed_nav = np.all((state == FREE) | ~body_range, axis=2) & floors_supported
    nav = np.full(shape[:2], UNKNOWN, dtype=np.int8)
    nav[surveyed_nav] = FREE
    nav[occupied_nav] = OCCUPIED
    footprint_radius = float(np.linalg.norm(np.asarray(footprint[:2]) / 2))
    # Distance is computed from cell centres. Subtract the half-cell diagonal
    # so that the disk cannot enter a blocked cell at a corner.
    clearance = np.maximum(0, ndimage.distance_transform_edt(np.pad(nav == FREE, 1))[1:-1, 1:-1]
                           * RESOLUTION - RESOLUTION / np.sqrt(2))
    inflated = (nav == FREE) & (clearance >= (footprint_radius + margin))
    labels, components = ndimage.label(inflated)
    sizes = np.bincount(labels.ravel())[1:]
    if not len(sizes):
        raise RuntimeError("Observed connected space cannot carry the declared footprint")
    np.savez_compressed(out / "occupancy.npz", state=state, hit_frames=hit_frames, free_frames=raw_free_frames,
                        state_2d=nav, clearance_m=clearance, footprint_pass=inflated,
                        floor_evidence_frames=floors, floor_model_z_m=floor_map, floor_plane=plane,
                        grid_origin_m=offset, resolution_m=RESOLUTION, pose_xyz=pose_xyz,
                        components=labels, T_world_from_level=world_from_level,
                        T_level_from_lio=level_from_lio, T_world_from_lio=world_from_level @ level_from_lio)

    # The floor only spans cells with repeated survey returns. Build the
    # obstacle triangle boundary from occupied cells and avoid representing the
    # same near-floor return in both collision surfaces.
    obstacle_mask = measured & (borders >= bottom - RESOLUTION / 2 + 1e-8)
    obstacle_v, obstacle_f = boundary_mesh(obstacle_mask, offset)
    floor_volume = floors_supported[..., None]
    floor_v, floor_f = boundary_mesh(floor_volume, np.r_[offset[:2], -RESOLUTION])
    floor_v[:, 2] += floor_v[:, :2] @ plane[:2]
    np.savez_compressed(out / "collision.npz", floor_v=floor_v, floor_f=floor_f,
                        obstacle_v=obstacle_v, obstacle_f=obstacle_f)
    ply_mesh(out / "floor_collision.ply", floor_v, floor_f)
    ply_mesh(out / "obstacle_collision.ply", obstacle_v, obstacle_f)
    report = {
        "resolution_m": RESOLUTION, "grid_shape": shape, "extent_m": units.tolist(),
        "codes": {"unknown": UNKNOWN, "free": FREE, "occupied": OCCUPIED},
        "footprint_m": footprint, "body_bottom_m": bottom,
        "physical_radius_m": footprint_radius, "inflation_margin_m": margin,
        "floor": {**floor_stats, "plane_in_world_z_equals_ax_by_plus_c": plane.tolist(),
                  "repeated_floor_cells": int(floors_supported.sum())},
        "ray_conservative_buffer_m": 0.05, "ray_surface_stop_count": stopped,
        "hit_min_packets": HIT_FRAMES, "free_min_packets": FREE_FRAMES,
        "state_3d_counts": [int((state == i).sum()) for i in (UNKNOWN, FREE, OCCUPIED)],
        "state_2d_counts": [int((nav == i).sum()) for i in (UNKNOWN, FREE, OCCUPIED)],
        "inflated_free_cells": int(inflated.sum()),
        "inflated_largest_connected_components": sorted(sizes.tolist(), reverse=True)[:20],
        "floor_triangles": len(floor_f), "obstacle_triangles": len(obstacle_f),
        "T_world_from_level": world_from_level.tolist(),
        "T_world_from_lio": (world_from_level @ level_from_lio).tolist(),
        "measured_floor_box_support": "slab only for repeated RGB-D endpoints within an 8 cm plane band" if rgbd
        else "slab only for repeated LiDAR endpoints within an 8 cm plane band",
        "world_gravity": (floor_stats["gravity_observation"]["world_gravity_from_accel_m_s2"] if rgbd
                          else [0, 0, -9.809]),
    }
    assert not np.any((state == FREE) & (hit_frames > 0))
    (out / "occupancy.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rgbd", action="store_true")
    args = parser.parse_args()
    run(args.recording, args.out, args.rgbd)
