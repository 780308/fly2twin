"""Package metric TUM SH3, original collision triangles and a baked Habitat NavMesh."""

import argparse
import json
import math
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.special import sph_harm_y
from scipy.spatial.transform import Rotation

from .compare import HABITAT_FROM_WORLD, save, sha256


def basis(degree, directions):
    polar = np.arccos(np.clip(directions[:, 2], -1, 1))
    azimuth = np.arctan2(directions[:, 1], directions[:, 0])
    complex_basis = sph_harm_y(degree, np.arange(degree + 1)[None, :],
                              polar[:, None], azimuth[:, None])
    return np.column_stack((np.sqrt(2) * complex_basis[:, degree:0:-1].imag,
                            complex_basis[:, 0].real,
                            np.sqrt(2) * complex_basis[:, 1:].real))


def band_rotations():
    # Solve for real SH bands in the same m=-l,...,l order used by INRIA PLY.
    # Each new direction must reproduce the source color at its inverse-rotated direction.
    def sphere_directions(offset):
        index = np.arange(32) + offset
        vertical = 1 - 2 * index / 32
        azimuth = np.pi * (3 - np.sqrt(5)) * index
        radial = np.sqrt(1 - vertical**2)
        return np.column_stack((radial * np.cos(azimuth), radial * np.sin(azimuth), vertical))

    fit, validate = sphere_directions(.5), sphere_directions(.15)
    result = []
    for degree in (1, 2, 3):
        matrix, _, rank, _ = np.linalg.lstsq(
            basis(degree, fit), basis(degree, fit @ HABITAT_FROM_WORLD), rcond=None
        )
        if (rank != 2 * degree + 1 or
                not np.allclose(basis(degree, validate) @ matrix,
                                basis(degree, validate @ HABITAT_FROM_WORLD), atol=1e-12) or
                not np.allclose(matrix.T @ matrix, np.eye(2 * degree + 1), atol=1e-12)):
            raise ValueError(f"Real SH rotation failed validation for degree {degree}")
        result.append(matrix)
    return result


def convert_splats(source, output):
    model = PlyData.read(source, mmap="c")
    points = model["vertex"].data
    required = {
        "x", "y", "z", "nx", "ny", "nz", "opacity",
        *(f"f_dc_{i}" for i in range(3)), *(f"f_rest_{i}" for i in range(45)),
        *(f"scale_{i}" for i in range(3)), *(f"rot_{i}" for i in range(4)),
    }
    if model.text or not len(points) or {e.name for e in model.elements} != {"vertex"}:
        raise ValueError("Expected a nonempty binary INRIA Gaussian vertex-only PLY")
    if not required <= set(points.dtype.names):
        raise ValueError("Expected world positions, wxyz rotation, log scale, opacity and full SH3")

    band_matrices = band_rotations()
    q_xyz = math.sqrt(.5)
    for start in range(0, len(points), 100_000):
        batch = points[start:start + 100_000]
        for fields in (("x", "y", "z"), ("nx", "ny", "nz")):
            vectors = np.column_stack([batch[name] for name in fields]) @ HABITAT_FROM_WORLD.T
            for name, values in zip(fields, vectors.T, strict=True):
                batch[name] = values
        w, x, y, z = [batch[f"rot_{i}"].copy() for i in range(4)]
        for i, values in enumerate((w + x, x - w, y + z, z - y)):
            batch[f"rot_{i}"] = q_xyz * values
        for channel in range(3):
            offset = 15 * channel
            for matrix in band_matrices:
                names = [f"f_rest_{offset + j}" for j in range(len(matrix))]
                coefficients = np.column_stack([batch[name] for name in names]) @ matrix.T
                for name, values in zip(names, coefficients.T, strict=True):
                    batch[name] = values
                offset += len(matrix)
    model.write(output)
    return len(points)


def write_collision(triangles, output):
    with triangles.open() as stream:
        vertices, faces = map(int, stream.readline().split())
        values = np.loadtxt(stream)
    if values.shape != (vertices + faces, 3):
        raise ValueError("Unexpected mesh vertex and index count")
    xyz = np.zeros(vertices, dtype=[(axis, "<f4") for axis in "xyz"])
    for index, axis in enumerate("xyz"):
        xyz[axis] = values[:vertices, index]
    face_data = np.zeros(faces, dtype=[("vertex_indices", "<i4", 3)])
    face_data["vertex_indices"] = values[vertices:].astype(np.int32)
    if (not np.isfinite(values).all() or not np.array_equal(face_data["vertex_indices"], values[vertices:]) or
            face_data["vertex_indices"].min() < 0 or face_data["vertex_indices"].max() >= vertices):
        raise ValueError("Invalid translated collision geometry")
    PlyData([PlyElement.describe(xyz, "vertex"), PlyElement.describe(face_data, "face")]).write(output)
    return {"vertices": vertices, "triangles": faces}


def write_cameras(views, frames, output):
    data = json.loads(views.read_text())
    if data["convention"] != "opencv_c2w" or len(frames) != 2 or frames[0] == frames[1]:
        raise ValueError("Provide two different OpenCV camera records")
    by_id = {frame["id"]: frame for frame in data["frames"]}
    first = by_id[frames[0]]
    size = [first["height"], first["width"]]
    K = np.asarray(first["K"])
    fx = K[0, 0]
    centered = [[fx, 0, (size[1] - 1) / 2], [0, fx, (size[0] - 1) / 2], [0, 0, 1]]
    if not np.allclose(K, centered, rtol=0, atol=1e-7):
        raise ValueError("Habitat CameraSensorSpec requires centered pinhole intrinsics with square pixels")
    outputs = []
    for id_ in frames:
        frame = by_id[id_]
        if [frame["height"], frame["width"]] != size or not np.array_equal(frame["K"], K):
            raise ValueError("Selected A camera records must have matching sizes and intrinsics")
        c2w = np.array(frame["c2w"])
        rotation = HABITAT_FROM_WORLD @ c2w[:3, :3] @ np.diag((1, -1, -1))
        if (not np.isfinite(c2w).all() or not np.array_equal(c2w[3], [0, 0, 0, 1]) or
                not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or
                not np.isclose(np.linalg.det(rotation), 1)):
            raise ValueError(f"Invalid proper camera matrix in {id_}")
        outputs.append({
            "id": id_, "tick": frame["tick"], "timestamp_s": frame["timestamp_s"],
            "original_opencv_c2w": c2w.tolist(),
            "position_y_up_m": (HABITAT_FROM_WORLD @ c2w[:3, 3]).tolist(),
            "rotation_xyzw": Rotation.from_matrix(rotation).as_quat().tolist(),
        })
    save(output, {"width": size[1], "height": size[0], "K": K.tolist(),
                  "near_m": data["near_m"], "far_m": data["far_m"],
                  "hfov_deg": math.degrees(2 * math.atan(size[1] / (2 * fx))), "frames": outputs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gaussians", required=True, type=Path)
    parser.add_argument("--navigation", required=True, type=Path, help="Completed compare.py bake output")
    parser.add_argument("--camera-views", required=True, type=Path)
    parser.add_argument("--frames", nargs=2, required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    receipt = json.loads((args.navigation / "receipt.json").read_text())
    navmesh = args.navigation / "tum.navmesh"
    if sha256(navmesh) != receipt["navmesh_sha256"] or receipt["status"] != "PASS":
        raise ValueError("Bake receipt does not match the input NavMesh")
    args.out.mkdir()
    started = perf_counter()
    gaussians = "fr1.gs.ply"
    collision = "fr1_collision.ply"
    stage = "fr1.stage_config.json"
    copied_navmesh = "fr1.navmesh"
    write_cameras(args.camera_views, args.frames, args.out / "cameras.json")
    mesh = write_collision(args.navigation / "triangles_y_up.txt", args.out / collision)
    count = convert_splats(args.gaussians, args.out / gaussians)
    shutil.copyfile(navmesh, args.out / copied_navmesh)
    save(args.out / stage, {
        "render_asset": gaussians, "collision_asset": collision, "nav_asset": copied_navmesh,
        "up": [0, 1, 0], "front": [0, 0, -1], "units_to_meters": 1,
    })
    save(args.out / "fr1.scene_dataset_config.json", {
        "stages": {"paths": {".stage_config.json": [stage]}},
        "scene_instances": {},
        "navmesh_instances": {"fr1": copied_navmesh},
    })
    products = [gaussians, collision, stage, copied_navmesh, "fr1.scene_dataset_config.json", "cameras.json"]
    save(args.out / "receipt.json", {
        "source_gaussians": str(args.gaussians), "source_gaussians_sha256": sha256(args.gaussians),
        "source_collision_usd_sha256": receipt["source_usd_sha256"],
        "source_camera_views_sha256": sha256(args.camera_views),
        "gaussian_count": count, "sh_degree": 3, "collision_mesh": mesh, "habitat_from_world": HABITAT_FROM_WORLD.tolist(),
        "products": {name: sha256(args.out / name) for name in products},
        "elapsed_s": perf_counter() - started,
    })


if __name__ == "__main__":
    main()
