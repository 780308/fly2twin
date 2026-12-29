"""No IDs, query depths, route labels, W, calibration labels or candidate banks."""

from pathlib import Path
import resource
from time import perf_counter
import cv2
import numpy as np
from scripts.phase12.runtime import write
from scripts.phase13.mesh import Mesh, rays
from scripts.phase16.gallery import K, reopened_hits
from .visual import describe, measure, compare
from .components.appearance import InLocScorer

SRC = Path("/input")
OUT = Path("/output")


def open_mesh():
    mesh = Mesh(SRC / "scene/scene.usda")
    return mesh, rays(640, 480, np.asarray(K))


def process(arrays, mesh, pinhole, scorer, save):
    if arrays["rgb"].shape[1:] != (480, 640, 3) or not np.array_equal(arrays["K"], K):
        raise ValueError("Invalid camera")
    frames = arrays["rgb"]
    poses = arrays["poses"]
    uv = arrays["uv"]
    offsets = arrays["offsets"]
    is_fit = arrays["is_fit"]
    group = arrays["groups"]
    half = arrays["half"]
    query_id = arrays["indices"]
    result = {"renders": {}, "comparisons": {}, "preprocess": []}
    for q, photo in enumerate(frames):
        start = perf_counter()
        query = describe(photo, query=True)
        external = (scorer, scorer.prepare(photo)) if scorer else None
        result["preprocess"].append(perf_counter() - start)
        values = {}
        for j in np.flatnonzero(query_id == q):
            t = perf_counter()
            pose = poses[j]
            if not np.isfinite(pose).all() or not np.allclose(
                pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-9
            ):
                raise ValueError("Invalid SE3")
            rgb, z = reopened_hits(mesh, pinhole, pose)
            render_s = perf_counter() - t
            s = slice(offsets[j], offsets[j + 1])
            item = measure(query, rgb, z, uv[s][is_fit[s]], uv[s], external)
            item["record"]["render_s"] = render_s
            capped = item
            if (z > 10).any():
                capped = measure(
                    query,
                    np.where((z > 10)[..., None], np.uint8(0), rgb),
                    np.where(z > 10, np.float32(0), z),
                    uv[s][is_fit[s]],
                    uv[s],
                    external,
                )
            values[j] = (item, capped)
            result["renders"][str(j)] = [item["record"], capped["record"]]
            if save:
                np.savez(
                    OUT / f"{j}.npz",
                    rgb=rgb,
                    z=z,
                    **{k: v for k, v in item.items() if isinstance(v, np.ndarray)},
                )
        for i, ids in enumerate(group):
            if ids[0] < 0 or query_id[ids[0]] != q:
                continue
            subset = [values[k] for k in ids if k >= 0]
            full = compare([a for a, b in subset], half[i])
            clip = (
                full
                if all(a is b for a, b in subset)
                else compare([b for a, b in subset], half[i])
            )
            result["comparisons"][str(i)] = [full, clip]
    if len(result["renders"]) != len(poses) or len(result["comparisons"]) != len(group):
        raise RuntimeError("Incomplete rendering")
    return result


def main():
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    start = perf_counter()
    mesh, pinhole = open_mesh()
    load = perf_counter() - start
    with np.load(SRC / "arrays.npz", allow_pickle=False) as data:
        scorer = InLocScorer(SRC / "libphase17_vlfeat.so") if data["external"] else None
        result = process(data, mesh, pinhole, scorer, bool(data["save"]))
    result.update(
        open_s=load,
        total_s=perf_counter() - start,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        model=mesh.deps,
    )
    write(OUT / "values.json", result)


if __name__ == "__main__":
    main()
