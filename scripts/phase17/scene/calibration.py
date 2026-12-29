"""Cross-check independent W rays and byte-exact original A gallery reopening."""
import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from scripts.phase12.runtime import read, sha, write
from scripts.phase13.mesh import Mesh, rays
from scripts.phase14.sensor.scene import pixel_rays
from scripts.phase15.room import brute_hit
from scripts.phase16.gallery import HEIGHT, K, WIDTH, read_rgb, reopened_hits

from . import __main__ as pipeline
from .world import VanGogh

SAMPLES = ((1, 1), (80, 109), (319, 239), (437, 401), (638, 478), (49, 191), (120, 340), (569, 176))


def check(root):
    start = perf_counter()
    items, _, _, _ = pipeline.paths(root)
    item = items["room17"]
    run = root / "new_room_001"
    model = Mesh(item["scene"] / "scene.usda")
    world = VanGogh(run / "source/van-gogh-room.glb", color=True)
    frames = read(item["cameras"])["frames"]
    original = {row["id"]: row for row in read(item["local"] / "manifest.json")["frames"]}
    optical = np.asarray(K)
    a_rays = rays(WIDTH, HEIGHT, optical)
    w_rays = pixel_rays(optical, WIDTH, HEIGHT)
    double_rays = np.linalg.inv(optical)
    corner, end1, end2 = world.corners.transpose(1, 0, 2).astype(np.float64)
    direction1 = end1 - corner
    direction2 = end2 - corner
    records = []
    for frame in frames[::12]:
        key = frame["id"]
        pose = np.asarray(frame["c2w"])
        _, wz, _ = world.render(w_rays, pose)
        a_rgb, a_z = reopened_hits(model, a_rays, pose)
        valid = (a_z >= .05) & (a_z <= 10.)
        a_png = item["local"] / "rgb" / f"{key}.png"
        a_depth = item["local"] / "z" / f"{key}.npy"
        if (sha(a_png) != original[key]["rgb_sha256"] or sha(a_depth) != original[key]["z_sha256"]
                or not np.array_equal(np.where(valid, a_z, np.float32(0)), np.load(a_depth, allow_pickle=False))
                or not np.array_equal(np.where(valid[..., None], a_rgb, np.uint8(0)), read_rgb(a_png))):
            raise ValueError(f"Independent A first-hit renderer differs at {key}")
        for x, y in SAMPLES:
            ray = pose[:3, :3] @ double_rays @ [x, y, 1.]
            reference = brute_hit(corner, direction1, direction2, pose[:3, 3], ray)
            delta = abs(float(wz[y, x]) - reference)
            if delta > 1.e-5:
                raise ValueError(f"W double-precision ray mismatch: {key} {x} {y}, {delta}")
            records.append(dict(gallery_id=key, x=x, y=y, independent_optical_z_m=float(reference),
                                renderer_optical_z_m=float(wz[y, x]), error_m=delta))
    result = dict(status="PASS", before_query_release=True, reference_gallery_only=True, gallery_samples=8,
                  double_precision_ray_checks=len(records), max_abs_optical_z_m=max(r["error_m"] for r in records),
                  original_a_rgb_and_z_equal=True, elapsed_s=perf_counter() - start, checks=records,
                  source_sha256=world.digest, camera_sha256=sha(item["cameras"]), A_sha256=model.deps)
    write(run / "calibration.json", result)
    print({k: v for k, v in result.items() if k != "checks"}, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    check(p.parse_args().root.resolve(strict=True))
