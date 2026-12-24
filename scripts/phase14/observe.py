"""Open a finished asset and render explicit immutable requests. No reference input is mounted."""
from pathlib import Path
import argparse
from time import perf_counter

import cv2
import numpy as np

from scripts.phase12.runtime import read, sha, write
from scripts.phase12.appearance import write_rgb


def batch(plan_path, dest, render, backend, definition, model, tag, gaussian):
    plan = read(plan_path)
    rows = plan["frames"]
    if ((plan["near_m"], plan["far_m"]) != (.05, 10.) or not rows
            or len({r["id"] for r in rows}) != len(rows)):
        raise ValueError("Camera or clipping mismatch")
    for folder in (["rgb", "z", "alpha"] if gaussian else ["rgb", "z"]):
        (dest/folder).mkdir(parents=True)
    records = []
    for frame in rows:
        key = frame["id"]
        if (frame["K"] != [[420,0,319.5],[0,420,239.5],[0,0,1]] or
                (frame["width"], frame["height"]) != (640,480) or Path(key).name != key):
            raise ValueError("Reference differs from fixed onboard intrinsics")
        rec = {"id": key}
        t0 = perf_counter()
        try:
            rgb, z, alpha = render(np.array(frame["c2w"]), np.array(frame["K"], float), 640, 480)
            elapsed = perf_counter()-t0
            if (any(not np.isfinite(a).all() for a in (rgb,z,alpha)) or rgb.shape != (480,640,3)
                    or rgb.dtype != np.uint8 or z.shape != (480,640) or z.shape != alpha.shape
                    or np.any((alpha < -1e-5) | (alpha > 1.00001))):
                raise ValueError("Invalid RGB, z or alpha")
        except (ValueError, RuntimeError, FloatingPointError) as e:
            records.append(dict(rec, status="ERROR", error=repr(e), elapsed_s=perf_counter()-t0))
            continue
        valid = (z > 0) & (alpha >= .6)
        rgb_path, z_path = dest/"rgb"/(key+".png"), dest/"z"/(key+".npy")
        write_rgb(rgb_path, rgb)
        np.save(z_path, z.astype("f4"), allow_pickle=False)
        if gaussian:
            alpha_path = dest/"alpha"/(key+".npy")
            np.save(alpha_path, alpha.astype("f4"), allow_pickle=False)
            rec.update(alpha_sha256=sha(alpha_path), alpha_rejected=int((alpha < .6).sum()),
                       mean_alpha=float(alpha.mean()))
        records.append(dict(rec, status="PASS" if valid.any() else "EMPTY", valid=int(valid.sum()),
                            elapsed_s=elapsed, rgb_sha256=sha(rgb_path), z_sha256=sha(z_path)))
    write(dest/"manifest.json", dict(scene="icl", asset=tag, backend=backend, z_definition=definition,
          requests_sha256=sha(plan_path), model=model, frames=records, total=len(records),
          errors=sum(r["status"] == "ERROR" for r in records),
          empty=sum(r["status"] == "EMPTY" for r in records)))
    return records


def main(tag, package, train, build, raw, out, requests):
    t = perf_counter()
    plan = read(Path(requests[0][1]))
    first = plan["frames"][0]
    if tag.startswith("A_"):
        # The older observer expects <run>/A/scene, but each arm here is already a standalone scene.
        from scripts.phase13.mesh import Mesh
        render = Mesh(package/"scene.usda")
        backend, definition, model = render.backend, render.depth_source, render.deps
        if model["survey_visual.usdc"] != read(package/"package_receipt.json")["sha256"]["survey_visual.usdc"]:
            raise ValueError("Unexpected visual")
    elif tag.startswith("C_"):
        from scripts.phase14.gaussian import sensor
        render, backend, definition, model = sensor(train, build, raw, first, plan)
    else:
        raise ValueError(tag)
    loaded = perf_counter()
    records = []
    for name, path in requests:
        records.extend(batch(Path(path), out/name, render, backend, definition, model, tag, tag.startswith("C_")))
    summary = dict(tag=tag, load_s=loaded-t, first_s=records[0]["elapsed_s"],
                   render_s=sum(r["elapsed_s"] for r in records), wall_s=perf_counter()-t,
                   n=len(records), errors=sum(r["status"] == "ERROR" for r in records),
                   empty=sum(r["status"] == "EMPTY" for r in records))
    if tag.startswith("C_"):
        import torch
        summary.update(peak_mib=torch.cuda.max_memory_allocated()/2**20,
                       peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    print(summary, flush=True)
    write(out/"stats.json", summary)
    if summary["errors"] == len(records):
        raise RuntimeError("All frames errored; inspect renderer health")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    for name in ("package", "train", "build", "raw", "out"):
        parser.add_argument("--"+name, type=Path, required=name == "out")
    parser.add_argument("--requests", nargs=2, action="append", required=True)
    main(**vars(parser.parse_args()))
