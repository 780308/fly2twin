"""Replay the same calibrated request list against a resolved USD or a full 3DGS export."""
import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from scripts.phase12.appearance import open_survey, write_rgb
from scripts.phase12.runtime import read, write, sha


def sensor(run, raw, arm, first, plan):
    if arm in ("A","B"):
        from .mesh import Mesh, NEAR, FAR
        if (plan["near_m"],plan["far_m"])!=(NEAR,FAR):
            raise ValueError("Near/far mismatch")
        model = Mesh(run/arm/"scene/scene.usda")
        return model, model.backend, model.depth_source, model.deps
    import torch
    from scripts.phase9.visual.render_views import gaussian_renderer

    data = open_survey(run,raw)
    export = run/"train/model/export"
    f,t = torch.cuda.mem_get_info()
    if f<2100*2**20:
        raise RuntimeError("Insufficient free CUDA memory after initialization")
    torch.cuda.set_per_process_memory_fraction(min(3000*2**20,f-550*2**20)/t)
    torch.cuda.reset_peak_memory_stats()
    render, desc = gaussian_renderer(export,data,first["width"],first["height"],np.asarray(first["K"]),
                                     near=plan["near_m"],far=plan["far_m"])
    torch.cuda.synchronize()

    def request(c2w, K, width, height):
        if not np.array_equal(K,first["K"]) or (width,height)!=(first["width"],first["height"]):
            raise ValueError("This sensor instance has a single calibration")
        pixels,z,alpha = render(c2w)
        image = np.rint(255*pixels).astype(np.uint8)
        torch.cuda.synchronize()
        return image,z,alpha

    return request,desc["renderer"],"3DGS alpha-normalised expected optical z",desc


def run_batch(run, raw, arm, group):
    if group=="motion":
        source = run/"onboard/views.json"
    elif group=="pilot":
        source = run/"onboard/pilot.json"
    else:
        source = run/("poses_"+group)/"views.json"
    out = run/f"{group}_{arm}"
    (out/"frames").mkdir(parents=True)
    (out/"depth").mkdir()
    plan = read(source)
    requests = plan["frames"]
    if len({r["id"] for r in requests})!=len(requests) or not requests:
        raise ValueError("Empty or duplicate camera roster")
    start = perf_counter()
    render, backend, depth, model = sensor(run, raw, arm, requests[0], plan)
    loaded = perf_counter()
    records, last, times = [], None, []
    for r in requests:
        name = r["id"]
        record = dict(r,backend=backend,depth_source=depth)
        t0 = perf_counter()
        rgb,z,alpha = render(np.asarray(r["c2w"]),np.asarray(r["K"]),r["width"],r["height"])
        end = perf_counter()
        if (not all(np.isfinite(a).all() for a in (rgb,z,alpha)) or rgb.shape!=(r["height"],r["width"],3)
                or z.shape!=rgb.shape[:2] or z.shape!=alpha.shape):
            raise ValueError(f"Invalid image or non-finite values: {name}")
        path = out/"frames"/(name+".png")
        write_rgb(path,rgb)
        valid = (z>0)&(alpha>=.6)
        record.update(image=str(path.relative_to(out)),sha256=sha(path),valid=int(valid.sum()),
                      status="PASS" if valid.any() else "EMPTY", latency_ms=1000*(end-t0),
                      seconds_from_load_start=end-start, pixels=z.size, coverage=float(valid.mean()),
                      mean_abs_adjacent_rgb8=None if last is None else float(abs(rgb.astype("i2")-last).mean()))
        if group!="gallery":
            path = out/"depth"/(name+".npz")
            # Save floating-point optical z and the exact alpha test. Never use collision rays in image scores.
            np.savez(path,z=z.astype("f4"),valid=valid,alpha=np.rint(255*np.clip(alpha,0,1)).astype("u1"))
            record["depth"]=str(path.relative_to(out))
        records.append(record)
        times.append(record["latency_ms"])
        last = rgb
    samples = times[6:]
    stats = dict(load_s=loaded-start, first_ms=times[0], warmup=min(5,len(times)-1),n=len(samples),
                 p50_ms=float(np.median(samples)) if samples else None,
                 p95_ms=float(np.quantile(samples,.95)) if samples else None,
                 host_end_to_end="c2w and K to host RGB8, z, alpha, synchronized before return, excludes disk IO",
                 elapsed_s=perf_counter()-start,total=len(times),failed=sum(r["status"]!="PASS" for r in records))
    if arm=="C":
        import torch
        stats.update(peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                     peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    write(out/"render_manifest.json",dict(plan,route=arm,requests_sha256=sha(source),model=model,
                                         stats=stats,backend=backend,depth_source=depth,frames=records))
    print(group,arm,stats,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=["A","B","C"])
    parser.add_argument("group",choices=["gallery","dev","confirm","motion","pilot"])
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--raw",type=Path,required=True)
    cv2.setNumThreads(1)
    run_batch(**vars(parser.parse_args()))
