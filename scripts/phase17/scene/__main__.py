"""Prepare Phase XVII independent-room assets and held-back query acquisition."""
import argparse
from pathlib import Path
import resource
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from scripts.phase12.appearance import write_rgb
from scripts.phase12.runtime import read, sha, write
from scripts.phase13.mesh import Mesh
from scripts.phase14.poses import K
from scripts.phase14.sensor.scene import DEPTH_SCALE, metric_depth_png, pixel_rays
from scripts.phase15 import room_build

from .geometry import build_design, camera_plan
from .world import VanGogh, open_icl

VAN_GOGH = "van_gogh_room"
WIDTH, HEIGHT = 640, 480
ROOTS = {"room17": "new_room_001", "route17": "old_route_001"}


def paths(root):
    work = root.parent.parent
    past = work / "phase14_robot_view/icl/main_001"
    mounted = work / "phase16_localization_retrieval"
    room = root / ROOTS["room17"]
    route = root / ROOTS["route17"]
    truth = root / "truth"
    return {
        "room17": dict(scene=room / "package/scene", local=room / "gallery",
                       cameras=room / "design/gallery_low.json", query=room / "release",
                       truth=truth / "room17.json"),
        "route17": dict(scene=past / "package/M90/scene", local=past / "observe/dev/A_M90/gallery",
                        cameras=past / "lists/gallery_low.json", query=route / "release",
                        truth=truth / "route17.json"),
    }, work, past, mounted


def design(root, dataset):
    start = perf_counter()
    data, work, past, mounted = paths(root)
    run = root / ROOTS[dataset]
    old = dataset == "route17"
    source = open_icl(work / "phase13_real2sim") if old else VanGogh(run / "source/van-gogh-room.glb")
    files = ("gallery_low", "dev", "confirm", "explore", "build")
    old_lists = {name: read(past / "lists" / f"{name}.json") for name in files} if old else None
    scene = "icl" if old else VAN_GOGH
    report, candidates, frames, gallery, mapping = build_design(source, scene, old_lists)
    output = run / "design"
    output.mkdir()
    write(output / "query_poses.json", camera_plan(scene, frames))
    (output / "query_poses.json").chmod(0o600)
    if old:
        rec = read(mounted / "icl/regAlex11_001.launch.json")["data"]
        assert rec["/input/cameras.json"] == sha(data[dataset]["cameras"])
        assert rec["/input/local/manifest.json"] == sha(data[dataset]["local"] / "manifest.json")
        assert rec["/input/scene/scene.usda"] == sha(data[dataset]["scene"] / "scene.usda")
        report["historical_list_hashes"] = {name: sha(past / "lists" / f"{name}.json") for name in files}
    else:
        write(output / "gallery_low.json", camera_plan(scene, gallery))
        write(output / "build.json", camera_plan(scene, mapping))
    write(output / "candidates.json", candidates)
    report.update(query_n=len(frames), gallery_n=len(gallery), mapping_n=len(mapping),
                  query_poses_sha256=sha(output / "query_poses.json"),
                  candidate_pool_sha256=sha(output / "candidates.json"),
                  gallery_poses_sha256=sha(data[dataset]["cameras"]),
                  mapping_poses_sha256=sha(output / "build.json") if not old else None,
                  elapsed_s=perf_counter() - start,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(output / "geometry.json", report)
    for filename in ("geometry.json", "candidates.json"):
        (output / filename).chmod(0o600)
    print({k: report[k] for k in ("scene", "footprint", "query_n", "gallery_n", "mapping",
                                  "candidate_dispositions", "query_band_counts", "segment_pair_gaps_m")},
          flush=True)


def acquire(root):
    start = perf_counter()
    run = root / ROOTS["room17"]
    source = VanGogh(run / "source/van-gogh-room.glb", color=True)
    plan = run / "design/build.json"
    frames = read(plan)["frames"]
    if len(frames) != 362 or sum(x["height_m"] == .18 for x in frames) != 90:
        raise ValueError("Expected preselected M90 budget")
    destination = run / "mapping"
    pending = run / "mapping.pending"
    if destination.exists():
        raise FileExistsError(destination)
    for name in ("rgb", "depth"):
        (pending / name).mkdir(parents=True, exist_ok=False)
    rays = pixel_rays(K, WIDTH, HEIGHT)
    out = []
    for frame in frames:
        trigger = perf_counter()
        rgb, z, _ = source.render(rays, np.asarray(frame["c2w"]))
        depth = metric_depth_png(z)
        key = frame["id"]
        names = {kind: f"{kind}/{key}.png" for kind in ("rgb", "depth")}
        for kind, pixels in (("rgb", rgb), ("depth", depth)):
            Image.fromarray(pixels).save(pending / names[kind], compress_level=1)
        out.append(dict(frame, **names, sha256={kind: sha(pending / path) for kind, path in names.items()},
                        w_valid=int((z > 0).sum()), build_valid=int((depth > 0).sum()),
                        seconds=perf_counter() - trigger))
    write(pending / "manifest.json", dict(scene=VAN_GOGH, group="M90", width=WIDTH, height=HEIGHT,
          K=K.tolist(), range_m=[.5, 6.], depth_scale=DEPTH_SCALE, frames=out,
          plan_sha256=sha(plan), source_sha256=source.digest, seconds=perf_counter() - start,
          peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    pending.replace(destination)
    print("Mapping observation budget", len(out), "low", sum(r["height_m"] == .18 for r in out),
          "nonempty", sum(r["build_valid"] > 0 for r in out), flush=True)


def construct(root):
    run = root / ROOTS["room17"]
    model, raw, package = run / "model", run / "mapping", run / "package"
    # Reuse the original single-job Phase XV adapter and exact numerical settings.
    # Its source constants have to identify the actual scene in all three receipts.
    room_build.SCENE = VAN_GOGH
    model.mkdir()
    room_build.fuse(raw, model, scene=VAN_GOGH)
    package.mkdir()
    room_build.package(model, package)
    room_build.reopen(model, raw, package / "scene", package)
    print("Reopen:", read(package / "reopen.json"), flush=True)


def gallery(root):
    start = perf_counter()
    data, _, _, _ = paths(root)
    item = data["room17"]
    mesh = Mesh(item["scene"] / "scene.usda")
    loaded = perf_counter()
    output = item["local"]
    pending = output.with_suffix(".pending")
    if output.exists():
        raise FileExistsError(output)
    for name in ("rgb", "z"):
        (pending / name).mkdir(parents=True, exist_ok=False)
    frames = read(item["cameras"])["frames"]
    rows = []
    for frame in frames:
        t0 = perf_counter()
        key = frame["id"]
        rgb, z, ok = mesh(np.asarray(frame["c2w"]), K, WIDTH, HEIGHT)
        a, b = pending / "rgb" / f"{key}.png", pending / "z" / f"{key}.npy"
        write_rgb(a, rgb)
        np.save(b, z.astype("f4"), allow_pickle=False)
        valid = int(ok.sum())
        assert np.all(np.isfinite(z)) and valid == int((z > 0).sum())
        rows.append(dict(id=key, status="PASS" if valid else "EMPTY", valid=valid,
                         rgb_sha256=sha(a), z_sha256=sha(b), elapsed_s=perf_counter() - t0))
    write(pending / "manifest.json", dict(scene=VAN_GOGH, asset="A_M90", backend=mesh.backend,
          z_definition=mesh.depth_source, requests_sha256=sha(item["cameras"]), model=mesh.deps,
          frames=rows, total=len(rows), errors=0, empty=sum(r["status"] == "EMPTY" for r in rows),
          load_s=loaded - start, wall_s=perf_counter() - start,
          peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    pending.replace(output)
    print("A gallery:", len(rows), "eligible:", sum(r["valid"] > 0 for r in rows), flush=True)


def index(root):
    items, _, _, _ = paths(root)
    write(root / "inputs.json", {key: {kind: str(path) for kind, path in item.items()}
                                 for key, item in items.items()})


def main():
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    for cmd in ("index", "snapshot", "acquire", "construct", "gallery"):
        commands.add_parser(cmd)
    design_cmd = commands.add_parser("design")
    design_cmd.add_argument("dataset", choices=ROOTS)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if args.command == "design":
        design(root, args.dataset)
    elif args.command == "snapshot":
        from .snapshot import snapshot
        snapshot(root)
    else:
        globals()[args.command](root)


if __name__ == "__main__":
    main()
