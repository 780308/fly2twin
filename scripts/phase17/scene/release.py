"""Release only RGB from the sealed Phase XVII W poses in a read-only sandbox."""
import argparse
import json
import os
from pathlib import Path
import re
import resource
import subprocess
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from scripts.phase12.runtime import REPO, now, read, sha, write
from scripts.phase14.poses import K
from scripts.phase14.sensor.materials import resolve_mtl
from scripts.phase14.sensor.scene import Scene, pixel_rays
from scripts.phase16.gallery_sandbox import require_file, run_isolated

from . import __main__ as pipeline
from .world import THREADS, VanGogh

LOCK_FILE = "study/phase17/evidence/locks/confirmation.json"
LOCK_KEY = "scene_query_plans_sha256"
QUERY_IDS = [f"new{section}_{i:02d}_h018" for section in range(4) for i in range(10)]


def authorize(commit, name):
    if not re.fullmatch(r"[a-f0-9]{40}", commit or ""):
        raise ValueError("Pass the exact committed Phase XVII confirmation lock")
    path = require_file(REPO / name)
    if not path.is_relative_to(REPO):
        raise ValueError("Confirmation lock must be in the project")
    relative = path.relative_to(REPO).as_posix()
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=REPO, check=True)
    frozen = subprocess.check_output(["git", "show", f"{commit}:{relative}"], cwd=REPO)
    if path.read_bytes() != frozen:
        raise ValueError("The committed confirmation lock has changed in the worktree")
    phases = json.loads(frozen)[LOCK_KEY]
    if set(phases) != set(pipeline.ROOTS) or any(not re.fullmatch(r"[a-f0-9]{64}", x) for x in phases.values()):
        raise ValueError("Confirmation lock must name both exact query pose files")
    sources = {}
    for file_name in ("release.py", "world.py", "__main__.py", "geometry.py"):
        code = Path(__file__).parent / file_name
        relative = code.relative_to(REPO).as_posix()
        frozen_source = subprocess.check_output(["git", "show", f"{commit}:{relative}"], cwd=REPO)
        if frozen_source != code.read_bytes():
            raise ValueError(f"Release source differs from the confirmation commit: {relative}")
        sources[relative] = sha(code)
    return path, phases, sources


def check_plan(plan, scene):
    if (plan["scene"] != scene or plan["K"] != K.tolist() or plan["width"] != 640 or plan["height"] != 480
            or plan["pixel_centres"] != "integer" or plan["convention"] != "opencv_c2w"
            or [row["id"] for row in plan["frames"]] != QUERY_IDS):
        raise ValueError("Unexpected camera arrangement in the approved pose file")
    for row in plan["frames"]:
        pose = np.asarray(row["c2w"], dtype=float)
        if (row["K"] != K.tolist() or row["height_m"] != .18 or row["width"] != 640 or row["height"] != 480
                or not np.isfinite(pose).all() or pose.shape != (4, 4)
                or not np.array_equal(pose[3], [0, 0, 0, 1]) or pose[2, 3] != .18
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-10)
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-10)):
            raise ValueError(f"Invalid fixed camera {row['id']}")


def render(dataset):
    t0 = perf_counter()
    root = Path("/input")
    plan_path = root / "poses.json"
    approval = read(root / "confirmation.json")[LOCK_KEY][dataset]
    if sha(plan_path) != approval:
        raise ValueError("Sandbox received a query plan outside the committed lock")
    plan = read(plan_path)
    scene = pipeline.VAN_GOGH if dataset == "room17" else "icl"
    check_plan(plan, scene)
    if dataset == "room17":
        source = VanGogh(root / "van-gogh-room.glb", color=True)
    else:
        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
        source = Scene(root / "raw", root / "official.tgz", root / "world.json", THREADS, color=True)
    out = Path("/output")
    (out / "rgb").mkdir()
    rays = pixel_rays(K, 640, 480)
    rows = []
    for frame in plan["frames"]:
        rgb, _, _ = source.render(rays, np.asarray(frame["c2w"]))
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Invalid scene RGB: {frame['id']}")
        name = f"rgb/{frame['id']}.png"
        Image.fromarray(rgb).save(out / name, compress_level=1)
        rows.append({"id": frame["id"], "rgb": name, "sha256": {"rgb": sha(out / name)}})
    write(out / "manifest.json", dict(scene=scene, status="PASS", role="query_rgb_only", K=K.tolist(),
          width=640, height=480, pixel_centres="integer", frames=rows, total=len(rows)))
    write(out / "render_receipt.json", dict(poses_sha256=approval,
          source=source.identity, elapsed_s=perf_counter() - t0,
          peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, finished=now()))


def renderer_inputs(root, dataset, plans, lock):
    items, history, past, _ = pipeline.paths(root)
    run = root / pipeline.ROOTS[dataset]
    poses = require_file(run / "design/query_poses.json")
    geometry = read(run / "design/geometry.json")
    if sha(poses) != plans[dataset] or not geometry["geometry_only"] or geometry["query_n"] != 40:
        raise ValueError(f"Query plan differs from the sealed design: {dataset}")
    plan = read(poses)
    check_plan(plan, pipeline.VAN_GOGH if dataset == "room17" else "icl")
    mounts = {"/input/poses.json": poses, "/input/confirmation.json": lock}
    if dataset == "room17":
        mounts["/input/van-gogh-room.glb"] = run / "source/van-gogh-room.glb"
    else:
        history = history / "phase13_real2sim"
        raw = history / "icl/reference_001/raw"
        mounts.update({"/input/official.tgz": history / "physical/run_001/official_pov_001/living_room_code.tgz",
                       "/input/world.json": history / "icl/run_001/survey/world.json",
                       "/input/raw/living-room.mtl": raw / "living-room.mtl"})
        mtl, _, _ = resolve_mtl(raw)
        mounts.update({"/input/raw/" + path.relative_to(raw).as_posix(): path
                       for path in set(mtl.values()) - {None}})
        prior = read(past / "capture/confirm/data/manifest.json")["source_sha256"]
        expected = {"/input/official.tgz": "living_room_code.tgz", "/input/world.json": "world.json",
                    "/input/raw/living-room.mtl": "living-room.mtl"}
        if any(sha(mounts[key]) != prior[name] for key, name in expected.items()):
            raise ValueError("ICL source no longer matches the old query renderer")
    return items[dataset], plan, mounts


def verify_output(directory, mounts, digest):
    manifest = read(directory / "manifest.json")
    rows = manifest["frames"]
    receipt = read(directory / "render_receipt.json")
    traced = read(directory / "reads.json")
    if (manifest["status"] != "PASS" or manifest["role"] != "query_rgb_only" or manifest["total"] != 40
            or [row["id"] for row in rows] != QUERY_IDS or receipt["poses_sha256"] != digest
            or {name: row["sha256"] for name, row in traced["data_read_only"].items()}
            != {name: sha(path) for name, path in mounts.items()}
            or traced["trace_sha256"] != sha(directory / "open.trace")):
        raise ValueError("Invalid release output or audited input set")
    names = {f"rgb/{key}.png" for key in QUERY_IDS}
    if {path.relative_to(directory).as_posix() for path in (directory / "rgb").iterdir()} != names:
        raise ValueError("Unexpected query file names")
    for row in rows:
        if (set(row) != {"id", "rgb", "sha256"} or row["rgb"] != f"rgb/{row['id']}.png"
                or row["sha256"] != {"rgb": sha(require_file(directory / row["rgb"]))}):
            raise ValueError("Released RGB no longer matches its manifest")


def release(root, commit, lock_file):
    lock, plans, sources = authorize(commit, lock_file)
    jobs = {dataset: renderer_inputs(root, dataset, plans, lock) for dataset in plans}
    for dataset, (item, plan, mounts) in jobs.items():
        directory = item["query"]
        if not directory.is_dir():
            run_isolated(directory, "scripts.phase17.scene.release", ["--worker", dataset], mounts)
        verify_output(directory, mounts, plans[dataset])
        truth = item["truth"]
        truth.parent.mkdir(exist_ok=True, mode=0o700)
        if truth.exists():
            if sha(truth) != plans[dataset]:
                raise ValueError("Exported truth differs from the approved pose file")
        else:
            pending_truth = truth.with_suffix(".pending")
            pending_truth.write_bytes(mounts["/input/poses.json"].read_bytes())
            pending_truth.chmod(0o600)
            pending_truth.replace(truth)
        receipt = directory / "release_receipt.json"
        summary = dict(confirmation_commit=commit, confirmation_lock_sha256=sha(lock),
                       release_code_sha256=sources, poses_sha256=plans[dataset],
                       manifest_sha256=sha(directory / "manifest.json"),
                       data_trace_sha256=sha(directory / "open.trace"), rgb_n=len(plan["frames"]))
        if receipt.exists() and read(receipt) != summary:
            raise ValueError("Some release identities no longer agree")
        write(receipt, summary)
        print("PASS", dataset, summary, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--commit")
    parser.add_argument("--lock-file", default=LOCK_FILE)
    parser.add_argument("--worker", choices=pipeline.ROOTS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if Path.cwd() != Path("/app") or not Path("/output").is_dir():
            raise SystemExit("Worker requires the isolated data mounts")
        render(args.worker)
    elif args.root and args.commit:
        release(args.root.resolve(strict=True), args.commit, args.lock_file)
    else:
        parser.error("--root and --commit are required")
