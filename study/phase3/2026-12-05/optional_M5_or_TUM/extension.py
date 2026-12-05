"""Extend Phase II M5 with 12 high-budget area sampling arms."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

import measure as previous


ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT.parent / "fly2twin_work"
M5 = ROOT / "study/phase2/2026-12-01/M5_mesh"
HISTORY = WORK / "phase2_20261201/m5_mesh_convergence_01"
BUDGETS = (8_000_000, 16_000_000)
WORKERS = 4


def now():
    return datetime.now(timezone.utc).isoformat()


def json_read(path):
    return json.loads(path.read_text())


def digest_info(path):
    return {"path": str(path), "sha256": previous.sha(path), "bytes": path.stat().st_size}


def verified_input_receipt(frozen):
    for key, record in frozen["inputs"].items():
        actual = digest_info(Path(record["path"]))
        if actual["sha256"] != record["sha256"]:
            raise ValueError(f"Frozen M5 input differs for {key}: {actual}")
        yield key, actual


def preflight(out):
    out.mkdir(exist_ok=True)
    start = now()
    frozen = json_read(M5 / "M5_inputs.json")
    if previous.sha(Path(previous.__file__)) != frozen["driver_sha256"]:
        raise ValueError("Original Phase II measure.py differs from the archived driver SHA")
    all_inputs = dict(verified_input_receipt(frozen))
    if frozen != json_read(HISTORY / "results/M5_inputs.json"):
        raise ValueError("Phase II local and repository M5 input metadata differ")
    manifest = HISTORY / "deliverables.sha256"
    if previous.sha(manifest) != "779519d24e90968da71f9a42c0a5643a58adb6f9ad1fd9ed75d15ccf86742619":
        raise ValueError("Archived M5 output manifest SHA differs from Phase II experiment registry")
    checked = {}
    for line in manifest.read_text().splitlines():
        expected, relative = line.split("  ", 1)
        if "/results/arms/" not in relative:
            continue
        path = HISTORY / "results/arms" / Path(relative).name
        actual = digest_info(path)
        if actual["sha256"] != expected:
            raise ValueError(f"Historical arm artifact SHA mismatch: {path}")
        checked[path.name] = actual
    if len(checked) != 64 or sum("_area_4000000_" in name for name in checked) != 12:
        raise ValueError("Prior matrix should contain 32 JSON/NPZ pairs, including six 4M arms")
    versions = {"python": sys.version, "numpy": np.__version__, "open3d": o3d.__version__,
                "scipy": previous.scipy.__version__}
    if any(versions[package] != frozen[package] for package in ("numpy", "open3d", "scipy")):
        raise ValueError(f"Numerical environment disagrees with Phase II: {versions}")
    sources = {name: digest_info(M5 / name) for name in ("measure.py", "summarize.py", "M5_inputs.json",
                "confidence_intervals/bootstrap_protocol.json", "confidence_intervals/paired_deltas.csv")}
    receipt = {"checked_utc_start": start, "checked_utc_end": now(), "frozen_inputs": all_inputs,
               "previous_artifacts_manifest": digest_info(manifest),
               "historical_arm_artifacts": checked, "phaseII_sources_and_publication": sources,
               "software": versions, "python_executable": sys.executable,
               "capacity": {"affinity": sorted(os.sched_getaffinity(0)),
                            "disk_available_bytes": os.statvfs(out).f_bavail * os.statvfs(out).f_frsize,
                            "meminfo": [line for line in Path("/proc/meminfo").read_text().splitlines()
                                        if line.startswith(("MemTotal:", "MemAvailable:", "SwapFree:"))]}}
    previous.write(out / "preflight.json", receipt)
    print(f"Verified {len(all_inputs)} source inputs, {len(checked)} historical per-arm files and {versions}")


def prepare(out):
    results = out / "results"
    results.mkdir()
    (results / "arms").mkdir()
    started = now()
    start = time.perf_counter()
    _, _, _, target, _, metadata = previous.fixtures(WORK, results)
    frozen = json_read(M5 / "M5_inputs.json")
    for key in ("inputs", "mesh_identity", "work_to_scan", "work_to_scan_scale", "official_crop_axis",
                "voxel_m", "scan_voxels", "scan_bounds_m", "thresholds_strict_mm", "block_m",
                "block_origin_scan_m", "histogram_width_mm", "histogram_overflow_mm"):
        if json.loads(json.dumps(metadata[key])) != frozen[key]:
            raise ValueError(f"Reloaded fixture changed {key}")
    ids, inverse = previous.blocks(target)
    expected_arm = HISTORY / "results/arms/base_60k_area_4000000_42.npz"
    with np.load(expected_arm, allow_pickle=False) as published:
        if not np.array_equal(ids, published["scan_id"]) or not np.array_equal(
                np.bincount(inverse, minlength=len(ids)), published["scan_count"]):
            raise ValueError("Reloaded scan spatial support differs from Phase II")
    cache = results / "scan_xyz.npy"
    np.save(cache, target, allow_pickle=False)
    block_cache = results / "scan_blocks.npz"
    np.savez_compressed(block_cache, ids=ids, inverse=inverse)
    metadata.update({
        "started_utc": started, "finished_utc": now(), "setup_wall_seconds": time.perf_counter() - start,
        "setup_peak_rss_mib": previous.rss_mib("VmHWM"), "budgets": list(BUDGETS),
        "frozen_reference": [digest_info(cache), digest_info(block_cache)],
        "reloaded_scan_block_count": len(ids), "input_verification": digest_info(out / "preflight.json"),
        "extension_source": digest_info(Path(__file__)), "role": "Phase III new area samples",
    })
    previous.write(results / "M5_inputs.json", metadata)
    print(f"Reopened {len(target):,} scan voxels spanning {len(ids)} occupied scan blocks; mesh counts and Sim(3) match Phase II.")


def arm(out, name, budget, seed):
    if len(os.sched_getaffinity(0)) != WORKERS:
        raise RuntimeError("Use four logical CPU cores for the serial measurements")
    started = now()
    start = time.perf_counter()
    results = out / "results"
    meta = json_read(results / "M5_inputs.json")
    arm_name = f"{name}_area_{budget}_{seed}"
    arm_dir = results / "arms"
    json_path = arm_dir / (arm_name + ".json")
    if json_path.exists() or json_path.with_suffix(".npz").exists():
        raise FileExistsError(json_path)
    meshfile, cropfile = [Path(meta["inputs"][key]["path"]) for key in (name, "crop")]
    mesh = o3d.io.read_triangle_mesh(str(meshfile))
    counts = [len(mesh.vertices), len(mesh.triangles)]
    expected_mesh = meta["mesh_identity"][name]
    if counts != [expected_mesh["vertices"], expected_mesh["triangles"]]:
        raise ValueError(f"Mesh native readback failed: {name}")
    crop = o3d.visualization.read_selection_polygon_volume(str(cropfile))
    target = np.load(results / "scan_xyz.npy", mmap_mode="r", allow_pickle=False)
    with np.load(results / "scan_blocks.npz", allow_pickle=False) as cached:
        blocks = cached["ids"], cached["inverse"]
    if target.shape != (meta["scan_voxels"], 3) or target.dtype != np.float64:
        raise ValueError("Unexpected persisted reference precision or shape")
    tree = cKDTree(target)
    fixture_s = time.perf_counter()-start
    row = previous.run_case(name, mesh, "area", budget, seed, np.array(meta["work_to_scan"]),
                            crop, target, tree, blocks, arm_dir, WORKERS)
    row.update(started_utc=started, finished_utc=now(),
               reference_and_tree_wall_seconds=fixture_s, total_python_wall_seconds=time.perf_counter() - start,
               arm_driver_sha256=previous.sha(Path(__file__)), score_driver_sha256=meta["driver_sha256"],
               frozen_reference_sha256=meta["frozen_reference"][0]["sha256"],
               blocks_sha256=previous.sha(arm_dir / row["blocks_npz"]))
    previous.write(json_path, row)
    print(f"{arm_name} F5={row['fscore_5mm']:.7f} "
          f"wall={row['wall_seconds']:.2f}s peak={row['peak_rss_mib']:.1f}MiB", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(required=True, dest="stage")
    for stage in ("preflight", "prepare"):
        stages.add_parser(stage).add_argument("out", type=Path)
    case = stages.add_parser("arm")
    case.add_argument("out", type=Path)
    case.add_argument("mesh", choices=previous.MESHES)
    case.add_argument("budget", type=int, choices=BUDGETS)
    case.add_argument("seed", type=int, choices=previous.SEEDS)
    args = parser.parse_args()
    if args.stage == "preflight":
        preflight(args.out)
    elif args.stage == "prepare":
        prepare(args.out)
    else:
        arm(args.out, args.mesh, args.budget, args.seed)


if __name__ == "__main__":
    main()
