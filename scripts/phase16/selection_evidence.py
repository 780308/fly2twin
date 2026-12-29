"""Report comparable ICL reconstruction products, frame quality, and CPU costs."""
import argparse
from collections import Counter
from itertools import combinations
import numpy as np

from scripts.phase12.runtime import fingerprint, read, sha, write
from scripts.phase15.select_worker import save_table
from scripts.phase16.selection import NEW, OLD, R15, R16, assignments, optical_yaw, rows
from scripts.phase16.selection_build import DEV_PLAN, GALLERY_PLAN, POOL


BASELINES = ("M36", "G36", "T36", "R36_13", "R36_37", "R36_73")
OLD_BUILD = R15 / "build_001"
STAGES = ("inputs", "build", "package", "validate", "observe", "diagnostic", "quality")
QUALITY_COUNTS = ("reference", "paired", "good", "good05", "missing", "excess")


def receipt(run, stage, group):
    path = run / "_state" / stage / (group + ".json")
    content = read(path)
    if content["exit"] != 0 or content["status"] != "complete":
        raise ValueError(f"Incomplete {path}")
    return content, path


def current_source():
    manifest = read(POOL / "manifest.json")
    frames = {r["id"]: r for r in manifest["frames"]}
    assert len(frames) == 724 and manifest["depth_scale"] == 5000
    return frames


def verify_group(run, group, expected, sensor):
    path = run / "inputs" / group / "manifest.json"
    data = read(path)
    identifiers = [r["id"] for r in data["frames"]]
    assert identifiers == expected and len(identifiers) == len(set(identifiers)) == 362
    assert len({r["site"] for r in data["frames"]}) == 362
    assert all({k: sensor[r["id"]]["sha256"][k] for k in ("rgb", "depth")} == r["sha256"]
               and sensor[r["id"]]["c2w"] == r["c2w"]
               and sensor[r["id"]]["K"] == r["K"] for r in data["frames"])
    manifest = run / "observe" / group / "gallery/manifest.json"
    gallery = read(manifest)
    assert gallery["requests_sha256"] == sha(GALLERY_PLAN) and gallery["errors"] == 0
    assert [r["id"] for r in gallery["frames"]] == [r["id"] for r in read(GALLERY_PLAN)["frames"]]
    reopened = read(run / "validate" / group / "reopen.json")
    assert reopened["status"] == "PASS" and reopened["group"] == group
    assert reopened["dependencies"] == gallery["model"]
    parents = receipt(run, "build", group)[0]
    assert parents["read_count"] == 725
    build = read(run / "build" / group / "audit.json")
    assert build["input_sha256"] == sha(path) and build["input_frames"] == 362
    return data, gallery, reopened, build


def compare_repeat(run, out):
    old_groups = read(OLD / "selection/icl/groups.json")
    new_groups = read(NEW / "groups.json")
    sensor = current_source()
    assert old_groups["T36"] == new_groups["T36"]
    older = verify_group(OLD_BUILD, "T36", old_groups["T36"], sensor)
    newer = verify_group(run, "T36", new_groups["T36"], sensor)
    assert older[0] == newer[0]
    pairs = list(zip(older[1]["frames"], newer[1]["frames"], strict=True))
    rgb_changed = [a["id"] for a, b in pairs if a["rgb_sha256"] != b["rgb_sha256"]]
    z_changed = [a["id"] for a, b in pairs if a["z_sha256"] != b["z_sha256"]]
    geometry_changed = {key: [older[2][key], newer[2][key]]
                        for key in ("model", "atlas", "layout", "rig_sha256", "dependencies")
                        if older[2][key] != newer[2][key]}
    historical_code = receipt(OLD_BUILD, "build", "T36")[0]["code"]
    current_code = receipt(run, "build", "T36")[0]["code"]
    source_changes = sorted(k for k in historical_code.keys() | current_code.keys()
                            if historical_code.get(k) != current_code.get(k))
    summary = {
        "old_run": str(OLD_BUILD), "run": str(run),
        "rgbd_rows": len(newer[0]["frames"]), "rgbd_rows_identical": True,
        "gallery_rows": len(pairs), "gallery_rgb_changed_ids": rgb_changed, "gallery_z_changed_ids": z_changed,
        "reopened_geometry_source_changes": geometry_changed, "build_worker_sources_with_changed_sha256": source_changes,
        "new_gallery_manifest_sha256": sha(run / "observe/T36/gallery/manifest.json"),
        "old_gallery_manifest_sha256": sha(OLD_BUILD / "observe/T36/gallery/manifest.json"),
        "reopen_status": newer[2]["status"],
    }
    write(out / "reconstruction_repeat_T36.json", summary)
    print({k: summary[k] for k in ("rgbd_rows", "gallery_rows", "gallery_rgb_changed_ids", "gallery_z_changed_ids")})


def quality_records(run, group, history):
    frame_path = run / "quality" / group / "frames.csv"
    quality_audit = read(frame_path.with_name("audit.json"))
    observed = run / ("observe" if history else "diagnostic") / group / "dev/manifest.json"
    assert quality_audit["parents"] == {"A_" + group: sha(observed)}
    assert quality_audit["request"] == sha(DEV_PLAN) and quality_audit["failed"] == 0
    camera_ids = {r["id"] for r in read(DEV_PLAN)["frames"]}
    frames = rows(frame_path)
    assert len(frames) == len(camera_ids) == 160 and {r["id"] for r in frames} == camera_ids
    assert all(int(r["reference"]) > 0 and 0 <= int(r["good05"]) <= int(r["good"]) <= int(r["paired"])
               and int(r["reference"]) == int(r["missing"]) + int(r["good"]) + int(r["excess"]) for r in frames)
    return frames


def quality_summary(group, frames, run_type):
    output = []
    for height in ("18", "140"):
        for segment in ("all", "dev0", "dev1", "dev2", "dev3"):
            subset = [r for r in frames if r["height_cm"] == height
                      and (segment == "all" or r["segment"] == segment)]
            assert len(subset) == (40 if segment == "all" else 10)
            counts = {field: sum(int(r[field]) for r in subset) for field in QUALITY_COUNTS}
            output.append(dict(run_type=run_type, group=group, height_cm=height, segment=segment,
                               frames=len(subset), **counts, q20=counts["good"] / counts["reference"],
                               q5=counts["good05"] / counts["reference"],
                               missing_rate=counts["missing"] / counts["reference"],
                               frame_mean_q20=float(np.mean([int(r["good"]) / int(r["reference"]) for r in subset])),
                               frame_mean_q5=float(np.mean([int(r["good05"]) / int(r["reference"]) for r in subset])),
                               frame_mean_missing=float(np.mean([int(r["missing"]) / int(r["reference"]) for r in subset])),
                               frame_mean_psnr_db=float(np.mean([float(r["psnr_db"]) for r in subset])),
                               frame_mean_lpips=float(np.mean([float(r["lpips"]) for r in subset]))))
    return output


def stage_costs(run, group, history):
    result = []
    for stage in STAGES:
        if stage == "diagnostic" and history:
            continue
        state, path = receipt(run, stage, group)
        products = run / stage / group
        trace = run / "_attempts" / state["attempt"] / stage / group / "open.trace"
        result.append(dict(group=group, run=run.name, run_type="historical" if history else "rebuilt", stage=stage,
                           wall_s=state["seconds"], worker_cpu_s=state["worker_cpu_s"],
                           peak_rss_kib=state["peak_rss_kib"],
                           output_bytes=sum((products / p).stat().st_size for p in state["files"]),
                           source_commit=state["source"]["head"], parent_digest=fingerprint(state["parents"]),
                           identity=state["identity"], product=state["product"], reads=state["read_count"],
                           trace=str(trace), trace_sha256=sha(trace), receipt=str(path), receipt_sha256=sha(path)))
    return result


def table_row(metadata, group, expected, sensor, run, history):
    raw, gallery, reopened, audit = verify_group(run, group, expected, sensor)
    frames = raw["frames"]
    source_low = [r for r in frames if r["height_m"] == .18]
    setup, _, budget = assignments(metadata, [r["site"] for r in source_low])
    if setup != expected:
        raise ValueError("Construction order differs from the frozen station order")
    near = 0
    near_yaw = 0
    for left, right in combinations(source_low, 2):
        if np.linalg.norm(np.subtract(left["base_xy_m"], right["base_xy_m"])) > .35:
            continue
        near += 1
        yaw_diff = (optical_yaw(left) - optical_yaw(right)) % 360
        near_yaw += min(yaw_diff, 360 - yaw_diff) <= 45
    stages = stage_costs(run, group, history)
    total = sum(r["wall_s"] for r in stages)
    observation_bytes = next(r["output_bytes"] for r in stages if r["stage"] == "observe")
    return dict(group=group, run=run.name, run_type="historical" if history else "rebuilt",
                acquired_frames=len(frames), scout_high=budget["scout_high"],
                additional_high=budget["additional_high"], additional_low=budget["additional_low"],
                effective_frames=audit["effective_frames"], atlas_slots=audit["atlas_slots"],
                low_slots=audit["low_slots"], low_assigned_m2=audit["low_area_m2"], total_assigned_m2=audit["assigned_m2"],
                total_mesh_m2=audit["total_m2"], triangles=audit["geometry"]["triangles"],
                straight_xy_m=budget["straight_xy_m"], height_switches=budget["height_switches"],
                distinct_low_bases=budget["unique_low_bases"],
                near_low_base_pairs_0p35m=near, near_low_base_and_yaw_pairs_0p35m_45deg=near_yaw,
                low_yaw_histogram=str(budget["low_optical_yaw_deg"]), low_strata_histogram=str(budget["low_stratum"]),
                gallery_frames=len(gallery["frames"]), stage_total_wall_s=total,
                build_package_reopen_s=sum(r["wall_s"] for r in stages if r["stage"] in ("build", "package", "validate")),
                bundle_bytes=sum(r["output_bytes"] for r in stages), observation_bytes=observation_bytes,
                peak_worker_kib=max(r["peak_rss_kib"] for r in stages), mesh_sha256=reopened["model"],
                atlas_sha256=reopened["atlas"], layout_sha256=reopened["layout"],
                fixed_rig_sha256=reopened["rig_sha256"]), stages


def report(run, out, quota):
    sensor = current_source()
    baseline = read(OLD / "selection/icl/groups.json")
    chosen = read(NEW / ("groups.json" if quota is None else f"groups_quota{quota}.json"))
    metadata = read(OLD / "tables/selector_input.json")
    groups = [(OLD_BUILD, k, True, baseline[k]) for k in BASELINES]
    groups.extend((run, k, False, v) for k, v in chosen.items())
    costs, stages, quality, per_frame = [], [], [], []
    for parent, group, history, expected in groups:
        row, group_stages = table_row(metadata, group, expected, sensor, parent, history)
        frames = quality_records(parent, group, history)
        costs.append(row)
        stages.extend(group_stages)
        quality.extend(quality_summary(group, frames, row["run_type"]))
        per_frame.extend(dict(run_type=row["run_type"], group=group, **{
            field: r[field] for field in ("id", "segment", "height_cm", *QUALITY_COUNTS, "psnr_db", "lpips")
        }) for r in frames if r["height_cm"] in ("18", "140"))
    tag = "" if quota is None else f"_quota{quota}"
    save_table(out / f"builds{tag}.csv", costs)
    save_table(out / f"build_stages{tag}.csv", stages)
    save_table(out / f"quality{tag}.csv", quality)
    save_table(out / f"quality_frames{tag}.csv", per_frame)
    if quota is None:
        repeated = {(r["id"], r["run_type"]): r for r in per_frame if r["group"] == "T36"}
        drift = [key for key, run_type in repeated if run_type == "historical"
                 and any(repeated[key, run_type][k] != repeated[key, "rebuilt"][k]
                         for k in (*QUALITY_COUNTS, "psnr_db", "lpips"))]
        write(out / "reconstruction_repeat_T36_quality.json",
              {"compared_frames_low_high": 80, "frames_with_quality_drift": drift})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="build_001")
    parser.add_argument("--t36-only", action="store_true")
    parser.add_argument("--quota", choices=[36, 18], type=int)
    args = parser.parse_args()
    run = (R16 / args.run).resolve()
    if run.parent != R16 or not run.name.startswith("build_"):
        raise ValueError("Expected a Phase XVI build run directory")
    if args.t36_only:
        compare_repeat(run, NEW)
    else:
        report(run, NEW, args.quota)


if __name__ == "__main__":
    main()
