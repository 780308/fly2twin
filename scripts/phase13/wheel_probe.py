"""Exploratory, unchanged, guarded CPU wheel runs on both frozen automatic routes."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np

from scripts.phase6.dynamics.safety import MapGuard
from .wheels import both
from scripts.phase12.runtime import REPO, fingerprint, gpu, now, query, read, revision, sha, storage, write


def precheck(guard, points):
    points = np.asarray(points, dtype=float)[:, :2]
    if len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("Invalid points")
    gaps = [float(guard.clearance(a, b)) for a, b in zip(points, points[1:]) if not np.array_equal(a, b)]
    if not gaps:
        raise ValueError("Zero length route")
    return dict(samples_xy_m=points.tolist(), gaps_after_radius_m=gaps, minimum_m=min(gaps),
                required_m=guard.margin, radius_m=guard.radius,
                status="ELIGIBLE" if min(gaps) >= guard.margin else "PRECHECK_REJECTED")


def poses_and_camera(run, drive, out):
    import cv2
    from .mesh import Mesh
    from .onboard import poses, manifest
    from scripts.phase12.appearance import write_rgb

    start = monotonic()
    cv2.setNumThreads(1)
    views = poses(drive)
    indices = np.rint(np.linspace(0, len(views)-1, 9)).astype(int)
    if len(set(indices)) != 9:
        raise ValueError("Too few states for a nine-frame sample")
    chosen = [views[i] for i in indices]
    write(out/"requests.json", manifest(chosen))
    sensor = Mesh(run/"A/scene/scene.usda")
    logs = []
    for row in chosen:
        t = monotonic()
        image, z, alpha = sensor(np.array(row["c2w"]), np.array(row["K"]), row["width"], row["height"])
        ms = 1000*(monotonic()-t)
        if not np.isfinite(z).all() or image.shape != (480, 640, 3):
            raise ValueError("Invalid output")
        valid = (z > 0) & (alpha >= .6)
        path = out/(row["id"]+".png")
        write_rgb(path, image)
        np.savez(path.with_suffix(".npz"), z=z, valid=valid)
        logs.append(dict(id=row["id"], tick=row["tick"], timestamp_s=row["timestamp_s"], image=path.name,
                         sha256=sha(path), depth_sha256=sha(path.with_suffix(".npz")), valid=int(valid.sum()),
                         pixels=z.size, valid_fraction=float(valid.mean()), backend=sensor.backend,
                         depth_source=sensor.depth_source, latency_ms=ms, phase=row["phase"]))
    return dict(samples=logs, available_poses=len(views), cameras_sha256=sha(out/"requests.json"),
                seconds=monotonic()-start, first_seconds=logs[0]["latency_ms"]/1000)


def verify(pkg, drive):
    data = read(drive/"physics_validation.json")
    for name, digest in data["stage_assets_sha256"].items():
        if sha(pkg/name) != digest:
            raise ValueError(f"Simulator used changed package dependency {name}")
    n = data["native_metrics"]
    with (drive/"trajectory_tum_patrol.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (drive/"contacts_tum_patrol.csv").open() as f:
        contacts = list(csv.DictReader(f))

    def field(k):
        return np.array([float(row[k]) for row in rows])

    if len(rows) != n["samples_n"] or len(rows) != n["physx_steps_n"]+1:
        raise ValueError("Trajectory length mismatch")
    if data["trajectory_rate_hz"] != 120:
        raise ValueError("Changed solver rate")
    np.testing.assert_allclose(field("t_s"), np.arange(len(rows))/120, rtol=0, atol=1e-9)
    xy = np.stack([field("x_m"), field("y_m")], axis=1)
    actual = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
    route = read(pkg/"route.json")
    error = float(np.linalg.norm(xy[-1]-route["waypoints_xy_m"][-1]))
    gap = float(field("map_swept_clearance_m").min())
    np.testing.assert_allclose([actual, error, gap],
                               [n["path_length_m"], n["end_error_m"], n["min_map_swept_clearance_m"]], atol=1e-8)
    end = field("t_s") >= field("t_s")[-1]-.5
    speed = float(field("speed_m_s")[end].max())
    yaw = float(abs(field("wz_rad_s")[end]).max())
    wheels = both(field)
    support = n["supported_after_settling_samples_n"]/n["after_settling_samples_n"]
    gates = dict(native=data["status"] == "PASS" and all(data["criteria"].values()),
                 wheels=all(min(w["accumulated_abs_rad"], w["integrated_speed_abs_rad"]) > 1 for w in wheels.values()),
                 reached=error <= .025 and data["criteria"]["completed_all_waypoints"],
                 clearance=gap >= .12071067811865475, support=support >= .975, brake=speed < .02 and yaw <= .08,
                 guard=n["guard_stops_n"] == 0, nonsupport=data["all_nonsupport_contact_rows_n"] == 0
                 and not any(r["kind"] == "collision" for r in contacts) and n["collision_events_n"] == 0)
    return dict(gates={k: bool(v) for k, v in gates.items()}, status="PASS" if all(gates.values()) else "FAIL",
                ticks=len(rows), steps=len(rows)-1, rate=120, case=read(drive/"case_spec.json")["case"]["id"],
                planned_m=route["route_length_m"], actual_m=actual, end_error_m=error, min_clearance_m=gap,
                supported=n["supported_after_settling_samples_n"], after_settling=n["after_settling_samples_n"],
                support_fraction=support, contacts=len(contacts), nonsupport=data["all_nonsupport_contact_rows_n"],
                guard_stops=n["guard_stops_n"], peak_final_speed_m_s=speed, peak_final_yaw_rad_s=yaw,
                wheel_rotation=wheels, hashes={p: sha(drive/p) for p in (
                    "case_spec.json", "physics_validation.json", "contacts_tum_patrol.csv",
                    "trajectory_tum_patrol.csv", "rigid_link_poses.jsonl", "code.sha256")})


def execute(scene, root, out):
    run = root/scene/"run_001"
    cfg = read(run/"run.json")["config"]
    out.mkdir(parents=True)
    pkg = run/"A/scene"
    if query("docker", "image", "inspect", cfg["image"], "--format", "{{.Id}}") != cfg["image_id"]:
        raise ValueError("Isaac image no longer matches the signed run")
    asset = read(run/"state/A.json")
    if asset["status"] != "complete" or any(sha(run/"A"/k) != v for k, v in asset["files"].items()):
        raise ValueError("Unsigned or changed A scene")
    if read(pkg/"package_receipt.json")["scene"] != scene or sha(run/"navigation/route.json") != sha(pkg/"route.json"):
        raise ValueError("This is not the frozen plan")
    model = read(pkg/"model.json")
    guard = MapGuard(pkg/"costmap.npz", model)
    checked = precheck(guard, read(pkg/"route.json")["waypoints_xy_m"])
    book = dict(scene=scene, source=str(pkg), input_sha256=asset["product"], started=now(), pid=os.getpid(),
                gpu=gpu(), free_gib=storage(cfg, out), cpu_only=True, guard=checked,
                code=revision(), wheel_probe_sha256=sha(Path(__file__)), image=cfg["image_id"])
    if scene == "fr3":
        chosen = ("s2-02", "s2-05", "s4-04", "s4-13")
        path = root/"physical/admission_001/pass_01/fr3/dev/admission/admission.json"
        d = read(path)
        if d["inputs"]["queries_sha256"] != sha(run/"queries/paths.json"):
            raise ValueError("Frozen path mismatch")
        book["D_candidates_no_steps"] = {p["id"]: precheck(guard, [p["start"], *p["waypoints"], p["goal"]])
                                          for p in d["paths"] if p["id"] in chosen and p["waypoints"]}
        if set(book["D_candidates_no_steps"]) != set(chosen):
            raise ValueError("D candidates missing")
        book["D_sha256"] = sha(path)
    if checked["status"] != "ELIGIBLE":
        write(out/"record.json", dict(book, status=checked["status"], steps=0))
        return False
    cmd = ["bash", str(REPO/"scripts/phase9/navigation/run.sh"), str(pkg/"scene.usda"), "dry", str(out/"drive")]
    env = dict(os.environ, PHASE9_ISAAC_IMAGE=cfg["image"], PHASE9_WORK_ROOT=cfg["work"],
               FLY2TWIN_PHASE12_JOB=fingerprint(str(out)))
    start = monotonic()
    with (out/"driver.log").open("x") as log:
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        book.update(command=cmd, driver_pid=proc.pid, status="RUNNING")
        write(out/"record.json", book)
        code = proc.wait()
    book.update(drive_s=monotonic()-start, exit_code=code, status="FAILED" if code else "READBACK")
    write(out/"record.json", book)
    if code:
        return False
    drive = out/"drive"
    verified = verify(pkg, drive)
    book.update(physical=verified, status=verified["status"])
    if verified["status"] == "PASS":
        book["camera"] = poses_and_camera(run, drive, out)
    book.update(ended=now(), combined_s=monotonic()-start)
    write(out/"record.json", book)
    print(scene, verified["status"], verified["actual_m"], verified["end_error_m"], verified["min_clearance_m"])
    return book["status"] == "PASS"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.resolve().mkdir(parents=True)
    complete = []
    for scene in ("fr3", "icl"):
        try:
            complete.append(execute(scene, args.root.resolve(), args.out.resolve()/scene))
        except Exception:
            import traceback
            traceback.print_exc()
            complete.append(False)
    if not all(complete):
        raise SystemExit(1)
