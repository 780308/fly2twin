"""Verify independent TUM solver traces against the inputs and summarize both cases."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def check(result, condition):
    if not result:
        raise ValueError(condition)


def verify(out, tum, s20):
    summary = {}
    experiment = load(tum / "replay.json")
    cases = {c["id"]: c for c in experiment["cases"]}
    for name in ("closed_loop", "narrow"):
        folder = out / name
        metrics = load(folder / "physx_execution.json")
        result, = metrics["executions"]
        case = cases[name]
        check(result["id"] == name and result["status"] == "PASS", name)
        hashes = metrics["model_files_sha256"]
        for asset in ("model.json", "burger_dynamics.usda", "dynamic_scene.usdc", "costmap.npz", "replay.json"):
            check(digest(tum / asset) == hashes[asset], f"{name}: input {asset}")
        for asset in ("model.json", "burger_dynamics.usda"):
            check(digest(s20 / asset) == hashes[asset], f"{name}: S20 {asset}")
        for field in ("trajectory", "contact"):
            file = folder / result[field + "_file"]
            check(digest(file) == result[field + "_sha256"], str(file))
        with (folder / result["trajectory_file"]).open() as stream:
            rows = list(csv.DictReader(stream))
        with (folder / result["contact_file"]).open() as stream:
            contacts = list(csv.DictReader(stream))
        check(contacts and all(r["collider"] == "/World/Collision/Floor" and r["kind"] == "ground"
                               for r in contacts), f"{name}: non-floor contact / missing support")
        xy = [(float(r["x_m"]), float(r["y_m"])) for r in rows]
        check(all(int(r["tick"]) == i and abs(float(r["t_s"]) - i/120) < 1e-8 for i, r in enumerate(rows)),
              f"{name}: missing ticks or incorrect timebase")
        length = sum(math.dist(a, b) for a, b in zip(xy, xy[1:]))
        end_error = math.dist(xy[-1], case["waypoints_xy_m"][-1])
        check(abs(length - result["path_length_m"]) < 1e-8 and abs(end_error - result["end_error_m"]) < 1e-8,
              f"{name}: trajectory readback")
        summary[name] = {
            "planned_m": case["planned_length_m"], "actual_m": length, "goal_error_m": end_error,
            "duration_s": float(rows[-1]["t_s"]), "pose_rows": len(rows), "ground_contact_rows": len(contacts),
            "non_ground_contacts": 0, "tracking_rmse_m": result["tracking_rmse_m"],
            "tracking_rows": result["tracking_samples_n"], "min_swept_clearance_m": result["min_map_swept_clearance_m"],
            "gravity_m_s2": metrics["gravity_m_s2"], "input_sha256": hashes,
            "trajectory_sha256": result["trajectory_sha256"], "contact_sha256": result["contact_sha256"],
            "kit_image_id": (folder / "isaac_image_id.txt").read_text().strip(),
        }
    (out / "verification.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
