"""Separate consistency of the evidence from the frozen H2 numerical verdict."""
import csv
from math import isclose, isfinite

from .runtime import read, sha

# Independent copy of the bounds in study/phase12/protocol.md. A mismatch with
# the scorer is an invalid evaluation, not a second chance to pass the gate.
LIMITS = {"psnr_db": (">=", 21.93), "lpips_alex": ("<=", .243),
          "coverage": (">=", .99), "own_z_p50_m": ("<=", .0217), "own_z_p90_m": ("<=", .1002)}


def require(test, message):
    if not test:
        raise ValueError(message)


def near(a, b):
    return isfinite(a) and isfinite(b) and isclose(a, b, rel_tol=0, abs_tol=1e-9)


def verdict(report, groups):
    joint = report["equal_weight_joint"]
    require(joint["weights"] == {"legacy": .5, "extra": .5}
            and set(report["gates"]) == set(LIMITS) and set(groups) == {"legacy", "extra"},
            "Wrong evaluation groups, keys or weights")
    failed = []
    for key, (operator, threshold) in LIMITS.items():
        metric = (groups["legacy"][key] + groups["extra"][key]) / 2
        gate = report["gates"][key]
        ok = metric >= threshold if operator == ">=" else metric <= threshold
        require((gate["operator"], gate["threshold"]) == (operator, threshold)
                and near(metric, gate["value"]) and near(metric, joint[key])
                and gate["status"] == ("PASS" if ok else "FAILED"),
                f"Wrong threshold, aggregate or verdict for {key}")
        if not ok:
            failed.append(key)
    status = "FAILED" if failed else "PASS"
    require(report["status"] == status, "H2 report does not reflect the frozen gates")
    return {"numeric_status": status, "failed_metrics": failed, "evidence_status": "PASS"}


def audit_evaluation(run, report):
    import numpy as np
    from .model_survey import open_surveys

    folder = run / "evaluate"
    require((report["arm"], report["iteration"], report["resolution"], report["sh_degree"],
             report["rasterize_mode"]) == ("H2", 50000, [640, 480], 3, "classic"),
            "Not the frozen H2 evaluation")
    with (folder / "per_frame.csv").open(newline="") as stream:
        ledger = list(csv.DictReader(stream))
    cameras = read(folder / "camera_ledger.json")
    paths = (folder / "render.sha256").read_text().splitlines()
    hashes = {p: h for h, p in (line.split("  ", 1) for line in paths)}
    require(len(ledger) == len(paths) == len(hashes) == 182 and set(cameras) == {"legacy", "extra"},
            "Incomplete or duplicate development frames")
    results, counts = {}, {}
    for split, survey in open_surveys(run).items():
        summary = report["groups"][split]
        rows = {int(row["frame_id"]): row for row in ledger if row["split"] == split}
        require(len(rows) == len(cameras[split]) == 91 and set(rows) == set(survey.holdout)
                and sha(survey.path / "survey.npz") == report["inputs_sha256"]["camera_archives"][split],
                f"Different camera ledger for {split}")
        measured_pixels, errors = 0, []
        for frame, row in rows.items():
            name = f"render/{split}/{frame:03d}.npz"
            camera = cameras[split][str(frame)]
            require(sha(folder/name) == hashes[name] and camera["c2w"] == survey.rgb_poses[frame].tolist()
                    and all(camera[k] == survey.rows[frame][k] for k in ("rgb", "depth")),
                    f"Changed source, pose or render for {name}")
            depth, valid = survey.registered_depth(frame, 640, 480)
            with np.load(folder/name, allow_pickle=False) as saved:
                z, alpha = saved["depth"], saved["alpha"]
            require(z.shape == alpha.shape == depth.shape and np.isfinite(z).all() and np.isfinite(alpha).all(),
                    f"Invalid depth or opacity in {name}")
            hit = valid & (z > 0) & (alpha >= .6)
            numerator, denominator = int(hit.sum()), int(valid.sum())
            require(numerator == int(row["own_z_pixels"]) and denominator == int(row["measured_pixels"])
                    and 0 < numerator <= denominator and near(numerator/denominator, float(row["coverage"])),
                    f"Depth mask does not match the raw measurement in {name}")
            measured_pixels += denominator
            errors.append(np.abs(z[hit] - depth[hit]))
        pooled = np.concatenate(errors)
        p50, p90 = np.percentile(pooled, [50, 90])
        values = {k: float(np.mean([float(v[k]) for v in rows.values()])) for k in ("psnr_db", "lpips_alex")}
        values.update(coverage=len(pooled)/measured_pixels, own_z_p50_m=float(p50), own_z_p90_m=float(p90))
        require(summary["measured_pixels"] == measured_pixels and summary["own_z_pixels"] == len(pooled)
                and all(near(x, summary[k]) for k, x in values.items()), f"Bad summary for {split}")
        counts[split] = {"supported": len(pooled), "measured": measured_pixels}
        results[split] = values
        del pooled, errors
    return {**verdict(report, results), "recounted_depth_pixels": counts}
