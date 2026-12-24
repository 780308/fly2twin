"""Inspect data-dependent effects of varying the camera distribution on the frozen H2 recipe."""
import argparse
import math
from pathlib import Path

import numpy as np

from scripts.phase12.runtime import fingerprint,sha,read,write


def check(run, group):
    arm = run/"train"/group/"fit"
    cfg = read(arm/"config.json")
    spec = read(arm.parent/"training_spec.json")
    for key in ("source_commit","init_sha256","cache_receipt_sha256","source_cameras_sha256"):
        cfg.pop(key)
    views = read(run/"inputs"/group/"manifest.json")["frames"]
    xyz = np.asarray([v["c2w"] for v in views],dtype=np.float32)[:,:3,3]
    extent = float(np.percentile(np.linalg.norm(xyz-xyz.mean(axis=0),axis=1),95))
    initial = extent*1.6e-4
    curve = read(arm/"curve.json")
    decay = cfg["planned_iterations"]
    if decay != 30000 or cfg["lr_means_exp_factor"] != .01 or cfg["max_gaussians"] != 1500000:
        raise ValueError("Wrong H2 parameters")
    stop = curve[-1]["iteration"]
    if stop not in (30000,50000):
        raise ValueError("Use a completed H2 endpoint")
    for record in curve:
        target = initial*.01**(min(record["iteration"],decay)/decay)
        if not math.isclose(target,record["lr_means"],rel_tol=2e-6):
            raise ValueError("Measured location rate differs from fixed H2 formula")
    topology = read(arm/"topology.json")
    counts = {r["iteration"]:int(r.get("growth_skipped_at_cap",0)) for r in topology}
    seed = read(run/"seed"/group/"H2.json")
    return dict(fit_config_without_input_digests=cfg,recipe_sha256=fingerprint(cfg),
                implementation_sha256=fingerprint(spec["source_sha256"]),group=group,
                camera_extent_m=extent,initial_mean_lr=initial,terminal_mean_lr=curve[-1]["lr_means"],
                max_skipped_in_one_update=max(counts.values()),first_capped=min((k for k,v in counts.items() if v),default=None),
                updates_skipping_growth=sum(v>0 for v in counts.values()),growth_events_skipped=sum(counts.values()),
                topology_records=len(counts),topology_sha256=sha(arm/"topology.json"),curve_sha256=sha(arm/"curve.json"),
                iteration=stop,gaussians=curve[-1]["gaussians"],seed_count=seed["point_count"],
                seed_occupied=seed["occupied_voxels"],seed_method=seed["voxel_width_m"],
                init_seed=spec["initialization_seed"],train_seed=spec["training_seed"],
                rgb_only_frames=len(spec["depth_support"]["rgb_only_frames"]))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    report = {g:check(args.root,g) for g in ("H","M90")}
    for key in ("recipe_sha256","implementation_sha256","seed_count","seed_method","init_seed","train_seed","iteration"):
        if report["H"][key] != report["M90"][key]:
            raise ValueError(f"Different hyperparameters or implementation: {key}")
    for g,r in report.items():
        print(g,r["iteration"],r["camera_extent_m"],r["terminal_mean_lr"],r["updates_skipping_growth"])
    if args.out.exists():
        raise ValueError("Use a new receipt path")
    write(args.out,report)


if __name__ == "__main__":
    main()
