"""Render the archived M7 PLY and run M7's unchanged 2k entry point in new output."""
from pathlib import Path
import sys
import numpy as np

from recon.io.common import digest, dump, load_json
from reopen_windsor import stage
from train_windsor import M7, PHASE, REPO


def main():
    here = Path(__file__).resolve().parent
    historical = PHASE / "w_m7_reopen"
    historical.mkdir(exist_ok=True)
    stage(historical, "reopen", [here / "reopen_windsor.py", "historical", historical], True)
    root = PHASE / "w_m7_strict_replay"
    root.mkdir(exist_ok=True)
    for name in ("prepared", "fusion"):
        dst = root / name
        if not dst.exists():
            dst.symlink_to(M7 / name, target_is_directory=True)
        if dst.resolve() != (M7 / name).resolve():
            raise ValueError("Replay must consume the unchanged original preparation and fusion")
    pipeline = REPO / "study/phase2/2026-12-01/M7_raw_video/pipeline.py"
    stage(root, "train", [pipeline, "train", root], True)
    stage(root, "export", [pipeline, "export", root], True)
    stage(root, "reopen", [here / "reopen_windsor.py", "read-ply", root / "asset", "--output", root], True)
    a, b = M7 / "asset/train", root / "asset/train"
    with np.load(a / "train_visits.npz") as old, np.load(b / "train_visits.npz") as new:
        same_visits = all(np.array_equal(old[name], new[name]) for name in old.files)
    old_stats, new_stats = (load_json(folder / "train/train_stats.json") for folder in (M7 / "asset", root / "asset"))
    match = dict(same_config=load_json(a / "config.json") == load_json(b / "config.json"), same_visits=same_visits,
                 same_initial_indices=digest(a / "init_indices.npy") == digest(b / "init_indices.npy"),
                 historical_final_gaussians=old_stats["final_gaussians"], replay_final_gaussians=new_stats["final_gaussians"],
                 same_schedule=load_json(a / "identity.json")["schedule"] == load_json(b / "identity.json")["schedule"],
                 historical_ply_sha256=digest(M7 / "asset/export/gaussians.ply"),
                 replay_ply_sha256=digest(root / "asset/export/gaussians.ply"),
                 historical_training_entry="Phase II M7 pipeline.py train with 2,000 original updates",
                 pipeline_sha256=digest(pipeline))
    if not all(match[key] for key in ("same_config", "same_visits", "same_initial_indices", "same_schedule")):
        raise ValueError("Historical replay changed registered controls")
    dump(root / "historical-comparison-controls.json", match)


if __name__ == "__main__":
    main()
