"""Verify an S20 frozen training split through Fly2Twin's native prepare and pose stages."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from recon.io.common import digest, dump, load_json


def run_intake(run):
    source = run / "input/views.json"
    rows = sorted((row for row in load_json(source) if row["split"] == "train"), key=lambda row: row["id"])
    ids = np.array([int(row["id"]) for row in rows])
    times = np.array([int(row["record_ns"]) for row in rows], dtype=np.int64)
    if len(rows) < 2 or (np.diff(ids) <= 0).any() or (np.diff(times) <= 0).any():
        raise ValueError("S20 training frames need unique increasing IDs and recorded timestamps")
    root = run / "native_intake"
    root.mkdir(exist_ok=True)
    width, height = int(rows[0]["width"]), int(rows[0]["height"])
    K = np.asarray([row["K"] for row in rows])
    poses = np.asarray([row["c2w"] for row in rows])
    if not np.all(K == K[0]) or any((r["width"], r["height"]) != (width, height) for r in rows):
        raise ValueError("S20 left-camera intrinsics and resolution must be shared")
    frames = [dict(frame_id=int(row["id"]), timestamp_ns=int(row["record_ns"]), path=row["image"],
                   c2w=row["c2w"]) for row in rows]
    dump(root / "manifest.json", dict(resolution=[width, height], K=K[0].tolist(), frames=frames))
    dump(root / "selection.json", dict(train_indices=list(range(len(rows))), train_frame_ids=ids.tolist(),
                                       test_indices=[], test_frame_ids=[]))
    config = dict(manifest="manifest.json", selection="selection.json", output="staged",
                  pose=dict(provider="external", units="arbitrary", refine="none"))
    cfg = root / "native.yaml"
    cfg.write_text(yaml.safe_dump(config, sort_keys=False))
    cmd = [sys.executable, "-m", "recon.cli", "run", "--config", str(cfg), "--through", "pose"]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    (root / "cli.log").write_text(result.stdout)
    result.check_returncode()
    result_root = Path(load_json(root / "staged/latest.json")["root"])
    with np.load(result_root / "pose/cameras.npz") as output:
        for name, expected in (("frame_ids", ids), ("timestamp_ns", times), ("c2w", poses), ("K", K)):
            np.testing.assert_array_equal(output[name], expected)
    dump(root / "verification.json", dict(source_sha256=digest(source), checked_frames=len(rows),
        saved_cameras=str(result_root / "pose/cameras.npz"), fixed_fields=["frame_ids", "timestamp_ns", "c2w", "K"],
        commands=[cmd], stages=["prepare", "pose"], input_scope="frozen S20 left training frames only"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run_intake(parser.parse_args().run.resolve())
