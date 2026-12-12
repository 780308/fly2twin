"""Compare a complete PLY readback against the checkpoint on the same dev cameras."""

import argparse
from pathlib import Path

import numpy as np

from recon.io.common import dump
from scripts.phase9.visual.input_data import digest
from .inputs import read


def compare(checkpoint_render, full_ply_render, output):
    first, second = (read(path / "render_receipt.json") for path in (checkpoint_render, full_ply_render))
    for key in ("resolution", "K_opencv", "camera_sha256", "gaussians", "sh_degree"):
        if first[key] != second[key]:
            raise ValueError(f"PLY readback changed {key}")
    rows = []
    for split, roster in second["frames"].items():
        if not set(roster) <= set(first["frames"][split]):
            raise ValueError(f"Unpaired {split} camera")
        for frame in roster:
            paths = [render / split / f"{frame:03d}.npz" for render in (checkpoint_render, full_ply_render)]
            with np.load(paths[0], allow_pickle=False) as original, np.load(paths[1], allow_pickle=False) as loaded:
                stats = {}
                for key in ("rgb", "depth", "alpha"):
                    diff = np.abs(original[key] - loaded[key])
                    stats[key] = {"mae": float(diff.mean()), "max": float(diff.max()),
                                  "rmse": float(np.sqrt(np.mean(diff**2)))}
                rows.append(dict(split=split, frame=frame, **stats))
    dump(output, {"paired_frames": len(rows), "receipt_sha256": {
        "checkpoint": digest(checkpoint_render / "render_receipt.json"),
        "full_ply": digest(full_ply_render / "render_receipt.json"),
    }, "metrics": {
        channel: {key: max(row[channel][key] for row in rows) for key in ("mae", "max", "rmse")}
        for channel in ("rgb", "depth", "alpha")
    }, "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("checkpoint_render", "full_ply_render", "output"):
        parser.add_argument(item, type=Path)
    args = parser.parse_args()
    compare(args.checkpoint_render, args.full_ply_render, args.output)
