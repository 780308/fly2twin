"""Measure scale, elongation and opacity from the complete training checkpoints."""

import argparse
from pathlib import Path

import numpy as np
import torch

from recon.io.common import dump
from scripts.phase9.visual.input_data import digest

PERCENTILES = (1, 10, 50, 90, 95, 99, 100)


def distribution(values):
    quantiles = np.percentile(values, PERCENTILES)
    return {f"p{percentile:02d}": float(value) for percentile, value in zip(PERCENTILES, quantiles, strict=True)}


def examine(path):
    checkpoint = torch.load(path, weights_only=False, map_location="cpu")
    splats = checkpoint["splats"]
    scale = np.exp(splats["scales"].numpy())
    opacity = splats["opacities"].sigmoid().numpy()
    largest = scale.max(axis=1)
    smallest = scale.min(axis=1)
    if not np.isfinite(scale).all() or not np.isfinite(opacity).all() or np.any(smallest <= 0):
        raise ValueError(f"Nonfinite or zero scale or opacity in {path}")
    stats = {
        "arm": checkpoint["config"]["arm"],
        "seed": checkpoint["config"]["seed"],
        "step": checkpoint["iteration"],
        "gaussians": len(largest),
        "path": str(path),
        "sha256": digest(path),
        "gaussian_scale_min_axis_m": distribution(smallest),
        "gaussian_scale_max_axis_m": distribution(largest),
        "elongation_max_over_min": distribution(largest / smallest),
        "unit_opacity": distribution(opacity),
        "gaussians_over_10cm_scale": int(np.count_nonzero(largest > .10)),
        "gaussians_below_one_percent_opacity": int(np.count_nonzero(opacity < .01)),
    }
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    dump(args.output, {"rows": [examine(path) for path in args.checkpoints],
                       "scale_definition": "exp(log_scale) in metres along ellipsoid axes"})
