"""Measure native training memory with real R0 visibility and complete Adam state."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from recon.gaussian.render import initialize
from recon.io.common import dump
from .fit import CappedStrategy, cameras, gpu_budget, load_arrays, memory, seed_all, step_update
from .inputs import HISTORY, SEED_POINTS, TRAINING, old_survey


def main(cap, output):
    torch.set_num_threads(2)
    gpu = gpu_budget()
    seed_all(42)
    survey = old_survey()
    poses, k, scene_scale = cameras(survey)
    arrays = load_arrays(TRAINING / "input_cache")
    model_path = HISTORY / "t3_fit_001/train/final.pt"
    old = torch.load(model_path, map_location="cpu", weights_only=False)["splats"]
    with np.load(SEED_POINTS, allow_pickle=False) as initial:
        splats, optimizers = initialize(initial["points"], initial["colors"], scene_scale)
    # At cap repeat sampled trained Gaussians, producing the same full SH3
    # allocation and at least the corresponding historical screen-space load.
    for key, value in old.items():
        repeats = (cap + len(value) - 1) // len(value)
        param = torch.nn.Parameter(torch.cat([value] * repeats)[:cap].contiguous().cuda())
        splats[key] = param
        optimizers[key].param_groups[0]["params"] = [param]
    del old
    strategy = CappedStrategy(refine_start_iter=500, refine_stop_iter=15000,
                               reset_every=3000, refine_every=100, max_count=cap)
    state = strategy.initialize_state(scene_scale=scene_scale)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=.01**(1/30000))
    torch.cuda.reset_peak_memory_stats()
    rows = []
    # A refinement is measured on the degenerate largest prior view as well.
    for n, idx in enumerate([2990, 2991, 2992, 2993, 2994, 3000, 3001, 3002, 3003]):
        local = [0, 40, 75, 150, 190, 240, 275, 330, 361][n]
        _, event, intersects = step_update(splats, optimizers, strategy, state, scheduler,
            idx, poses[local:local+1], k, arrays, local, 3, .2)
        torch.cuda.synchronize()
        optimizer_bytes = sum(t.numel() * t.element_size() for optim in optimizers.values()
                              for data in optim.state.values() for t in data.values() if torch.is_tensor(t))
        row = dict(gaussians=len(splats["means"]), frame=int(survey.train[local]), step=idx,
                   tile_intersections=intersects, optimizer_mib=optimizer_bytes/2**20, topology=event, **memory())
        print(json.dumps(row), flush=True)
        rows.append(row)
    report = dict(profile="Real historical Gaussian visibility and native RGB/depth train backward and fused Adam",
                  source=str(model_path), growth_limit=cap, gpu_start=gpu, rows=rows,
                  min_free_mib=min(row["free_mib"] for row in rows),
                  max_peak_allocated_mib=max(row["peak_allocated_mib"] for row in rows),
                  max_peak_reserved_mib=max(row["peak_reserved_mib"] for row in rows))
    dump(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cap", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.cap, args.output)
