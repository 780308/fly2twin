"""Read back topology, optimizer, sampling and RNG after a process restart."""

import argparse
from pathlib import Path

import numpy as np
import torch

from recon.io.common import dump
from scripts.phase9.visual.input_data import digest


def same(left, right):
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same(left[key], right[key]) for key in left)
    if isinstance(left, np.ndarray):
        return np.array_equal(left, right)
    if torch.is_tensor(left):
        return torch.equal(left, right)
    return left == right


def tensors(ref, resumed, path=""):
    if torch.is_tensor(ref):
        if ref.shape != resumed.shape or ref.dtype != resumed.dtype:
            return {path: {"same_shape_dtype": False, "bit_exact": False}}
        if torch.equal(ref, resumed):
            return {path: {"same_shape_dtype": True, "bit_exact": True, "max_abs": 0., "rmse": 0.}}
        diff = (ref.double() - resumed.double()).abs()
        return {path: {"same_shape_dtype": True, "bit_exact": False, "max_abs": float(diff.max()),
                       "rmse": float(diff.square().mean().sqrt())}}
    result = {}
    if isinstance(ref, dict):
        for key, entry in ref.items():
            result.update(tensors(entry, resumed[key], f"{path}.{key}" if path else str(key)))
    return result


def compare(reference, restart_point, resumed, report):
    torch.set_num_threads(2)
    left, prefix, right = (torch.load(path, map_location="cpu", weights_only=False)
                           for path in (reference, restart_point, resumed))
    keys = ("active_sh_degree", "iteration", "scheduler", "rng", "permutation", "visits", "sequence", "topology")
    exact = {key: same(left[key], right[key]) for key in keys}
    exact["prefix_sequence"] = same(prefix["sequence"], right["sequence"][:prefix["iteration"]])
    exact["prefix_visits"] = int(prefix["visits"].sum()) == prefix["iteration"]
    events = [event for event in left["topology"] if event["iteration"] > prefix["iteration"]]
    exact["crossed_refine_after_restart"] = any(event["refined"] and (event["duplicated"] or event["split"]) for event in events)
    field_stats = {}
    for key in ("splats", "optimizers", "strategy_state"):
        field_stats.update(tensors(left[key], right[key], key))
    dumps = ("reference", "restart_point", "resumed")
    files = (reference, restart_point, resumed)
    dump(report, {
        "checkpoints": {role: {"path": str(path), "sha256": digest(path)}
                        for role, path in zip(dumps, files, strict=True)},
        "restart_iteration": prefix["iteration"], "verified_iteration": right["iteration"],
        "exact_state": exact, "topology_events": events, "tensor_differences": field_stats,
        "all_tensor_values_bit_exact": all(row["bit_exact"] for row in field_stats.values()),
        "replay_protocol_pass": all(exact.values()) and all(row["same_shape_dtype"] for row in field_stats.values()),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "restart_point", "resumed", "report"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compare(args.reference, args.restart_point, args.resumed, args.report)
