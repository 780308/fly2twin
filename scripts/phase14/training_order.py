"""Check actual H2 sampling and locate the first recorded difference in two independent fits on CPU."""
import argparse
from pathlib import Path
from math import ceil

import numpy as np
import torch

from scripts.phase12.runtime import fingerprint, read, sha, write
from .recipe import check


def inspect(run, arm):
    model = run/"train"/arm
    fit = model/"fit"
    receipt = read(model/"receipt.json")
    restart = fit/"restart.pt"
    if (sha(restart) != receipt["checkpoint_sha256"] or receipt["first_iteration_this_invocation"] != 0
            or receipt["iteration"] != 50000 or receipt["kind"] != "FORMAL"):
        raise ValueError("Expected this run's own full cold fit")
    # These registered types are the arrays, RNG state and version in our H2 checkpoints.
    safe = [np.dtype,np.core.multiarray._reconstruct,np.ndarray,torch.torch_version.TorchVersion,
            type(np.dtype("int64")),type(np.dtype("uint32"))]
    with torch.serialization.safe_globals(safe):
        checkpoint = torch.load(restart, map_location="cpu", mmap=True, weights_only=True)
    if (checkpoint["config"] != read(fit/"config.json") or checkpoint["iteration"] != 50000 or
            checkpoint["curve"] != read(fit/"curve.json") or checkpoint["topology"] != read(fit/"topology.json")):
        raise ValueError("Saved training trace inconsistent with checkpoint")
    with np.load(run/f"build/{arm}/survey/survey.npz", allow_pickle=False) as src:
        train = src["train"]
        if len(train) != 362 or len(src["holdout"]) or len(set(map(int,train))) != 362:
            raise ValueError("Unexpected training camera set")
    seq = checkpoint["sequence"]
    rng = np.random.default_rng(42)
    schedule = np.concatenate([rng.permutation(len(train)) for _ in range(ceil(50000/len(train)))])[:50000]
    if (not np.array_equal(train[schedule],seq) or not np.array_equal(np.bincount(schedule),checkpoint["visits"])
            or checkpoint["config"]["seed"] != 42 or checkpoint["config"]["init_sha256"] != sha(run/f"seed/{arm}/H2.npz")):
        raise ValueError("Training order or initializer changed")
    details = check(run,arm)
    return (dict(run=run.name,checkpoint=receipt["checkpoint_sha256"],steps=len(seq),
                 index_sequence=fingerprint(seq),visits=fingerprint(checkpoint["visits"].tolist()),
                 initial_points=checkpoint["config"]["init_sha256"],recipe=details["recipe_sha256"],
                 implementation=details["implementation_sha256"],curve=details["curve_sha256"],
                 topology=details["topology_sha256"],gaussians=details["gaussians"],
                 updates_limited=details["updates_skipping_growth"]),checkpoint["curve"],checkpoint["topology"])


def first_delta(a,b,keys):
    for x,y in zip(a,b,strict=True):
        if x["iteration"] != y["iteration"]:
            raise ValueError("Inconsistent trace sampling")
        diff = {key:[x[key],y[key]] for key in keys if x[key]!=y[key]}
        if diff:
            return dict(iteration=x["iteration"],differences=diff)
    return None


def compare(first,second,arm):
    if (first/f"train/{arm}/fit/restart.pt").samefile(second/f"train/{arm}/fit/restart.pt"):
        raise ValueError("Reused Gaussian fit")
    (a,curve,events),(b,other,history) = [inspect(run,arm) for run in (first,second)]
    for key in ("index_sequence","visits","initial_points","recipe","implementation"):
        if a[key] != b[key]:
            raise ValueError(f"Unpaired training: {key}")
    losses = first_delta(curve,other,("loss","rgb_loss","metric_loss","pearson_loss"))
    growth = first_delta(events,history,("gaussians","duplicated","split","pruned","growth_skipped_at_cap"))
    return dict(first=a,second=b,first_different_loss_record=losses,first_different_topology_record=growth)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("first","second","out"):
        cli.add_argument(name,type=Path)
    args = cli.parse_args()
    if args.out.exists():
        raise ValueError("Choose a new report path")
    data = {k:compare(args.first,args.second,k) for k in ("H","M90")}
    write(args.out,data)
    for group,result in data.items():
        print(group,"50k visits checked",result["first"]["index_sequence"],
              result["first_different_loss_record"],result["first_different_topology_record"])
