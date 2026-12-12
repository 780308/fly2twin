"""Freeze and run the Phase XI fixed-capacity paired H2 continuations."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from recon.gaussian.render import initialize
from recon.io.common import dump
from scripts.phase9.visual.input_data import digest
from scripts.phase10.training import fit
from scripts.phase10.training.inputs import old_survey, read
from .render import BASELINE, PROTOCOL, verify


UPDATES = 2000
PER_TAIL = 25
CHANGES_PER_EPOCH = 8


def sources(work):
    source = read(BASELINE)["models"]["H2-50k"]["checkpoint"]
    snapshot = work / source["path"]
    verify(snapshot, source["sha256"])
    cache = snapshot.parent.parent / "input_cache"
    return snapshot, cache


def base_sequence(state, n):
    order_rng = np.random.default_rng()
    order_rng.bit_generator.state = state["rng"]["order"]
    order = state["permutation"]
    draws = []
    epochs = {}
    first = state["iteration"]
    for idx in range(first, first + UPDATES):
        if idx % n == 0:
            order = order_rng.permutation(n)
            epochs[idx] = order.tolist()
        draws.append(int(order[idx % n]))
    return draws, epochs


def freeze(work, output, train_diagnostic):
    snapshot, cache = sources(work)
    state = torch.load(snapshot, map_location="cpu", weights_only=False, mmap=True)
    survey = old_survey()
    ids = survey.train.tolist()
    require_config(state, cache, ids)
    with train_diagnostic.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    camera_ids = [int(row["frame"]) for row in rows]
    if len(rows) != 102 or len(set(camera_ids)) != 102 or not set(camera_ids) <= survey.train_set:
        raise ValueError("High-gradient residual diagnostic must contain 102 unique training sources")
    ordered = sorted(rows, key=lambda row: (float(row["high_gradient_rgb_mae"]), int(row["frame"])))
    local = {idx: i for i, idx in enumerate(ids)}
    low = {local[int(row["frame"])] for row in ordered[:PER_TAIL]}
    high = {local[int(row["frame"])] for row in ordered[-PER_TAIL:]}
    start = int(state["iteration"])
    standard, epochs = base_sequence(state, len(ids))
    custom = standard.copy()
    changes = []
    for first, order in epochs.items():
        donors = [i for i, local_idx in enumerate(order) if local_idx in low][:CHANGES_PER_EPOCH]
        receivers = [local_idx for local_idx in order if local_idx in high][:CHANGES_PER_EPOCH]
        for position, receiver in zip(donors, receivers, strict=True):
            j = first + position - start
            if j < len(custom):
                changes.append({"iteration": start + j + 1, "removed": ids[standard[j]], "added": ids[receiver]})
                custom[j] = receiver
    protocol = {
        "start": start, "stop": start + UPDATES, "training_ids": ids, "checkpoint_sha256": digest(snapshot),
        "train_diagnostic_sha256": digest(train_diagnostic), "policy": {
            "seed": state["config"]["seed"], "capacity": state["config"]["max_gaussians"],
            "active_gaussians": len(state["splats"]["means"]), "metric_depth_weight": state["config"]["metric_smooth_l1_weight"],
            "high_gradient_error": "MAE to the training image over pixels at or above its Sobel magnitude P90",
            "high_tail_n": PER_TAIL, "low_tail_n": PER_TAIL, "selected_train_subset_n": len(rows),
            "rule": "Keep the resumed partial epoch. At each subsequent epoch shuffle all 362 training cameras with "
                    "the original RNG. Replace up to eight visits among the low-error tail by the same count from the "
                    "high-error tail, ordered by positions in that epoch's original permutation. Truncate at the common endpoint.",
            "extra_random_draws": 0, "actual_replaced_visits": len(changes),
        },
        "low_error_train_ids": sorted(ids[i] for i in low),
        "high_error_train_ids": sorted(ids[i] for i in high), "replacements": changes,
        "control_draws": standard, "candidate_draws": custom,
        "acceptance": "Score both against H2-50k classic over 182 fixed cameras. Also pair candidate against the equal-step "
                      "control to isolate the sampling change. No promotion without the frozen quality gate, full PLY "
                      "readback and second-seed confirmation.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    dump(output, protocol)
    print(f"Frozen {len(changes)}/{UPDATES} changed training visits in {output}", flush=True)


def require_config(state, cache, roster):
    config = state["config"]
    if (state["iteration"] != 50000 or config["seed"] != 42 or config["metric_smooth_l1_weight"] != .2 or
            config["max_gaussians"] != 1500000 or state["active_sh_degree"] != 3 or
            config["planned_iterations"] != 30000 or config["strategy"]["refine_stop_iter"] != 15000):
        raise ValueError("Unexpected checkpoint training identity")
    if read(cache / "receipt.json")["frames"] != roster:
        raise ValueError("Training cache roster changed")
    verify(cache / "receipt.json", config["cache_receipt_sha256"])


def train(work, plan_path, arm, output):
    start = perf_counter()
    snapshot, cache = sources(work)
    frozen = read(plan_path)
    verify(snapshot, frozen["checkpoint_sha256"])
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Choose a new output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    gpu = fit.gpu_budget()
    from gsplat.cuda._backend import _C

    if _C is None:
        raise RuntimeError("Pinned CUDA extension could not load")
    survey = old_survey()
    ids = survey.train.tolist()
    state = torch.load(snapshot, map_location="cpu", weights_only=False, mmap=True)
    require_config(state, cache, ids)
    original, _ = base_sequence(state, len(ids))
    sampling = frozen[f"{arm}_draws"]
    if frozen["control_draws"] != original or frozen["training_ids"] != ids or len(sampling) != UPDATES:
        raise ValueError("Frozen schedule differs from the original resumed permutation")
    config = state["config"]
    fit.seed_all(config["seed"])
    poses, k, scale = fit.cameras(survey)
    arrays = fit.load_arrays(cache)
    init = Path(config["init"])
    verify(init, config["init_sha256"])
    with np.load(init, allow_pickle=False) as data:
        splats, optimizers = initialize(data["points"], data["colors"], scale)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=.01 ** (1 / config["planned_iterations"]))
    fit.restore_optimizers(splats, optimizers, state)
    strategy = fit.CappedStrategy(**config["strategy"], max_count=config["max_gaussians"])
    strategy_state = {key: value.cuda() if torch.is_tensor(value) else value for key, value in state["strategy_state"].items()}
    scheduler.load_state_dict(state["scheduler"])
    order_rng = np.random.default_rng(config["seed"])
    fit.restore_rng(state["rng"], order_rng)
    order = state["permutation"]
    visits = state["visits"].copy()
    history = list(state["sequence"])
    topology = list(state["topology"])
    curve = list(state["curve"])
    loss_window = []
    prior = state["train_seconds"]
    n_gaussians = len(splats["means"])
    first = frozen["start"]
    stop = frozen["stop"]
    maximum = state["max_tile_intersections"]
    del state
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    active_seconds = 0.
    mark = perf_counter()
    for idx in range(first, stop):
        if idx % len(visits) == 0:
            order = order_rng.permutation(len(visits))
        if int(order[idx % len(visits)]) != original[idx - first]:
            raise RuntimeError("Continuation changed the underlying random permutation")
        local = sampling[idx - first]
        losses, event, intersections = fit.step_update(
            splats, optimizers, strategy, strategy_state, scheduler, idx, poses[local:local + 1],
            k, arrays, local, 3, config["metric_smooth_l1_weight"], decay=False,
        )
        if event or n_gaussians != len(splats["means"]):
            raise RuntimeError("The frozen H2 topology changed")
        maximum = max(maximum, intersections)
        visits[local] += 1
        history.append(ids[local])
        loss_window.append(losses)
        current = idx + 1
        if current % 100 == 0:
            losses = torch.stack(loss_window).mean(0).tolist()
            loss_window = []
            if not np.isfinite(losses).all():
                raise RuntimeError(f"Non-finite loss at step {current}")
            memory = fit.memory()
            if memory["free_mib"] < 550:
                torch.cuda.empty_cache()
                memory = fit.memory()
            if memory["free_mib"] < 400:
                raise RuntimeError(f"Lost GPU headroom at step {current}")
            row = {"iteration": current, "loss": losses, "gaussians": n_gaussians, **memory}
            curve.append(row)
            print(json.dumps(row), flush=True)
        if current % 500 == 0:
            torch.cuda.synchronize()
            active_seconds += perf_counter() - mark
            save = fit.checkpoint_state(config, current, splats, optimizers, strategy_state, scheduler,
                                        order_rng, order, visits, history, topology, curve, [], maximum,
                                        prior + active_seconds)
            save["phase11_sampling"] = {"plan_sha256": digest(plan_path), "arm": arm}
            fit.atomic_save(output / "restart.pt", save)
            del save
            mark = perf_counter()
    added = Counter(history[-UPDATES:])
    dump(output / "receipt.json", {
        "arm": arm, "source_checkpoint_sha256": frozen["checkpoint_sha256"], "plan_sha256": digest(plan_path),
        "final_checkpoint_sha256": digest(output / "restart.pt"), "first": first, "stop": stop,
        "gaussians": n_gaussians, "mode": "classic", "sh_degree": 3, "lr_means": scheduler.get_last_lr()[0],
        "sample_n": UPDATES, "sample_unique_views": len(added), "sample_visits": dict(sorted(added.items())),
        "seconds_active": active_seconds, "seconds_wall": perf_counter() - start, "gpu_start": gpu, **fit.memory(),
    })


def audit(work, plan_path, pair, output):
    snapshot, _ = sources(work)
    plan = read(plan_path)
    verify(snapshot, plan["checkpoint_sha256"])
    start = torch.load(snapshot, map_location="cpu", weights_only=False, mmap=True)
    states, receipts, trace = {}, {}, {}
    for arm in ("control", "candidate"):
        receipt = read(pair / arm / "receipt.json")
        final = pair / arm / "restart.pt"
        verify(final, receipt["final_checkpoint_sha256"])
        state = torch.load(final, map_location="cpu", weights_only=False, mmap=True)
        calls = [plan["training_ids"][idx] for idx in plan[f"{arm}_draws"]]
        if (state["config"] != start["config"] or state["iteration"] != plan["stop"] or
                state["active_sh_degree"] != 3 or state["sequence"][:plan["start"]] != start["sequence"] or
                state["sequence"][plan["start"]:] != calls or state["topology"] != start["topology"] or
                state["scheduler"] != start["scheduler"] or
                len(state["splats"]["means"]) != len(start["splats"]["means"]) or
                state["phase11_sampling"]["plan_sha256"] != digest(plan_path)):
            raise ValueError(f"Saved continuation disagrees with frozen run identity: {arm}")
        states[arm], receipts[arm] = state["rng"], receipt
        trace[arm] = [json.loads(line) for line in (pair / f"train_{arm}.log").read_text().splitlines()]
    a, b = states["control"], states["candidate"]
    if (a["order"] != b["order"] or not torch.equal(a["torch_cpu"], b["torch_cpu"]) or
            not all(torch.equal(x, y) for x, y in zip(a["torch_cuda"], b["torch_cuda"], strict=True))):
        raise ValueError("A continuation arm consumed different random state beyond its sampling schedule")
    first_change = plan["replacements"][0]["iteration"]
    prefix = [float(np.abs(np.array(x["loss"]) - y["loss"]).max())
              for x, y in zip(trace["control"], trace["candidate"], strict=True) if x["iteration"] < first_change]
    dump(output, {
        "verified_shared_history_updates": plan["start"], "verified_frozen_draws_per_arm": UPDATES,
        "first_replacement_iteration": first_change, "common_prefix_loss_windows": len(prefix),
        "common_prefix_loss_max_numeric_difference": max(prefix),
        "verified_final_frozen_topology": True, "verified_final_shared_sampler_and_torch_rng": True,
        "verified_config_and_scheduler_static": True, "train_receipts": receipts, "train_loss_curve": trace,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--freeze-from", type=Path)
    parser.add_argument("--audit-pair", type=Path)
    parser.add_argument("--arm", choices=("control", "candidate"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.work = args.work.resolve()
    allowed = (args.work / read(PROTOCOL)["run"] / "model").resolve()
    torch.set_num_threads(2)
    if not args.plan.resolve().is_relative_to(allowed):
        parser.error("Plan must use the new model work directory")
    if args.freeze_from is not None:
        freeze(args.work, args.plan, args.freeze_from)
    elif args.audit_pair and args.output and args.audit_pair.resolve().is_relative_to(allowed):
        if args.output.resolve().parent != PROTOCOL.parent / "evidence/model":
            parser.error("Audit output must stay under the Phase XI model evidence directory")
        audit(args.work, args.plan, args.audit_pair, args.output)
    elif args.arm and args.output and args.output.resolve().is_relative_to(allowed):
        train(args.work, args.plan, args.arm, args.output)
    else:
        parser.error("Choose the freeze step, or one arm and its new model output directory")
