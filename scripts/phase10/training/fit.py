"""Native 640×480 Freiburg1 Room training with restartable gsplat topology."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import os
import random
import shutil
import subprocess
from time import perf_counter

from fused_ssim import fused_ssim
import gsplat
from gsplat.strategy.ops import duplicate, split
import numpy as np
import torch
from torch.nn import functional as F

from recon.gaussian.losses import inverse_depth_pearson
from recon.gaussian.render import initialize, render
from recon.gaussian.schedule import schedule
from recon.gaussian.strategy import BaselineStrategy
from recon.io.common import dump
from recon.io.export import export_scene
from scripts.phase9.visual.input_data import digest
from .inputs import HEIGHT, REPO, SEED_POINTS, TRAINING, WIDTH, camera_export_data, old_survey, read

MIB = 2**20
FIELDS = ("means", "opacities", "quats", "scales", "sh0", "shN")
SEED_COUNT = {"R1": 18768, "H1": 18768, "D1": 18768, "H2": 60000}


@dataclass
class CappedStrategy(BaselineStrategy):
    max_count: int = 1100000
    growth_candidates: int = 0
    growth_skipped: int = 0

    @torch.no_grad()
    def _grow_gs(self, params, optimizers, state, step):
        grads = state["grad2d"] / state["count"].clamp_min(1)
        eligible = grads > self.grow_grad2d
        if step < self.refine_scale2d_stop_iter:
            raise ValueError("This cap assumes screen-space growth is disabled as in Phase IX")
        candidates = torch.where(eligible)[0]
        count = len(candidates)
        capacity = max(0, self.max_count - len(grads))
        self.growth_candidates = count
        self.growth_skipped = max(0, count - capacity)
        if self.growth_skipped == 0:
            return super()._grow_gs(params, optimizers, state, step)
        # Each two-child split removes one parent to give the same net growth as one duplicate.
        choice = candidates[torch.argsort(grads[candidates], descending=True, stable=True)[:capacity]]
        accepted = torch.zeros_like(eligible)
        accepted[choice] = True
        small = params["scales"].exp().max(dim=-1).values <= self.grow_scale3d * state["scene_scale"]
        to_duplicate, to_split = accepted & small, accepted & ~small
        num_dup, num_split = int(to_duplicate.sum()), int(to_split.sum())
        if num_dup:
            duplicate(params, optimizers, state, to_duplicate)
        if num_split:
            padded = torch.cat([to_split, torch.zeros(num_dup, dtype=torch.bool, device=grads.device)])
            split(params, optimizers, state, mask=padded, revised_opacity=self.revised_opacity)
        return num_dup, num_split


def gpu_budget(minimum_mib=3400):
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free,memory.used", "--format=csv,noheader,nounits"],
        text=True).strip()
    available = int(smi.split(",")[0])
    if available < minimum_mib + 700:
        raise RuntimeError(f"Only {available} MiB GPU free before allocation; need {minimum_mib + 700} MiB")
    free, total = torch.cuda.mem_get_info()
    ceiling = min(3400 * MIB, free - 550 * MIB)
    if ceiling < 3100 * MIB:
        raise RuntimeError(f"GPU free after context {free // MIB} MiB, below budget")
    torch.cuda.set_per_process_memory_fraction(ceiling / total)
    return {"nvidia_smi_before": smi, "cuda_free_mib_after_context": free // MIB,
            "torch_allocator_ceiling_mib": ceiling // MIB, "capacity_mib": total // MIB,
            "allocator_config": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "default")}


def memory():
    free, _ = torch.cuda.mem_get_info()
    return {"allocated_mib": torch.cuda.memory_allocated() / MIB,
            "reserved_mib": torch.cuda.memory_reserved() / MIB,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / MIB,
            "free_mib": free / MIB}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def capture_rng(order_rng):
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch_cpu=torch.get_rng_state(), torch_cuda=torch.cuda.get_rng_state_all(),
                order=order_rng.bit_generator.state)


def restore_rng(rng, order_rng):
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch_cpu"])
    torch.cuda.set_rng_state_all(rng["torch_cuda"])
    order_rng.bit_generator.state = rng["order"]


def load_arrays(cache):
    return tuple(np.load(cache / f"{name}.npy", mmap_mode="c", allow_pickle=False)
                 for name in ("rgb", "depth", "mask"))


def cameras(survey):
    ids = survey.train
    k = survey.K.astype(np.float32)
    k[:2, 2] += .5
    c2w = survey.rgb_poses[ids].astype(np.float32)
    center = c2w[:, :3, 3].mean(0)
    scale = float(np.percentile(np.linalg.norm(c2w[:, :3, 3] - center, axis=1), 95))
    return torch.from_numpy(c2w).cuda(), torch.from_numpy(k[None]).cuda(), scale


def losses(prediction, target, z, mask, metric_weight):
    rgb = prediction[..., :3]
    color = torch.lerp(F.l1_loss(rgb, target), 1 - fused_ssim(
        rgb.permute(0, 3, 1, 2), target.permute(0, 3, 1, 2), padding="valid"), .2)
    optical_z = prediction[0, ..., 3]
    pearson = inverse_depth_pearson(optical_z, z, mask)
    absolute = F.smooth_l1_loss(optical_z[mask], z[mask], beta=.05)
    # Retain the historical arithmetic for the shared T3 objective.
    combined = color + .10 * (pearson + (metric_weight / .10) * absolute)
    return combined, color, pearson, absolute


def step_update(splats, optimizers, strategy, state, scheduler, idx, pose, k,
                arrays, local, degree, metric_weight, decay=True):
    rgb, depth, valid = arrays
    target = torch.from_numpy(rgb[local]).cuda().float()[None] / 255
    z = torch.from_numpy(depth[local]).cuda()
    mask = torch.from_numpy(valid[local]).cuda()
    prediction, alpha, info = render(splats, pose, k, WIDTH, HEIGHT, degree=degree, depth=True)
    strategy.step_pre_backward(splats, optimizers, state, idx, info)
    objective = losses(prediction, target, z, mask, metric_weight)
    objective[0].backward()
    objective = torch.stack([value.detach() for value in objective])
    intersections = len(info["flatten_ids"])
    del prediction, alpha, target, z, mask
    for optimizer in optimizers.values():
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    if decay:
        scheduler.step()
    event = strategy.step_post_backward(splats, optimizers, state, idx, info, packed=False, report=True)
    if event and event["refined"]:
        event["growth_candidates"] = strategy.growth_candidates
        event["growth_skipped_at_cap"] = strategy.growth_skipped
    return objective, event, intersections


def cpu_state(values):
    return {name: value.detach().cpu() if torch.is_tensor(value) else value for name, value in values.items()}


def optimizer_state(optimizers):
    result = {}
    for name, optimizer in optimizers.items():
        state = optimizer.state_dict()
        state["state"] = {key: cpu_state(value) for key, value in state["state"].items()}
        result[name] = state
    return result


def atomic_save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def restore_optimizers(splats, optimizers, checkpoint):
    for key in FIELDS:
        restored = torch.nn.Parameter(checkpoint["splats"][key].cuda())
        splats[key] = restored
        optimizers[key].param_groups[0]["params"] = [restored]
        optimizers[key].load_state_dict(checkpoint["optimizers"][key])


def checkpoint_state(config, iteration, splats, optimizers, strategy_state, scheduler, order_rng,
                     order, visits, frame_sequence, events, curve, losses_since_log, max_intersections, seconds):
    return dict(format=1, config=config, iteration=iteration,
                active_sh_degree=min((iteration - 1) // config["sh_interval"], 3),
                splats=cpu_state(splats), optimizers=optimizer_state(optimizers),
                scheduler=scheduler.state_dict(), strategy_state=cpu_state(strategy_state),
                rng=capture_rng(order_rng), permutation=order, visits=visits,
                sequence=frame_sequence, topology=events, curve=curve, loss_window=losses_since_log,
                max_tile_intersections=max_intersections, train_seconds=seconds)


def run(arm, output, cache, cap, seed, until=None, resume=None, keep=(), lr_steps=None, seed_path=None,
        extend=False, *, survey=None):
    wall_started = perf_counter()
    historical = survey is None
    if historical:
        survey = old_survey()
    elif arm != "H2" or seed_path is None:
        raise ValueError("A rebuilt survey uses the independent H2 initializer")
    receipt = read(cache / "receipt.json")
    if receipt["frames"] != survey.train.tolist() or receipt["resolution"] != [WIDTH, HEIGHT]:
        raise ValueError("Training cache must match the frozen roster at native resolution")
    init_path = seed_path if arm == "H2" or (arm == "D1" and seed_path) else SEED_POINTS
    if init_path is None:
        raise ValueError("H2 requires the independent training-only initialization")
    initial_sha = digest(init_path)
    independent_initializer = init_path != SEED_POINTS
    if independent_initializer:
        init_receipt = read(init_path.with_suffix(".json"))
        if (init_receipt["train_frames"] != survey.train.tolist() or
                init_receipt["cache_receipt_sha256"] != digest(cache / "receipt.json") or
                init_receipt["output_sha256"] != initial_sha):
            raise ValueError("Independent initialization provenance differs from training cache")
    if not independent_initializer and receipt["seed_xyz_rgb_sha256"] != initial_sha:
        raise ValueError("The Phase IX initialization does not match the archived inputs")
    with np.load(init_path, allow_pickle=False) as initial:
        points, colors = initial["points"], initial["colors"]
    expected_count = SEED_COUNT["H2"] if independent_initializer else SEED_COUNT[arm]
    if len(points) != expected_count or not np.isfinite(points).all() or not np.isfinite(colors).all():
        raise ValueError("Wrong or non-finite initialization")
    if cap < len(points):
        raise ValueError("Gaussian count cap is below the initialization")
    total = lr_steps or (2000 if arm == "R1" else 30000)
    until = until or total
    if not 0 < until <= total and not (extend and resume and arm != "R1" and total == 30000 and until <= 60000):
        raise ValueError("Segment endpoint is outside the recorded schedule")
    sh_interval = 500 if arm == "R1" else 1000
    plan = schedule(len(survey.train), total, exact_steps=True, scale_densification=False, sh_interval=sh_interval)
    config = dict(arm=arm, seed=seed, sh_interval=sh_interval, sh_degree=3, planned_iterations=total,
                  optimizer="Adam fused", lr_means_exp_factor=.01, resolution=[WIDTH, HEIGHT],
                  source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                  fit_sha256=digest(Path(__file__)), init=str(init_path), init_sha256=initial_sha,
                  cache_receipt_sha256=digest(cache / "receipt.json"), source_cameras=str(survey.path / "survey.npz"),
                  metric_smooth_l1_weight=.0 if arm == "D1" else .20, pearson_weight=.10,
                  metric_smooth_l1_beta_m=.05, strategy=plan["strategy"], max_gaussians=cap,
                  opacity_reset_indexing="0-based positive multiples, before refine stop",
                  torch_version=torch.__version__, gsplat_version=gsplat.__version__,
                  fixed_pose=True, fixed_exposure=True, fixed_intrinsics=True)
    if not historical:
        camera_sha = digest(survey.path / "survey.npz")
        if receipt["source_cameras_sha256"] != camera_sha:
            raise ValueError("Training cache and rebuilt survey have different cameras")
        run = survey.path.parent
        config.update(
            init=init_path.resolve().relative_to(run).as_posix(),
            source_cameras=(survey.path / "survey.npz").relative_to(run).as_posix(),
            source_cameras_sha256=camera_sha,
            rasterize_mode="classic",
            geometry_source_sha256={
                str(path.relative_to(REPO)): digest(path)
                for path in sorted((REPO / "recon/gaussian").glob("*.py"))
            },
        )
    output.mkdir(parents=True, exist_ok=True)
    existing = output / "config.json"
    implementation_sha = config["fit_sha256"]
    implementation_commit = config["source_commit"]
    if resume:
        # A compatible runtime can add endpoints while the original run config
        # remains immutable; the segment reports the actual runtime checksum.
        original_path = resume.parent / "config.json"
        original_config = read(original_path)
        original_commit = original_config["source_commit"]
        if historical and implementation_commit != original_commit:
            subprocess.run(["git", "diff", "--quiet", original_commit, "--", "recon",
                            "scripts/phase9/visual", "scripts/phase9/t3"], cwd=REPO, check=True)
        config["source_commit"] = original_commit
        if historical:
            config["fit_sha256"] = original_config["fit_sha256"]
    if existing.exists() and read(existing) != config:
        raise ValueError("Existing output configuration differs from this invocation")
    dump(existing, config)
    torch.set_num_threads(2)
    gpu = gpu_budget()
    # Resolve lazy extension imports before establishing experiment RNG state.
    from gsplat.cuda._backend import _C

    if _C is None:
        raise RuntimeError("The pinned gsplat CUDA extension failed to load")
    seed_all(seed)
    poses, k, scale = cameras(survey)
    arrays = load_arrays(cache)
    splats, optimizers = initialize(points, colors, scale)
    strategy = CappedStrategy(**plan["strategy"], max_count=cap)
    strategy.check_sanity(splats, optimizers)
    strategy_state = strategy.initialize_state(scene_scale=scale)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=.01 ** (1 / total))
    order_rng = np.random.default_rng(seed)
    order = None
    visits = np.zeros(len(survey.train), dtype=np.int64)
    sequence, events, curve, loss_window = [], [], [], []
    first, previous_training, max_intersections = 0, 0., 0
    if resume:
        checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
        if checkpoint["config"] != config:
            raise ValueError("Checkpoint configuration differs from this invocation")
        first = checkpoint["iteration"]
        if until > total and first < total:
            raise ValueError("Extension must start at or after the original decay endpoint")
        if first >= until:
            raise ValueError(f"Restart {first} must precede endpoint {until}")
        restore_optimizers(splats, optimizers, checkpoint)
        scheduler.load_state_dict(checkpoint["scheduler"])
        strategy_state = {key: value.cuda() if torch.is_tensor(value) else value
                          for key, value in checkpoint["strategy_state"].items()}
        order, visits = checkpoint["permutation"], checkpoint["visits"]
        sequence, events, curve = checkpoint["sequence"], checkpoint["topology"], checkpoint["curve"]
        loss_window = [torch.tensor(row, device="cuda") for row in checkpoint["loss_window"]]
        previous_training, max_intersections = checkpoint["train_seconds"], checkpoint["max_tile_intersections"]
        restore_rng(checkpoint["rng"], order_rng)
        del checkpoint
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    print(json.dumps(dict(event="segment_start", arm=arm, first=first, until=until, **gpu)), flush=True)
    active_started = perf_counter()
    train_seconds = previous_training
    checkpoints = set(keep) | {until}
    for idx in range(first, until):
        if idx % len(visits) == 0:
            order = order_rng.permutation(len(visits))
        local = int(order[idx % len(visits)])
        degree = min(idx // sh_interval, 3)
        values, event, intersections = step_update(splats, optimizers, strategy, strategy_state, scheduler,
            idx, poses[local:local+1], k, arrays, local, degree, config["metric_smooth_l1_weight"], decay=idx < total)
        iteration = idx + 1
        max_intersections = max(max_intersections, intersections)
        visits[local] += 1
        sequence.append(int(survey.train[local]))
        loss_window.append(values)
        if event:
            events.append(dict(iteration=iteration, strategy_index=idx, gaussians=len(splats["means"]), **event))
        if iteration % 100 == 0:
            averages = torch.stack(loss_window).mean(0).tolist()
            loss_window = []
            now = memory()
            if now["free_mib"] < 550:
                torch.cuda.empty_cache()
                now = memory()
            if now["free_mib"] < 400:
                raise RuntimeError(f"Guaranteed GPU headroom lost at iteration {iteration}: {now}")
            row = dict(iteration=iteration, gaussians=len(splats["means"]), sh_degree=degree, lr_means=scheduler.get_last_lr()[0],
                       loss=averages[0], rgb_loss=averages[1], pearson_loss=averages[2], metric_loss=averages[3],
                       max_tile_intersections=max_intersections,
                       train_seconds=train_seconds + perf_counter() - active_started, **now)
            if not np.isfinite(averages).all():
                raise RuntimeError(f"Non-finite training loss at iteration {iteration}")
            curve.append(row)
            print(json.dumps(row), flush=True)
        if iteration % 500 == 0 or iteration in checkpoints:
            torch.cuda.synchronize()
            train_seconds += perf_counter() - active_started
            path = output / "restart.pt"
            pending_loss = torch.stack(loss_window).tolist() if loss_window else []
            snapshot = checkpoint_state(config, iteration, splats, optimizers, strategy_state, scheduler,
                                        order_rng, order, visits, sequence, events, curve, pending_loss,
                                        max_intersections, train_seconds)
            atomic_save(path, snapshot)
            if iteration in checkpoints:
                named = output / f"checkpoint_{iteration:06d}.pt"
                link = named.with_suffix(".link")
                link.unlink(missing_ok=True)
                os.link(path, link)
                os.replace(link, named)
            del snapshot
            dump(output / "curve.json", curve)
            dump(output / "topology.json", events)
            active_started = perf_counter()
    cost = dict(iteration=until, first=first, train_seconds=train_seconds,
                segment_train_seconds=train_seconds - previous_training, gaussians=len(splats["means"]),
                fit_runtime_sha256=implementation_sha, fit_runtime_commit=implementation_commit,
                lr_endpoint_held=until > total,
                sh_degree=degree, visits_min=int(visits.min()), visits_max=int(visits.max()),
                total_visits=int(visits.sum()), gpu_start=gpu, **memory(),
                segment_wall_seconds=perf_counter() - wall_started)
    dump(output / f"segment_{until:06d}.json", cost)
    print(json.dumps(dict(event="segment_end", **cost)), flush=True)


def export(checkpoint, output, published_output=None, *, survey=None):
    snapshot = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = snapshot["config"]
    historical = survey is None
    old = old_survey() if historical else survey
    initial = Path(config["init"])
    if not historical:
        run = old.path.parent
        initial = (run / initial).resolve(strict=True)
        if (not initial.is_relative_to(run) or config["init_sha256"] != digest(initial)
                or config["source_cameras"] != (old.path / "survey.npz").relative_to(run).as_posix()
                or config["source_cameras_sha256"] != digest(old.path / "survey.npz")):
            raise ValueError("Checkpoint inputs differ from the rebuilt export inputs")
    out = output / "export"
    out.mkdir(parents=True)
    (output / "fuse").mkdir()
    (output / "train").mkdir()
    shutil.copyfile(initial, output / "fuse/initial.npz")
    final = output / "train/final.pt"
    atomic_save(final, dict(splats=snapshot["splats"], config=config, pose=None, affine=None))
    export_scene(output, out, camera_export_data(old), reference_drone=True,
                 name=f'{config["arm"]} · {snapshot["iteration"]:,} updates',
                 subtitle="TUM Freiburg1 Room · fixed mocap metres")
    if not historical or published_output is not None:
        scene_path = out / "scene.json"
        scene = read(scene_path)
        if historical:
            scene["checkpoint"] = str((published_output / "train/final.pt").resolve())
        else:
            scene["checkpoint"] = "../train/final.pt"
            scene["coordinates"]["gravity_alignment"] = "Survey floor from training Kinect depths; +Z checked with gravity."
        dump(scene_path, scene)
    dump(output / "identity.json", {
        "arm": config["arm"], "iteration": snapshot["iteration"], "active_sh_degree": snapshot["active_sh_degree"],
        "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint),
        **({"portable_checkpoint_sha256": digest(final)} if not historical else {}),
        "full_coefficient_count": 16, "export_sha256": {path.name: digest(path) for path in sorted(out.iterdir())},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    fit = modes.add_parser("train")
    fit.add_argument("arm", choices=tuple(SEED_COUNT))
    fit.add_argument("output", type=Path)
    fit.add_argument("--cache", type=Path, default=TRAINING / "input_cache")
    fit.add_argument("--cap", type=int, required=True)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--until", type=int)
    fit.add_argument("--resume", type=Path)
    fit.add_argument("--keep", type=int, nargs="+", default=[])
    fit.add_argument("--lr-steps", type=int)
    fit.add_argument("--seed-path", type=Path)
    fit.add_argument("--extend", action="store_true")
    write = modes.add_parser("export")
    write.add_argument("checkpoint", type=Path)
    write.add_argument("output", type=Path)
    write.add_argument("--published-output", type=Path)
    args = parser.parse_args()
    if args.mode == "export":
        export(args.checkpoint, args.output, args.published_output)
    else:
        run(args.arm, args.output, args.cache, args.cap, args.seed, args.until, args.resume,
            args.keep, args.lr_steps, args.seed_path, args.extend)


if __name__ == "__main__":
    main()
