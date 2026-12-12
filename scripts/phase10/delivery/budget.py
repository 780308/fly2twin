"""Record GPU process durations and a conservative independent single-card time bound."""
import shutil
import subprocess
from datetime import datetime, timezone

from scripts.phase10.training.inputs import RUN, TRAINING, read
from .assemble import dump


def elapsed(path):
    return datetime.fromisoformat(path.read_text().strip())


def main():
    attempts = []
    for base in ("display", "film/pilot", "film/formal/attempts"):
        for start in sorted((RUN / base).glob("*/start_utc.txt")):
            path = start.parent
            end = next((path / label for label in ("end_utc.txt", "finish_utc.txt")
                        if (path / label).is_file()), None)
            finish = (elapsed(end) if end else
                      datetime.fromtimestamp((path / "kit.log").stat().st_mtime, timezone.utc))
            attempts.append(dict(name=str(path.relative_to(RUN)), start=elapsed(start).isoformat(),
                                 seconds=round((finish - elapsed(start)).total_seconds(), 2),
                                 through=end.name if end else "last kit.log write (incomplete)"))
    fit = read(TRAINING / "summary/cost.json")
    spans = [datetime.fromisoformat(line) for line in
             (RUN / "coordinator/bake50_lock.log").read_text().splitlines() if line.startswith("2026-")]
    sections = {
        "training_profiles_evaluations": fit["subtotal_gpu_process_wall_seconds"],
        "display_isaac6": sum(a["seconds"] for a in attempts if a["name"].startswith("display/")),
        "film_isaac5": sum(a["seconds"] for a in attempts if a["name"].startswith("film/")),
        "final_atlas_cloud_and_package": (spans[1] - spans[0]).total_seconds(),
        "lock_and_blind_renders": (spans[2] - spans[1]).total_seconds(),
    }
    initial = int((RUN / "runtime/disk_snapshot.txt").read_text().splitlines()[-1].split()[3])
    free = shutil.disk_usage(RUN).free
    measured = subprocess.run(["du", "-s", "-B1", str(RUN.parent)], capture_output=True, text=True)
    used = int(measured.stdout.split()[0])
    cache_adjustment = 0
    if measured.returncode:
        cache = RUN / "film/isaac5_cache"
        if not all(str(cache) in line for line in measured.stderr.splitlines()):
            raise ValueError(measured.stderr)
        # The renderer created private shader-cache directories. Measure that cache
        # read-only in the existing container, without starting Kit or using CUDA.
        partial = subprocess.run(["du", "-s", "-B1", str(cache)], capture_output=True, text=True)
        complete = subprocess.check_output([
            "docker", "run", "--rm", "--network", "none", "--read-only", "--user", "0:0",
            "--mount", f"type=bind,src={cache},dst=/cache,readonly", "--entrypoint", "/usr/bin/du",
            "isaac-sim-5.0.0-turbovnc:local", "-s", "-B1", "/cache"], text=True)
        cache_adjustment = int(complete.split()[0]) - int(partial.stdout.split()[0])
        used += cache_adjustment
    request = RUN.parent / "session_001/phase10_request.md"
    start = datetime.fromtimestamp(request.stat().st_mtime, timezone.utc)
    end = datetime.now(timezone.utc)
    wall = (end - start).total_seconds()
    if not 0 < wall < 24*3600 or free < 50 * 2**30 or used > min(150 * 2**30, .7 * initial):
        raise RuntimeError("Check budget and freeze evidence")
    dump(RUN / "evidence/resource_usage.json", dict(
        gpu="NVIDIA RTX PRO 6000 Blackwell", gpu_limit_hours=24, single_device=True,
        start_utc=start.isoformat(), accounting_cutoff_utc=end.isoformat(),
        single_gpu_upper_bound_hours=wall / 3600, process_seconds=sections,
        process_subtotal_seconds=sum(sections.values()), attempts=attempts,
        training_stage_cpu_scores_s=fit["cpu_score_wall_seconds"], t0_cpu_s=fit["t0_cpu_render_wall_seconds"],
        scope=("Process durations include I/O and startup. Aborted runs use the last log. "
               "Smaller preprocessing runs without receipts are outside this subtotal. "
               "The full elapsed bound includes shared-device waits, work on CPU and pauses."),
        disk=dict(phase10_tree_gib=used / 2**30, initial_free_gib=initial / 2**30,
                  free_gib=free / 2**30, net_filesystem_free_loss_gib=(initial-free) / 2**30,
                  measurement="du of run and handover directories before final archive; free space uses the entire volume.",
                  cache_bytes_added_from_read_only_recount=cache_adjustment, host_warnings=measured.stderr.splitlines())))


if __name__ == "__main__":
    main()
