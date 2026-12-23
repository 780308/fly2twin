"""Run one recorded TUM stage at a time. Reuse only verified results."""
import fcntl
from importlib.util import source_from_cache
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext

from .runtime import (DATASET, REPO, environment, files, fingerprint, gpu, now, probe, query,
                      raw_images, read, revision, sandbox, sha, storage, write)
from .stages import build, container_sources, stage_inputs


def cpu_command(cfg, run, raw, argv, trace=None):
    cmd = sandbox(cfg, run, raw)
    if trace:
        cmd += ["strace", "-f", "-qq", "-yy", "-z", "-s", "1024", "-e", "trace=open,openat",
                "-o", str(trace)]
    return [*cmd, *map(str, argv)]


def opened_files(trace, run, raw, cfg):
    """Use the resolved filename returned by the kernel, including for relative opens."""
    locations = {"run": run, "raw": raw, "repository": REPO, "robot": Path(cfg["robot"])}
    paths = {key: set() for key in locations}
    pattern = re.compile(r" = \d+<(/[^>]+)>$")
    with trace.open(errors="replace") as stream:
        for line in stream:
            if "O_WRONLY" in line or "O_DIRECTORY" in line:
                continue
            hit = pattern.search(line.rstrip())
            if not hit:
                continue
            value = hit[1]
            for key, root in locations.items():
                if value.startswith(str(root) + "/"):
                    relative = value[len(str(root))+1:]
                    if key == "repository" and relative.endswith(".pyc") and "__pycache__" in relative:
                        relative = source_from_cache(relative)
                    if not relative.startswith((".git", ".cache/")):
                        paths[key].add(relative)
                    break
    return {k: sorted(v) for k, v in paths.items()}


def active_process(pid, start):
    try:
        parts = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return parts[0] != "Z" and parts[19] == start
    except FileNotFoundError:
        return False


@contextmanager
def lock(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another run holds {path}") from exc
        yield stream.fileno()


def source_hashes(stage, opened):
    code = set(container_sources(stage))
    code.update(REPO / path for path in opened.get("repository", ()))
    return {str(p.relative_to(REPO)): sha(p) for p in sorted(code) if p.is_file()}


def validate_stage(folder, receipt, identity):
    if not receipt or receipt.get("status") != "complete":
        return "incomplete"
    if receipt["identity"] != identity:
        return "inputs changed"
    if fingerprint([identity, receipt["code"], receipt["files"]]) != receipt["product"]:
        return "product manifest changed"
    for name, digest in receipt["code"].items():
        path = REPO / name
        if not path.is_file() or sha(path) != digest:
            return f"code changed: {name}"
    if not folder.is_dir() or folder.is_symlink():
        return "missing output directory"
    try:
        actual = files(folder)
    except ValueError as exc:
        return str(exc)
    if actual != receipt["files"]:
        names = sorted(set(actual) | set(receipt["files"]))
        first = next(name for name in names if actual.get(name) != receipt["files"].get(name))
        return f"output changed: {first}"
    return ""


class Run:
    def __init__(self, root, cfg, raw, compare, mode, through):
        self.root, self.cfg, self.raw = root, cfg, raw
        self.compare, self.mode, self.through = compare, mode, through
        self.start = time.monotonic()
        self.job = f"{time.time_ns()}-{mode}"
        self.logs = root / "logs" / self.job
        self.attempt = {"id": self.job, "operation": mode, "compare": compare, "through": through,
                        "code": revision(), "started": now(), "run": str(root), "raw": str(raw),
                        "completed": [], "reused": [], "wait_gpu_seconds": 0.0}
        self.digests = {}

    def update(self, status, **details):
        summary = {**self.attempt, **details, "updated": now(), "status": status,
                   "elapsed_seconds": round(time.monotonic() - self.start, 3),
                   "next": f"python3 -m scripts.phase12 resume {shlex.quote(str(self.root))}"}
        if status == "complete":
            summary["next"] = f"python3 -m scripts.phase12 verify {shlex.quote(str(self.root))}"
        write(self.logs / "attempt.json", summary)
        write(self.root / "status.json", summary)

    def process(self, stage, state, fd):
        run, cfg = self.root, self.cfg
        argv = [str(arg) for arg in stage.argv]
        trace, log, resources = [self.logs / (stage.name + ext) for ext in (".opens", ".log", ".time")]
        cmd = argv if stage.isaac else cpu_command(cfg, run, self.raw, argv, trace)
        env = environment(cfg, run, stage.gpu)
        if stage.gpu and not stage.isaac:
            self.verify_extension()
        state.update({"status": "running", "started": now(), "command": argv, "log": str(log.relative_to(run)),
                      "code_at_launch": revision(), "disk_free_gib": storage(cfg, run),
                      "isolation": "Isaac container with explicit bind mounts" if stage.isaac else "bwrap"})
        if stage.gpu:
            gpu_start = gpu()
            began = time.monotonic()
            while gpu_start["free_mib"] < cfg["min_gpu_free_mib"]:
                self.update("waiting for GPU", stage=stage.name, available=gpu_start, pid=os.getpid())
                if time.monotonic() - began > 1800:
                    raise RuntimeError("Insufficient GPU memory for 30 minutes. Resume when available.")
                time.sleep(10)
                gpu_start = gpu()
            state["gpu_before"] = gpu_start
            state["min_free_mib_sampled"] = gpu_start["free_mib"]
            state["wait_gpu_seconds"] = round(time.monotonic() - began, 3)
            self.attempt["wait_gpu_seconds"] += state["wait_gpu_seconds"]
        started = time.monotonic()
        # GNU time captures high-water RSS for host tasks. Containers have separate memory accounting.
        timed = ["/usr/bin/time", "-f", "%e %M %U %S", "-o", str(resources), *cmd]
        print(f"{now()}  {stage.name}: {state['reason']} → {log}", flush=True)
        with log.open("x") as f:
            print(shlex.join(timed), file=f, flush=True)
            with subprocess.Popen(timed, stdout=f, stderr=subprocess.STDOUT, cwd=REPO, env=env,
                                  pass_fds=tuple(i for i in (self.fd, fd) if i is not None)) as proc:
                ticks = Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
                state.update(pid=proc.pid, process_start=ticks)
                self.update("running", stage=stage.name, pid=proc.pid, process_start=ticks,
                            command=argv, log=state["log"])
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        if stage.gpu:
                            state["min_free_mib_sampled"] = min(state["min_free_mib_sampled"], gpu()["free_mib"])
        state.update({"exit_code": proc.returncode, "seconds": round(time.monotonic() - started, 3)})
        if resources.exists() and resources.stat().st_size:
            elapsed, rss, user, system = resources.read_text().splitlines()[-1].split()
            state["host_cost"] = {"max_rss_kib": int(rss), "user_s": float(user), "system_s": float(system)}
        accessed = {}
        if trace.exists():
            accessed = opened_files(trace, run, self.raw, cfg)
            write(self.logs / f"{stage.name}.inputs.json", accessed)
        state["code"] = source_hashes(stage, accessed)
        if proc.returncode:
            print(log.read_text(errors="replace")[-1800:], file=sys.stderr)
            raise RuntimeError(f"{stage.name} returned {proc.returncode}. Inspect {log}")
        if stage.gpu and not stage.isaac:
            state["gsplat_cuda_sha256"] = self.verify_extension()
        if not stage.isaac and not state["code"]:
            raise RuntimeError(f"No program reads recorded for {stage.name}")

    def verify_extension(self):
        loaded = self.root / ".cache/extensions/gsplat_cuda/gsplat_cuda.so"
        if not loaded.is_file() or loaded.is_symlink() or sha(loaded) != self.extension:
            raise RuntimeError(f"Unverified CUDA extension at {loaded}. Move .cache/extensions aside then resume.")
        return self.extension

    def stage(self, task, binding):
        name = task.name
        location = self.root / name
        ledger = self.root / "state" / f"{name}.json"
        existing = read(ledger) if ledger.exists() else {}
        dep = {p: self.digests[p] for p in task.parents}
        normalized = [str(i).replace(str(self.root), "$RUN") for i in task.argv]
        identity = fingerprint([normalized, binding, dep])
        reason = validate_stage(location, existing, identity)
        if not reason:
            self.attempt["reused"].append(name)
            print(f"{now()}  {name}: verified cache", flush=True)
            self.digests[name] = existing["product"]
            return
        if self.mode == "verify":
            raise RuntimeError(f"{name}: {reason}")
        pending = (name == "train" and existing.get("identity") == identity
                   and existing.get("status") in ("running", "failed")
                   and (location / "fit/restart.pt").is_file())
        if location.exists() and not pending:
            archive = self.root / "superseded" / self.job
            archive.mkdir(parents=True, exist_ok=True)
            location.rename(archive / name)
        state = {"stage": name, "attempt": self.job, "identity": identity, "parents": dep, "inputs": binding,
                 "reason": reason, "resume_checkpoint": pending, "status": "running"}
        write(ledger, state)
        try:
            guard = lock(Path(self.cfg["work"]) / ".phase12-gpu0.lock") if task.gpu else nullcontext()
            with guard as fd:
                self.process(task, state, fd)
            state["files"] = files(location)
            state["product"] = fingerprint([identity, state["code"], state["files"]])
            self.digests[name] = state["product"]
            self.attempt["completed"].append(name)
            state["status"] = "complete"
        except BaseException as exc:
            state.update(status="failed", error=str(exc))
            raise
        finally:
            state["ended"] = now()
            write(ledger, state)
            write(self.logs / f"{name}.json", state)
        self.update("between stages", stage=name)
        print(f"{now()}  {name}: complete in {state['seconds']} s", flush=True)

    def execute(self):
        run = self.root
        with lock(run / ".lock") as self.fd:
            active = query("docker", "ps", "-q", "--filter", f"label=fly2twin.phase12={fingerprint(str(run))}")
            if active:
                raise RuntimeError(f"Native simulation for this run is still active: {active}")
            if (run / "status.json").exists():
                prior = read(run / "status.json")
                if prior.get("process_start") and active_process(prior["pid"], prior["process_start"]):
                    raise RuntimeError(f"{prior['stage']} still running as {prior['pid']}")
            try:
                self.update("preflight", pid=os.getpid())
                if self.compare and not (run / "compare.json").exists():
                    write(run / "compare.json", {"requested": now(), "variant": "C1"})
                raw_manifest = raw_images(self.raw)
                raw_digest = fingerprint(raw_manifest)
                if (run / "raw.json").exists() and fingerprint(read(run / "raw.json")) != raw_digest:
                    raise ValueError("Raw dataset changed. Select a new run for a different dataset.")
                write(run / "raw.json", raw_manifest)
                link = run / "input" / DATASET
                link.parent.mkdir(exist_ok=True)
                if not link.is_symlink():
                    link.symlink_to(self.raw, target_is_directory=True)
                if link.resolve(strict=True) != self.raw:
                    raise ValueError("Invalid input mount")
                pre = probe(self.cfg, run, self.raw)
                write(self.logs / "preflight.json", pre)
                ext = run / ".cache/extensions"
                if not ext.exists():
                    shutil.copytree(self.cfg["extensions"], ext)
                self.extension = pre["dependencies"]["gsplat_cuda.so"]
                self.verify_extension()
                for task in build(run, self.raw, self.cfg, self.compare):
                    self.attempt["stage"] = task.name
                    self.stage(task, stage_inputs(task, self.cfg, pre, raw_digest))
                    if task.name == self.through:
                        self.update("paused", stage=task.name)
                        return
                if self.through:
                    raise ValueError(f"Unknown stage {self.through}")
                if self.mode == "verify":
                    self.reopen()
                self.update("complete", delivery=str(run / "delivery/index.html"))
            except BaseException as exc:
                self.update("failed", error=str(exc))
                raise

    def reopen(self):
        cfg = self.cfg
        argv = [cfg["cpu_python"], "-B", "-m", "scripts.phase12.check", "C1" if self.compare else "C0",
                "--run", self.root, "--raw", self.raw, "--verify"]
        subprocess.run(cpu_command(cfg, self.root, self.raw, argv), cwd=REPO,
                       env=environment(cfg, self.root), check=True)
        subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=self.root / "delivery", check=True)
