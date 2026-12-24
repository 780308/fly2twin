"""Run a Phase XIV worker in a private mount namespace and verify its actual dependencies."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from scripts.phase12.runtime import (REPO, DEFAULT, config, environment, files, fingerprint,
                                     gpu, now, read, revision, sha, storage, write)
from scripts.phase12.runner import lock, validate_stage


def digest(path):
    if path.is_symlink():
        raise ValueError(f"Refuse a symbolic data root: {path}")
    return fingerprint(files(path)) if path.is_dir() else sha(path)


def command(cfg, inputs, out, trace, args, *, cuda=False, metrics=False, native=False):
    """Only the software, named inputs and empty output are mounted. No home, old assets or labelling tree."""
    python = Path(cfg["native_python" if cuda or native else "cpu_python"])
    base = Path(cfg["cuda"])
    packages = [Path("/usr"), Path("/etc"), Path("/sys"), REPO/"scripts", REPO/"recon",
                REPO/"recon_core", python.parents[1], base, Path(cfg["usd"])]
    if metrics:
        packages.extend(Path(cfg[k]) for k in ("metrics", "torch_home"))
    params = ["bwrap", "--new-session", "--unshare-all", "--die-with-parent",
              "--proc", "/proc", "--tmpfs", "/tmp", "--symlink", "usr/bin", "/bin",
              "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64"]
    params += ["--dev-bind", "/dev", "/dev"] if cuda else ["--dev", "/dev"]
    for p in dict.fromkeys([*packages, *inputs]):
        params += ["--ro-bind", str(p), str(p)]
    params += ["--bind", str(out), str(out), "--bind", str(trace), "/tmp/read.trace", "--chdir", str(REPO)]
    trace_args = ["strace", "-f", "-qq", "-yy", "-z", "-s", "1024", "-e", "trace=open,openat",
                  "-o", "/tmp/read.trace", "/usr/bin/time", "-v", "-o", "/tmp/resources"]
    return [*params, "--", *trace_args, str(python), "-B", "-u", "-m", *map(str, args)]


def opened(trace, data, out):
    pattern = re.compile(r" = \d+<(/[^>]+)>$")
    code, used = set(), set()
    with trace.open(errors="replace") as stream:
        for row in stream:
            if "O_DIRECTORY" in row or "O_WRONLY" in row:
                continue
            m = pattern.search(row.rstrip())
            if not m:
                continue
            p = Path(m[1])
            if p.is_relative_to(REPO) and p.is_file():
                code.add(str(p.relative_to(REPO)))
            elif any(p.is_relative_to(i) for i in data) and not p.is_relative_to(out):
                used.add(str(p))
    if not code:
        raise RuntimeError(f"No source files in {trace}")
    return {n: sha(REPO/n) for n in sorted(code)}, sorted(used)


class Lab:
    def __init__(self, run, *, verify=False, server=DEFAULT):
        self.run = run.resolve()
        self.cfg = config(server)
        self.work = Path(self.cfg["work"])
        self.history = self.work / "phase13_real2sim"
        self.verify = verify
        if not self.run.is_relative_to(self.work/"phase14_robot_view/icl"):
            raise ValueError("Expected an isolated Phase XIV ICL directory")
        self.run.mkdir(parents=True, exist_ok=True)
        self.attempt = str(time.time_ns())
        self.replayed, self.reused = [], []

    def stage(self, name, argv, reads, *, cuda=False, native=False, metrics=False, persist=False):
        """The caller holds the run lock. A successful return always certifies output bytes."""
        run, cfg = self.run, self.cfg
        out = run/name
        if not out.resolve().is_relative_to(run) or out == run:
            raise ValueError("Invalid output")
        state = run/"_state"/(name+".json")
        old = read(state) if state.exists() else {}
        parents = [Path(p).absolute() for p in reads]
        if any(out.is_relative_to(p) or p.is_relative_to(out) for p in parents):
            raise ValueError("Data overlap")
        logdir = run/"_attempts"/self.attempt/name
        cmd = command(cfg, parents, out, Path("TRACE"), argv, cuda=cuda, native=native, metrics=metrics)
        dep = {str(p): digest(p) for p in parents}
        if cuda:
            dep["gsplat_cuda.so"] = sha(Path(cfg["extensions"])/"gsplat_cuda/gsplat_cuda.so")
        if metrics:
            dep["alexnet"] = digest(Path(cfg["torch_home"])/"hub/checkpoints")
        dep["worker_env"] = fingerprint([cfg, cuda, native, metrics, "v1"])
        identity = fingerprint([cmd, dep])
        reason = validate_stage(out, old, identity)
        if not reason:
            self.reused.append(name)
            print(now(), "VERIFIED", name, old["product"][:14], flush=True)
            return out
        if self.verify:
            raise RuntimeError(f"{name}: {reason}")
        logdir.mkdir(parents=True)
        trace = logdir/"open.trace"
        trace.touch()
        resources = logdir/"worker.time"
        resources.touch()
        cmd[cmd.index("TRACE")] = str(trace)
        cmd[cmd.index("--chdir"):cmd.index("--chdir")] = ["--bind", str(resources), "/tmp/resources"]
        if persist:
            entry = REPO/argv[0].replace(".", "/")
            implementation = (fingerprint({p.name:sha(p) for p in sorted(entry.glob("*.py"))})
                              if entry.is_dir() else sha(entry.with_suffix(".py")))
        resume = (persist and old.get("status") in ("running", "failed") and old.get("identity") == identity
                  and (out/"fit/restart.pt").is_file() and old.get("entry_sha") == implementation)
        guard = lock(self.work/".phase12-gpu0.lock") if cuda else nullcontext()
        with guard:
            before = gpu() if cuda else None
            if cuda and before["free_mib"] < cfg["min_gpu_free_mib"]:
                raise RuntimeError(f"Wait for GPU headroom: {before}")
            available = storage(cfg, run)
            if out.exists() and not resume:
                saved = run/"_superseded"/self.attempt/name
                saved.parent.mkdir(parents=True, exist_ok=True)
                out.rename(saved)
            out.mkdir(parents=True, exist_ok=resume)
            env = environment(cfg, logdir, cuda)
            cachedir = str(logdir/".cache")
            env = {k: v.replace(cachedir, "/tmp") for k, v in env.items()
                   if k in ("PATH", "TMPDIR", "PYTHONPATH", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                            "OMP_DYNAMIC", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMBA_CACHE_DIR",
                            "XDG_CACHE_HOME", "MPLCONFIGDIR", "CUDA_CACHE_PATH", "TORCH_HOME",
                            "TORCH_EXTENSIONS_DIR", "TORCH_CUDA_ARCH_LIST", "PYTORCH_CUDA_ALLOC_CONF",
                            "MAX_JOBS", "CUDA_HOME", "CUDA_VISIBLE_DEVICES", "CPATH", "LD_LIBRARY_PATH", "LIBRARY_PATH")}
            env.update(PHASE14_COMMIT=revision()["head"], HOME="/tmp", TMPDIR="/tmp", PYTHONNOUSERSITE="1", LC_ALL="C.UTF-8",
                       PXR_WORK_THREAD_LIMIT="3", PYTHONDONTWRITEBYTECODE="1", OPENCV_IO_ENABLE_OPENEXR="1")
            if cuda:
                ext = logdir/"extensions"
                shutil.copytree(cfg["extensions"], ext)
                cmd[cmd.index("--chdir"):cmd.index("--chdir")] = ["--bind", str(ext), "/tmp/extensions"]
            job = dict(stage=name, attempt=self.attempt, identity=identity, parents=dep, resume=resume, command=cmd,
                       status="running", source=revision(), pid=os.getpid(), gpu=before, disk_gib=available,
                       why=reason, start=now(), environment=env, cwd=str(REPO), log=str(logdir/"log"))
            if persist:
                job["entry_sha"] = implementation
            def flush():
                write(state, job)
                write(logdir/"receipt.json", job)
            flush()
            self.replayed.append(name)
            print(now(), "START", name, reason, job["log"], flush=True)
            start = time.monotonic()
            try:
                with (logdir/"log").open("x") as log:
                    proc = subprocess.Popen(["/usr/bin/time", "-v", "-o", str(logdir/"time"), *cmd],
                                            cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
                    job["wrapper_pid"] = proc.pid
                    flush()
                    job["exit"] = proc.wait()
                if job["exit"]:
                    raise RuntimeError((logdir/"log").read_text(errors="replace")[-2000:])
                if cuda and sha(ext/"gsplat_cuda/gsplat_cuda.so") != dep["gsplat_cuda.so"]:
                    raise RuntimeError("CUDA extension changed")
                job["code"], actual = opened(trace, parents, out)
                write(logdir/"reads.json", actual)
                job["read_count"] = len(actual)
                measurements = resources.read_text()
                job["peak_rss_kib"] = int(re.search(r"Maximum resident set size .kbytes.: (\d+)", measurements)[1])
                job["worker_cpu_s"] = sum(float(t) for t in re.findall(r"(?:User|System) time .seconds.: ([0-9.]+)", measurements))
                if name.startswith("build/"):
                    raw = parents[0]
                    imgs = {str(raw/r[mode]) for r in read(raw/"manifest.json")["frames"] for mode in ("rgb", "depth")}
                    if imgs != {i for i in actual if i.endswith(".png")}:
                        raise RuntimeError("Recorded RGB-D opens differ from the selection")
                job["files"] = files(out)
                job["product"] = fingerprint([identity, job["code"], job["files"]])
                job["status"] = "complete"
            except BaseException as exc:
                job.update(status="failed", error=repr(exc))
                raise
            finally:
                job.update(end=now(), seconds=time.monotonic()-start)
                flush()
                print(now(), job["status"], name, round(job["seconds"], 2), flush=True)
        return out
