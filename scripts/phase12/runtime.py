"""Runtime bindings for the configured TUM server. Python stages see an empty work
tree with explicit read-only software, robot and raw input mounts, plus the run.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from datetime import datetime, timezone

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "scripts/phase12"
DEFAULT = HERE / "server.json"
DATASET = "rgbd_dataset_freiburg1_room"
PATHS = ("work", "native_python", "cpu_python", "cuda", "extensions", "metrics",
         "torch_home", "usd", "graphics", "robot", "ffmpeg", "ffprobe")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_text())


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2 ** 20), b""):
            result.update(chunk)
    return result.hexdigest()


def fingerprint(payload):
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode()).hexdigest()


def files(root):
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"Expected real directory: {root}")
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Product cannot depend on a symlink: {path}")
        if path.is_file():
            result[str(path.relative_to(root))] = sha(path)
    if not result:
        raise ValueError(f"No outputs in {root}")
    return result


def config(path):
    cfg = read(path)
    for key in PATHS:
        # Resolving the final symlink on a venv interpreter loses the venv.
        item = Path(os.path.abspath(REPO / cfg[key]))
        if not item.exists():
            raise FileNotFoundError(f"{key} not found: {item}")
        cfg[key] = str(item)
    return cfg


def query(*args):
    return subprocess.check_output(args, cwd=REPO, text=True).strip()


def revision():
    return {"head": query("git", "rev-parse", "HEAD"),
            "branch": query("git", "branch", "--show-current"),
            "changes": query("git", "status", "--short").splitlines()}


def raw_images(root):
    inventory = {}
    for name in ("accelerometer.txt", "groundtruth.txt", "rgb.txt", "depth.txt"):
        index = root / name
        if not index.resolve(strict=True).is_relative_to(root):
            raise ValueError(f"Index outside raw data: {index}")
        inventory[name] = sha(index)
        if index.stem not in ("rgb", "depth"):
            continue
        for line in index.read_text().splitlines():
            row = line.split()
            if not row or row[0].startswith("#"):
                continue
            rel = Path(row[1])
            if rel.parts != (index.stem, rel.name) or rel.suffix != ".png" or row[1] in inventory:
                raise ValueError(f"Invalid frame in {index}: {row}")
            frame = root / rel
            if not frame.resolve(strict=True).is_relative_to(root):
                raise ValueError(f"Frame outside raw data: {frame}")
            inventory[row[1]] = sha(frame)
    return inventory


def gpu():
    row = query("nvidia-smi", "-i", "0", "--query-gpu=memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits")
    free, total, utilization = map(int, row.split(","))
    return {"free_mib": free, "total_mib": total, "utilization_pct": utilization}


def environment(cfg, run, cuda=False):
    tools = Path(cfg["cuda"])
    cache = run / ".cache"
    (cache / "tmp").mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "TMPDIR": str(cache / "tmp"),
        "PYTHONPATH": os.pathsep.join([str(REPO), cfg["usd"], cfg["metrics"]]),
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "4", "OMP_DYNAMIC": "FALSE", "MKL_NUM_THREADS": "2",
        "NUMBA_NUM_THREADS": "4", "NUMBA_CACHE_DIR": str(cache / "numba"),
        "XDG_CACHE_HOME": str(cache / "xdg"), "MPLCONFIGDIR": str(cache / "matplotlib"),
        "CUDA_CACHE_PATH": str(cache / "nv"), "TORCH_HOME": cfg["torch_home"],
        "TORCH_EXTENSIONS_DIR": str(cache / "extensions"), "TORCH_CUDA_ARCH_LIST": "12.0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "MAX_JOBS": "2",
        "CUDA_HOME": str(tools), "CUDA_VISIBLE_DEVICES": "0" if cuda else "",
        "TUM_ROBOT": cfg["robot"], "TUM_FFMPEG": cfg["ffmpeg"], "TUM_FFPROBE": cfg["ffprobe"],
        "PHASE10_NVIDIA_GRAPHICS": cfg["graphics"], "PHASE10_ISAAC_IMAGE": cfg["image"],
        "PHASE10_ISAAC_CACHE": str(cache / "isaac5"),
        "FLY2TWIN_PHASE12_JOB": fingerprint(str(run)),
        "PHASE10_MIN_GPU_MIB": str(cfg["min_gpu_free_mib"]), "PHASE9_ISAAC_IMAGE": cfg["image"],
    })
    target = tools / "targets/x86_64-linux"
    for key, paths in {"PATH": [Path(cfg["native_python"]).parent, tools / "bin"],
                       "CPATH": [target / "include"], "LD_LIBRARY_PATH": [tools / "lib", target / "lib"],
                       "LIBRARY_PATH": [target / "lib"]}.items():
        env[key] = os.pathsep.join([*map(str, paths), *([env[key]] if env.get(key) else [])])
    return env


def sandbox(cfg, run, raw):
    # Mask the whole historical work volume. Bind sources from the parent namespace.
    work = Path(cfg["work"]).resolve()
    if not (work / "environment").is_dir() or REPO.is_relative_to(work):
        raise ValueError("work must be the separate Fly2Twin work volume")
    cmd = ["bwrap", "--die-with-parent", "--ro-bind", "/", "/", "--dev-bind", "/dev", "/dev",
           "--proc", "/proc", "--tmpfs", str(work)]
    inputs = [raw, Path(cfg["native_python"]).parents[1], Path(cfg["cpu_python"]).parents[1]]
    inputs.extend(Path(cfg[key]) for key in ("metrics", "torch_home", "usd", "robot", "cuda"))
    for path in inputs:
        if path.is_relative_to(work):
            cmd.extend(["--ro-bind", str(path), str(path)])
    cmd.extend(["--bind", str(run), str(run)])
    # Additional masks are local to a child namespace, e.g. a photo-only audit.
    for path in cfg.get("masked_directories", ()):
        if Path(path).is_dir():
            cmd.extend(["--tmpfs", str(path)])
    cmd.extend(["--chdir", str(REPO), "--"])
    return cmd


def storage(cfg, where):
    free = shutil.disk_usage(where).free / (2**30)
    if free < cfg["min_disk_free_gib"]:
        raise RuntimeError(f"Only {free:.2f} GiB free at {where}")
    return round(free, 3)


def probe(cfg, run, raw):
    for name in ("docker", "nvidia-smi", "bwrap", "strace", "git", "/usr/bin/time"):
        if not shutil.which(name):
            raise FileNotFoundError(name)
    if query("docker", "image", "inspect", cfg["image"], "--format", "{{.Id}}") != cfg["image_id"]:
        raise ValueError("Isaac image differs from the selected production build")
    deps = {}
    for k, name in (("graphics", "libGLX_nvidia.so.0"), ("graphics", "nvoptix.bin"),
                    ("robot", "robot_visual.usdc"), ("robot", "cad_parts.npz"),
                    ("extensions", "gsplat_cuda/gsplat_cuda.so"),
                    ("torch_home", "hub/checkpoints/alexnet-owt-7be5be79.pth")):
        deps[Path(name).name] = sha(Path(cfg[k]) / name)
    versions = {}
    env = environment(cfg, run)
    # Exercise real imports on both sides of the CPU/CUDA boundary. In particular
    # the CUDA source renderer uses the atlas tile coordinates but not Open3D.
    for exe, modules in (("cpu_python", "open3d torchmetrics scripts.phase12.cameras scripts.phase12.native_scores "
                                        "scripts.phase12.check scripts.phase12.delivery"),
                         ("native_python", "gsplat fused_ssim numba torchmetrics scripts.phase12.navigation "
                                           "scripts.phase12.model_evaluate scripts.phase10.display.layout "
                                           "scripts.phase12.appearance_sources")):
        check = ("import sys, json, importlib, cv2, numpy, scipy, torch; from pxr import Usd; "
                 "modules=[importlib.import_module(m) for m in sys.argv[1:]]; "
                 "print(json.dumps(dict(python=sys.version.split()[0], usd=Usd.GetVersion(), "
                 "versions={m.__name__:getattr(m,'__version__','loaded') "
                 "for m in [cv2,numpy,scipy,torch,*modules]})))")
        out = subprocess.check_output([*sandbox(cfg, run, raw), cfg[exe], "-B", "-c", check,
                                       *modules.split()], env=env, text=True, cwd=REPO)
        versions[exe] = json.loads(out.strip().splitlines()[-1])
    for name in ("ffmpeg", "ffprobe"):
        versions[name] = query(cfg[name], "-version").splitlines()[0]
    return {"utc": now(), "software": versions, "image": cfg["image_id"], "dependencies": deps,
            "gpu": gpu(), "gpu_name_driver": query("nvidia-smi", "--query-gpu=name,driver_version",
                                                    "--format=csv,noheader"),
            "disk_free_gib": storage(cfg, run), "cpu_count": len(os.sched_getaffinity(0)),
            "memory": Path("/proc/meminfo").read_text().splitlines()[:3]}
