"""Run and reopen registered RGB-D assets without importing a Gaussian backend for route A."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

from scripts.phase12.__main__ import allocate
from scripts.phase12.runner import Run, active_process, cpu_command, lock, opened_files
from scripts.phase12.runtime import (DATASET, DEFAULT, PATHS, REPO, environment, fingerprint, gpu,
                                     now, query, raw_images, read, sha, storage, write)
from scripts.phase12.stages import stage_inputs
from .pipeline import stages

ROOT = REPO.parent / "fly2twin_work/phase13_real2sim"
ORIGINAL = ROOT.parent / "phase2_20261201/m6_public_rgbd_01/input" / DATASET
SHORT = {"survey", "navigation", "layout", "A", "dry", "queries", "onboard", "views"}
SCENES = ("fr1", "fr3", "icl")


def paths(path):
    cfg = read(path)
    for key in PATHS:
        cfg[key] = os.path.abspath(REPO / cfg[key])
    return cfg


def raw_for(scene, root):
    return {"fr1": ORIGINAL, "fr3": root/"fr3/input_001/raw/rgbd_dataset_freiburg3_long_office_household",
            "icl": root/"icl/input_001/raw"}[scene]


def mask(cfg, run):
    hidden = [run/d for d in ("seed", "train", "sources", "B", ".cache/extensions")]
    for key in ["cpu_python", "native_python"]:
        hidden.extend(Path(cfg[key]).parents[1].glob("lib/python*/site-packages/gsplat"))
    return list(map(str, hidden))


def inventory(scene, raw):
    if scene == "fr1":
        return raw_images(raw)
    from .inputs import inventory as new_inventory
    return new_inventory(scene, raw)


def preflight(cfg, run, raw, logs):
    """Inspect only what is needed to construct and reopen the metric photo mesh."""
    for command in ("bwrap", "strace", "docker", "nvidia-smi", "/usr/bin/time"):
        if not shutil.which(command):
            raise FileNotFoundError(command)
    image = query("docker", "image", "inspect", cfg["image"], "--format", "{{.Id}}")
    if image != cfg["image_id"]:
        raise ValueError("Unexpected Isaac image")
    deps = {name: sha(Path(cfg["robot"])/name) for name in ["cad_parts.npz", "robot_visual.usdc"]}
    versions = {}
    for exe, libs in [("cpu_python", ["numpy", "scipy", "cv2", "open3d"]),
                      ("native_python", ["numpy", "scipy", "cv2", "numba"])]:
        cmd = [cfg[exe], "-B", "-c", "import sys, json, importlib; from pxr import Usd; "
               "print(json.dumps(dict(python=sys.version,usd=Usd.GetVersion(),"
               "modules={x:importlib.import_module(x).__version__ for x in sys.argv[1:]})))", *libs]
        out = subprocess.check_output(cpu_command(cfg, run, raw, cmd, logs/(exe+".opens")),
                                      env=environment(cfg, run), text=True)
        versions[exe] = json.loads(out.strip().splitlines()[-1])
    pre = dict(utc=now(), gpu=gpu(), disk_free_gib=storage(cfg, run), dependencies=deps,
               image=image, software=versions, masked=cfg["masked_directories"])
    write(logs/"preflight.json", pre)
    return pre


class AssetRun(Run):
    def __init__(self, directory, manifest, args):
        super().__init__(directory, manifest["config"], Path(manifest["raw"]), False, args.command, args.through)
        self.scene = manifest["scene"]
        self.route = args.route or manifest["route"]
        self.split = args.split or manifest.get("split", "dev")
        self.settings = dict(manifest.get("settings", {}))
        if args.examples is not None:
            self.settings["examples"] = args.examples
        self.attempt.update(scene=self.scene, route=self.route, split=self.split,
                            invocation=shlex.join(["python3", "-m", "scripts.phase13", *sys.argv[1:]]),
                            main_pid=os.getpid())
        self.extension = None
        self.attempt["stage_finish_s"] = {}

    def update(self, status, **details):
        op = "verify" if status == "complete" else "resume"
        if status == "between stages":
            self.attempt["stage_finish_s"][details["stage"]] = round(time.monotonic()-self.start, 4)
        if status == "paused":
            details["exit_code"] = 0
        record = dict(self.attempt, **details, status=status, updated=now(),
                      elapsed_seconds=round(time.monotonic()-self.start, 3),
                      next=f"python3 -m scripts.phase13 {op} {shlex.quote(str(self.root))}"
                           f" --route {self.route} --split {self.split}")
        write(self.logs/"attempt.json", record)
        write(self.root/"status.json", record)

    def process(self, stage, state, fd):
        state["masked_directories"] = self.cfg["masked_directories"]
        super().process(stage, state, fd)
        if stage.name in SHORT and not stage.isaac:
            self.audit_photo(stage.name, self.logs)
        if stage.name in ("dry", "dry_B"):
            report = read(self.root/stage.name/"physics_validation.json")
            if report.get("status") != "PASS" or not all(report["criteria"].values()):
                raise RuntimeError("The actual wheel run failed its gates")

    def audit_photo(self, name, logs):
        trace = logs/(name+".opens")
        audit = opened_files(trace, self.root, self.raw, self.cfg)
        reads = [p for p in audit["run"] if p.split("/")[0] in {"seed", "train", "sources", "B"}]
        with trace.open(errors="replace") as f:
            reads.extend(line for line in f if "/gsplat/" in line or "gsplat_cuda.so" in line or "gaussians.ply" in line)
        write(logs/(name+".isolation.json"), {"forbidden_reads":reads, "trace_sha256":sha(trace),
                                             "raw_files":len(audit["raw"]), "run_files":len(audit["run"])})
        if reads:
            raise ValueError(f"Unexpected Gaussian dependency of {name}: {reads[:3]}")

    def reopen(self):
        for arm in ("A", "B") if self.route == "ABC" else ("A",):
            self.cfg["masked_directories"] = mask(self.cfg, self.root) if arm == "A" else []
            cmd = [self.cfg["cpu_python"], "-B", "-m", "scripts.phase13.asset", arm, "--verify",
                   "--run", self.root, "--raw", self.raw]
            name = f"reopen_{arm}"
            with (self.logs/(name+".log")).open("x") as out:
                subprocess.run(cpu_command(self.cfg, self.root, self.raw, cmd, self.logs/(name+".opens")),
                               env=environment(self.cfg, self.root), stdout=out, stderr=subprocess.STDOUT,
                               cwd=REPO, check=True)
            if arm == "A":
                self.audit_photo(name, self.logs)
            print(f"{now()}  {arm} independently reopened", flush=True)

    def execute(self):
        run, cfg = self.root, self.cfg
        with lock(run/".lock") as self.fd:
            if query("docker", "ps", "-q", "--filter", f"label=fly2twin.phase12={fingerprint(str(run))}"):
                raise RuntimeError("There is an active simulation for this run")
            if (run/"status.json").is_file():
                last = read(run/"status.json")
                if last.get("process_start") and active_process(last["pid"], last["process_start"]):
                    raise RuntimeError("Previous process still active")
            try:
                self.update("preflight")
                cfg["masked_directories"] = mask(cfg, run)
                files = inventory(self.scene, self.raw)
                digest = fingerprint(files)
                if (run/"raw.json").exists() and digest != fingerprint(read(run/"raw.json")):
                    raise ValueError("Raw input changed. Allocate a fresh run.")
                write(run/"raw.json", files)
                if self.scene == "fr1":
                    link = run/"input"/DATASET
                    link.parent.mkdir(exist_ok=True)
                    if not link.is_symlink():
                        link.symlink_to(self.raw, target_is_directory=True)
                    if link.resolve(strict=True) != self.raw:
                        raise ValueError("Incorrect raw dataset link")
                self.pre = preflight(cfg, run, self.raw, self.logs)
                self.attempt.update(raw_sha256=digest, raw_files=len(files))
                if self.mode == "preflight":
                    self.update("preflight complete")
                    print(json.dumps({**self.pre, "raw_files": len(files), "raw_sha256": digest}, indent=2))
                    return
                args = read(run/"run.json")
                if self.mode != "verify":
                    write(run/"run.json", dict(args, route=self.route, split=self.split, settings=self.settings))
                tasks = list(stages(run, self.raw, cfg, self.scene, self.route, self.split, self.settings))
                if self.through and self.through not in [s.name for s in tasks]:
                    raise ValueError(f"Unknown stage {self.through}")
                for stage in tasks:
                    self.attempt["stage"] = stage.name
                    cfg["masked_directories"] = mask(cfg, run) if stage.name in SHORT else []
                    if stage.gpu and not stage.isaac and self.extension is None:
                        ext = run/".cache/extensions"
                        source = Path(cfg["extensions"])
                        self.extension = sha(source/"gsplat_cuda/gsplat_cuda.so")
                        self.pre["dependencies"]["gsplat_cuda.so"] = self.extension
                        if not ext.exists() and self.mode != "verify":
                            shutil.copytree(source, ext)
                        self.verify_extension()
                    if stage.name.startswith("score_"):
                        ckpt = "alexnet-owt-7be5be79.pth"
                        digest_net = sha(Path(cfg["torch_home"])/"hub/checkpoints"/ckpt)
                        calibration = sha(Path(cfg["metrics"])/"torchmetrics/functional/image/lpips_models/alex.pth")
                        if (digest_net != "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"
                                or calibration != "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"):
                            raise ValueError("Score network weights differ from preregistered AlexNet and LPIPS")
                        self.pre["dependencies"][ckpt] = digest_net
                    bindings = stage_inputs(stage, cfg, self.pre, digest)
                    if stage.name.startswith("score_"):
                        bindings["lpips_calibration"] = calibration
                    self.stage(stage, bindings)
                    if stage.name == self.through:
                        self.update("paused", stage=stage.name)
                        return
                if self.mode == "verify":
                    self.reopen()
                self.update("complete", asset=str(run/"A/scene/scene.usda"), exit_code=0)
            except BaseException as exc:
                self.update("failed", error=str(exc), exit_code=1)
                raise


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    op = cli.add_subparsers(dest="command", required=True)
    for name in ("run", "preflight", "resume", "verify"):
        p = op.add_parser(name)
        if name in ("run", "preflight"):
            p.add_argument("--scene", required=True, choices=SCENES)
            p.add_argument("--root", type=Path, default=ROOT)
            p.add_argument("--raw", type=Path)
            p.add_argument("--config", type=Path, default=DEFAULT)
        else:
            p.add_argument("directory", type=Path)
        p.add_argument("--through")
        p.add_argument("--examples", type=int, choices=range(1,21), metavar="1..20",
                       help="Number of diagnostic worst views to list in the score report")
        p.add_argument("--route", choices=["A", "ABC"])
        p.add_argument("--split", choices=["dev", "confirm"])
    args = cli.parse_args()
    if args.command in ("run", "preflight"):
        root = args.root.resolve()
        raw = (args.raw or raw_for(args.scene, root)).resolve(strict=True)
        if root.is_relative_to(raw):
            cli.error("Keep the output outside the raw dataset")
        parent = root/args.scene
        parent.mkdir(parents=True, exist_ok=True)
        spec = dict(scene=args.scene, raw=str(raw), config=paths(args.config),
                    created=now(), route=args.route or "A", split=args.split or "dev")
        if args.command == "preflight":
            with tempfile.TemporaryDirectory(dir=parent) as tmp:
                AssetRun(Path(tmp), spec, args).execute()
            return
        directory = allocate(parent)
        write(directory/"run.json", dict(spec, run_id=directory.name))
    else:
        directory = args.directory.resolve(strict=True)
        spec = read(directory/"run.json")
    print(f"Output: {directory}", flush=True)
    AssetRun(directory, spec, args).execute()


if __name__ == "__main__":
    main()
