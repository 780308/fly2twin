#!/usr/bin/env python3
"""Submit and collect isolated E00 node jobs over local or SSH transport."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

from node_runner import file_digest, utc_now, write_json


VALID_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")


class Controller:
    def __init__(self, config_path):
        self.config = json.loads(config_path.read_text())
        self.config_sha256 = file_digest(config_path)
        self.state = Path(self.config["controller_root"]).resolve()
        self.state.mkdir(parents=True, exist_ok=True)
        (self.state / "tasks").mkdir(exist_ok=True)

    def target(self, name):
        try:
            target = self.config["nodes"][name]
        except KeyError as error:
            raise ValueError(f"unknown node: {name}") from error
        if not Path(target["root"]).is_absolute():
            raise ValueError(f"node root must be absolute: {name}")
        return target

    def task_dir(self, task_id):
        if not VALID_NAME.fullmatch(task_id):
            raise ValueError(f"invalid task identifier: {task_id}")
        return self.state / "tasks" / task_id

    @contextmanager
    def write_lock(self):
        with (self.state / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def ssh(self, target):
        args = [
            "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
            "-o", "StrictHostKeyChecking=yes", "-o", "ForwardAgent=no",
        ]
        if target.get("ssh_config"):
            args.extend(["-F", target["ssh_config"]])
        return args

    def command(self, target, command, capture=False):
        if target.get("ssh_host"):
            command = [*self.ssh(target), target["ssh_host"], shlex.join(command)]
        return subprocess.run(command, check=True, capture_output=capture, text=True, timeout=60).stdout

    def synchronize(self, target, source, destination, direction):
        command = ["rsync", "-a", "--checksum", "--partial", "--protect-args", "--timeout=60"]
        if direction == "pull":
            command.append("--delete-delay")
        if target.get("ssh_host"):
            prefix = f"{target['ssh_host']}:"
            command.extend(["-e", shlex.join(self.ssh(target))])
            if direction == "push":
                destination = prefix + destination
            else:
                source = prefix + source
        subprocess.run([*command, "--", source, destination], check=True)

    def attempt_path(self, meta):
        target = meta.get("target") or self.target(meta["node"])
        attempt = Path(target["root"]) / "node" / meta["task_id"] / f"attempt-{meta['attempt']}"
        return target, attempt

    def worker(self, meta, operation, extra=(), capture=True):
        target, attempt = self.attempt_path(meta)
        return self.command(
            target,
            [target.get("python", "python3"), str(attempt / "node_runner.py"), operation, str(attempt), *extra],
            capture=capture,
        )

    def observe(self, meta):
        if meta["dispatch"] == "STAGING":
            return {"state": "STAGING"}
        return json.loads(self.worker(meta, "status"))

    def dispatch(self, folder, meta):
        target, attempt = self.attempt_path(meta)
        if meta["dispatch"] == "STAGING":
            payload = folder / "payload"
            stage = folder / f"attempt-{meta['attempt']}"
            stage.mkdir(exist_ok=True)
            for path in payload.iterdir():
                shutil.copyfile(path, stage / path.name)
            job = {
                key: meta[key] for key in (
                    "task_id", "attempt", "git_sha", "checkout", "gpu_index", "allow_shared_gpu",
                    "estimated_peak_mib", "minimum_storage_mib", "minimum_ram_mib",
                    "input_manifest_sha256", "weights_manifest_sha256", "controller_config_sha256",
                    "project_gpu_lock",
                )
            }
            job["task_schema_version"] = 2
            job["staged_sha256"] = {path.name: file_digest(path) for path in stage.iterdir()
                                     if path.name != "task.json"}
            write_json(stage / "task.json", job)
            self.command(target, ["mkdir", "-p", str(attempt)])
            self.synchronize(target, f"{stage}/", f"{attempt}/", "push")
            meta["dispatch"] = "STAGED"
            write_json(folder / "metadata.json", meta)
        return json.loads(self.worker(meta, "launch"))

    def submit(self, args):
        target = self.target(args.node)
        if args.gpu is not None and args.gpu < 0:
            raise ValueError("GPU index must be nonnegative")
        if args.gpu is not None and args.peak_mib <= 0:
            raise ValueError("a GPU task requires --peak-mib with context and non-Torch allocation included")
        if args.allow_shared_gpu and (args.gpu is None or target.get("ssh_host")):
            raise ValueError("--allow-shared-gpu requires an explicitly authorized local GPU task")
        if min(args.max_attempts, args.minimum_storage_mib, args.minimum_ram_mib) < 1:
            raise ValueError("attempt count, disk, and RAM requirements must be positive")
        if not re.fullmatch("[0-9a-f]{40}", args.git_sha):
            raise ValueError("--git-sha must be a full 40-character SHA")
        for key in ("checkout", "project_gpu_lock"):
            if target.get(key) and not Path(target[key]).is_absolute():
                raise ValueError(f"node {key} must be absolute")
        folder = self.task_dir(args.task_id)
        with self.write_lock():
            if folder.exists():
                raise ValueError(f"task exists: {args.task_id}; use status or resume")
            build = folder.with_name(f".{folder.name}.{os.getpid()}.staging")
            payload = build / "payload"
            payload.mkdir(parents=True)
            attachments = [("node_runner.py", Path(__file__).with_name("node_runner.py")),
                           ("command.sh", args.script)]
            attachments.extend((path.name, path) for path in args.input)
            for name, path in (("input.manifest", args.input_manifest), ("weights.manifest", args.weights_manifest)):
                if path:
                    attachments.append((name, path))
            try:
                for name, path in attachments:
                    if not VALID_NAME.fullmatch(name) or name in {"task.json", "result", "launch.json", "dispatch.lock"}:
                        raise ValueError(f"reserved or invalid staged name: {name}")
                    with path.open("rb") as source, (payload / name).open("xb") as destination:
                        shutil.copyfileobj(source, destination)
                meta = {
                    "task_id": args.task_id, "node": args.node, "requested_at": utc_now(),
                    "target": target, "controller_config_sha256": self.config_sha256,
                    "project_gpu_lock": target.get("project_gpu_lock"),
                    "git_sha": args.git_sha, "checkout": target.get("checkout"), "gpu_index": args.gpu,
                    "estimated_peak_mib": args.peak_mib, "allow_shared_gpu": args.allow_shared_gpu,
                    "minimum_storage_mib": args.minimum_storage_mib, "minimum_ram_mib": args.minimum_ram_mib,
                    "max_attempts": args.max_attempts, "attempt": 1, "dispatch": "STAGING",
                    "input_manifest_sha256": file_digest(payload / "input.manifest") if args.input_manifest else None,
                    "weights_manifest_sha256": file_digest(payload / "weights.manifest") if args.weights_manifest else None,
                }
                write_json(build / "metadata.json", meta)
                build.rename(folder)
            except Exception:
                shutil.rmtree(build)
                raise
            return self.dispatch(folder, meta)

    def resume(self, folder, retry):
        with self.write_lock():
            meta = json.loads((folder / "metadata.json").read_text())
            observed = self.observe(meta)
            if retry:
                if observed["state"] not in {"FAILED", "LOST"}:
                    raise ValueError(f"retry requires FAILED or LOST, observed {observed['state']}")
                if meta["attempt"] >= meta["max_attempts"]:
                    raise ValueError(f"retry cap reached: {meta['max_attempts']} attempts")
                meta.update({"attempt": meta["attempt"] + 1, "dispatch": "STAGING"})
                write_json(folder / "metadata.json", meta)
            return self.dispatch(folder, meta)

    def collect(self, folder, task_id, attempt_number):
        with self.write_lock():
            meta = json.loads((folder / "metadata.json").read_text())
            if task_id != meta["task_id"]:
                raise ValueError("controller task identity does not match the requested task")
            if attempt_number is not None:
                if not 1 <= attempt_number <= meta["attempt"]:
                    raise ValueError(f"unknown attempt: {attempt_number}")
                if attempt_number < meta["attempt"]:
                    meta["dispatch"] = "STAGED"
                meta["attempt"] = attempt_number
            number = meta["attempt"]
            collection = folder / f"collected-attempt-{number}"
            staging = folder / f".collect-attempt-{number}"
            expected_task = folder / f"attempt-{number}" / "task.json"
            previous = None
            if collection.exists():
                previous = validate_collection(collection, meta, expected_task)
                published = json.loads((collection / "receipt.json").read_text())
                if any(published[key] != value for key, value in previous.items() if key in published):
                    raise ValueError(f"local receipt differs from collected evidence: {collection}")
            try:
                status = self.observe(meta)
                if status.get("state") not in {"SUCCESS", "FAILED"}:
                    raise ValueError(f"no finalized result to collect: {status.get('state')}")
                validate_identity(status, meta, expected_task)
                target, attempt = self.attempt_path(meta)
                staging.mkdir(exist_ok=True)
                self.synchronize(target, f"{attempt / 'result'}/", f"{staging}/", "pull")
                receipt = validate_collection(staging, meta, expected_task, reported=status)
                if previous:
                    if previous != receipt:
                        raise ValueError("recollected result differs from the published result")
                    shutil.rmtree(staging)
                    return published
                receipt.update({"collection": str(collection), "verified_at": utc_now()})
                write_json(staging / "receipt.json", receipt)
                staging.rename(collection)
                return receipt
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                if previous:
                    raise ValueError(
                        f"{error}; retained verified {collection}, manifest SHA-256 {previous['manifest_sha256']}"
                    ) from error
                raise

    def list_tasks(self):
        rows = []
        for path in sorted((self.state / "tasks").glob("*/metadata.json")):
            meta = json.loads(path.read_text())
            try:
                observed = self.observe(meta)
            except subprocess.SubprocessError as error:
                observed = {"state": "UNREACHABLE", "error": str(error)}
            rows.append({**meta, **observed})
        return rows


def validate_identity(status, meta, expected_task):
    for key in ("task_id", "attempt", "git_sha"):
        if status.get(key) != meta[key]:
            raise ValueError(f"node {key} differs from controller task")
    check_reported_digest(status, "task_sha256", file_digest(expected_task), expected_task)


def validate_collection(collection, meta, expected_task, reported=None):
    status = json.loads((collection / "status.json").read_text())
    validate_identity(status, meta, expected_task)
    if file_digest(collection / "task.json") != file_digest(expected_task):
        raise ValueError("collected task card differs from staged task card")
    if reported is not None and status != reported:
        raise ValueError("collected status differs from node status")
    verified = verify_artifacts(collection)
    digest = file_digest(collection / "artifacts.sha256")
    check_reported_digest(status, "manifest_sha256", digest, expected_task)
    exit_code = int((collection / "exit_code").read_text())
    final_state = "SUCCESS" if exit_code == 0 else "FAILED"
    if exit_code != status.get("exit_code") or verified != status.get("artifact_count") or status.get("state") != final_state:
        raise ValueError("collected exit code, state, or artifact count differs from node status")
    return {
        "node": meta["node"], "attempt": meta["attempt"], "task_id": meta["task_id"], "git_sha": meta["git_sha"],
        "task_sha256": file_digest(expected_task), "state": final_state,
        "exit_code": exit_code, "artifact_count": verified, "manifest_sha256": digest,
    }


def check_reported_digest(status, key, actual, expected_task):
    version = json.loads(expected_task.read_text()).get("task_schema_version", 1)
    if (version >= 2 or key in status) and status.get(key) != actual:
        raise ValueError(f"node {key} differs from calculated SHA-256")


def verify_artifacts(collection):
    artifacts = collection / "artifacts"
    if artifacts.is_symlink() or not artifacts.is_dir():
        raise ValueError("collected artifacts directory is invalid")
    expected = {}
    for record in (collection / "artifacts.sha256").read_text().splitlines():
        digest, name = record.split("  ", 1)
        path = Path(name)
        if (
            not re.fullmatch("[0-9a-f]{64}", digest)
            or name in expected or path.is_absolute() or len(path.parts) < 2
            or path.parts[0] != "artifacts" or ".." in path.parts
        ):
            raise ValueError(f"invalid path in node manifest: {name}")
        expected[name] = digest
    actual = {}
    for path in sorted(artifacts.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"unexpected symlink in collection: {path}")
        if path.is_file():
            actual[path.relative_to(collection).as_posix()] = file_digest(path)
    if actual != expected:
        raise ValueError("artifact file names or SHA-256 differ from the node manifest")
    return len(actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    subcommands = parser.add_subparsers(dest="action", required=True)
    submit = subcommands.add_parser("submit")
    submit.add_argument("task_id")
    submit.add_argument("--node", required=True)
    submit.add_argument("--git-sha", required=True)
    submit.add_argument("--script", required=True, type=Path)
    submit.add_argument("--input", action="append", default=[], type=Path)
    submit.add_argument("--input-manifest", type=Path)
    submit.add_argument("--weights-manifest", type=Path)
    submit.add_argument("--gpu", type=int)
    submit.add_argument("--peak-mib", type=int, default=0)
    submit.add_argument("--allow-shared-gpu", action="store_true")
    submit.add_argument("--max-attempts", type=int, default=2)
    submit.add_argument("--minimum-storage-mib", type=int, default=1024)
    submit.add_argument("--minimum-ram-mib", type=int, default=4096)
    for action in ("status", "logs", "collect", "resume", "retry"):
        subcommands.add_parser(action).add_argument("task_id")
    subcommands.choices["logs"].add_argument("--lines", type=int, default=20)
    subcommands.choices["collect"].add_argument("--attempt", type=int)
    subcommands.add_parser("list")
    args = parser.parse_args()
    try:
        controller = Controller(args.config)
        if args.action == "submit":
            result = controller.submit(args)
        elif args.action == "list":
            result = controller.list_tasks()
        else:
            folder = controller.task_dir(args.task_id)
            meta = json.loads((folder / "metadata.json").read_text())
            if args.action in {"resume", "retry"}:
                result = controller.resume(folder, args.action == "retry")
            elif args.action == "status":
                result = controller.observe(meta)
            elif args.action == "collect":
                result = controller.collect(folder, args.task_id, args.attempt)
            else:
                controller.worker(meta, "logs", ("--lines", str(args.lines)), capture=False)
                return
        print(json.dumps(result, indent=2, sort_keys=True))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            print(error.stderr.rstrip(), file=sys.stderr)
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
