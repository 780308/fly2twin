"""Interrupt one private Phase XIV copy and prove both resume and byte-level invalidation."""
import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from scripts.phase12.runner import lock
from scripts.phase12.runtime import read, sha, write
from .jobs import Lab, digest

STAGES = ("build/H", "package/H", "validate/H", "observe/H", "score/H")


def stages(root, verify):
    lab = Lab(root, verify=verify)
    with lock(root/".lock"):
        inputs = root/"fixtures"
        raw, rig = inputs/"inputs/H", inputs/"rig"
        model, package = root/"build/H", root/"package/H/scene"
        query = inputs/"lists/dev_low.json"
        target = inputs/"capture/dev/data"
        pred = root/"observe/H/dev"
        def task(name, args, reads, metrics=False):
            lab.stage(name, [*args,root/name], reads, metrics=metrics)

        task("build/H",["scripts.phase14.construct","fuse",raw],[raw])
        task("package/H",["scripts.phase14.package","mount",model,rig],[model,rig])
        paths = [model,raw,package,rig]
        task("validate/H",["scripts.phase14.package","reopen",*paths],paths)
        task("observe/H",["scripts.phase14.observe","--tag","A_H","--package",package,
                          "--requests","dev",query,"--out"],[package,query])
        task("score/H",["scripts.phase14.quality","--request",query,"--target",target,
                        "--candidate",pred,"--split","dev","--run-id",root.name,"--out"],
             [query,target,pred],True)
        return {"reused":lab.reused,"computed":lab.replayed,"attempt":lab.attempt}


def snapshot(root):
    return {name:{"product":digest(root/name),"state":sha(root/"_state"/(name+".json")),
                  "mtime_ns":max(x.stat().st_mtime_ns for x in (root/name).rglob("*") if x.is_file())}
            for name in STAGES[:-1]}


def worker(parent, command):
    # Only signal the directly identified Python worker in this private child tree.
    children = Path(f"/proc/{parent}/task/{parent}/children")
    if not children.exists():
        return
    for pid in children.read_text().split():
        try:
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
            if argv == command:
                return int(pid)
            found = worker(int(pid),command)
            if found:
                return found
        except (FileNotFoundError,ProcessLookupError):
            pass


def exercise(source, root):
    if root.exists() or root.is_relative_to(source):
        raise ValueError("A separate new copy is required")
    root.mkdir(parents=True)
    selected = ("inputs/H","rig","lists/dev_low.json","capture/dev/data")
    original = {p:digest(source/p) for p in selected}
    for name in selected:
        target = root/"fixtures"/name
        target.parent.mkdir(parents=True,exist_ok=True)
        p = source/name
        if p.is_dir():
            shutil.copytree(p,target)
        else:
            shutil.copyfile(p,target)
        if digest(target) != original[name]:
            raise ValueError("Copy checksum error")
    path = root/"_state/score/H.json"
    start = time.monotonic()
    with (root/"first.log").open("x") as log:
        proc = subprocess.Popen([sys.executable,"-B","-m","scripts.phase14.recovery","--one",str(root)],
                                stdout=log,stderr=subprocess.STDOUT)
        victim = None
        while proc.poll() is None:
            if path.exists():
                row = read(path)
                progress = Path(row["log"]).read_text(errors="replace")
                if "quality A_H 20" in progress:
                    cmd = row["command"]
                    expected = cmd[cmd.index("-m")-3:]
                    if expected[-1] != str(root/"score/H") or expected[4] != "scripts.phase14.quality":
                        raise ValueError("Worker identity mismatch")
                    victim = worker(proc.pid,expected)
                    if victim:
                        handle = os.pidfd_open(victim)
                        try:
                            signal.pidfd_send_signal(handle,signal.SIGTERM)
                        finally:
                            os.close(handle)
                        break
            time.sleep(.08)
        code = proc.wait()
    if not victim or not code or read(path)["status"] != "failed":
        raise RuntimeError("Did not observe a real interrupted scoring stage")
    initial = read(path)
    before = snapshot(root)
    def reject():
        try:
            stages(root, True)
        except RuntimeError as exc:
            if "score/H:" not in str(exc):
                raise
            return str(exc)
        raise AssertionError("Invalid cache was accepted")
    def resume():
        outcome = stages(root,False)
        if (outcome["computed"] != ["score/H"] or outcome["reused"] != list(STAGES[:-1])
                or before != snapshot(root)):
            raise AssertionError("Unrelated recomputation")
        return outcome

    refused = reject()
    recovered = resume()
    valid = digest(root/"score/H")
    # A committed byte change in an independent copy exercises integrity, separately from interruption.
    with (root/"score/H/frames.csv").open("ab") as table:
        table.write(b"altered-copy\n")
    rejected = reject()
    restored = resume()
    final = stages(root,True)
    if (valid != digest(root/"score/H") or final["computed"] or
            any(digest(source/p) != original[p] for p in selected)):
        raise ValueError("Recovery or source integrity check failed")
    result = dict(status="PASS", source=str(source), copy=str(root), copied_hashes=original,
                  wall_s=time.monotonic()-start, parent_pid=proc.pid, worker_pid=victim, parent_exit=code,
                  termination="SIGTERM after 20 of 40 private low dev views", first_attempt=initial["attempt"],
                  score_exit=initial["exit"], prior_stages=before, interrupted_verify=refused,
                  resumed=recovered, corrupted_verify=rejected, byte_restored=restored, final_verify=final,
                  independent_score_sha256=valid, original_unchanged=True)
    write(root/"recovery.json",result)
    print(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--source",type=Path)
    cli.add_argument("--one",action="store_true")
    a = cli.parse_args()
    if a.one:
        stages(a.root.resolve(),False)
    else:
        exercise(a.source.resolve(),a.root.resolve())
