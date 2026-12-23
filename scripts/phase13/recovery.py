"""Interrupt only this rehearsal's CPU scorer, then test resumption and invalidation on a copy."""
import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from scripts.phase12.runtime import REPO, now, read, revision, sha, storage, write


def score_child(parent, copy):
    """Match the exact Python command *and* its ancestry before opening a stable pidfd."""
    for target in Path("/proc").glob("[0-9]*"):
        try:
            args = (target/"cmdline").read_bytes().decode(errors="replace").split("\0")
            if (args[1:6]!=["-B","-u","-m","scripts.phase13.evaluation","confirm"]
                    or "--run" not in args or args[args.index("--run")+1]!=str(copy)):
                continue
            pid = int(target.name)
            with_fd = os.pidfd_open(pid)
            try:
                current = pid
                while current>1 and current!=parent:
                    fields = Path(f"/proc/{current}/stat").read_text().rsplit(")",1)[1].split()
                    current = int(fields[1])
                if current==parent:
                    signal.pidfd_send_signal(with_fd, signal.SIGTERM)
                    return dict(pid=pid,command=args[:-1],signal="TERM",sent=now())
            finally:
                os.close(with_fd)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return None


def run(source, out):
    manifest = read(source/"run.json")
    if (out.is_relative_to(source) or manifest["scene"]!="fr3" or manifest["route"]!="ABC"
            or manifest["split"]!="confirm" or read(source/"status.json")["status"]!="complete"):
        raise ValueError("Use a separate new directory and a finished fr3 confirmation run")
    out.mkdir(parents=True)
    if storage(manifest["config"], out) < 5 + manifest["config"]["min_disk_free_gib"]:
        raise RuntimeError("No room for rehearsal")
    if any(f.is_symlink() for f in source.rglob("*")):
        raise ValueError("Use a self-contained, non-symlinked fr3 run")
    began = time.monotonic()
    copy = out/"replica"
    shutil.copytree(source, copy)
    # No links to a training product in the original volume. No original path is written to.
    model = Path("train/model/export/gaussians.ply")
    if (source/model).samefile(copy/model):
        raise RuntimeError("Expected an independent copy")
    proof = dict(source=str(source),copy=str(copy),pid=os.getpid(),code=revision(),started=now(),
                 copy_s=time.monotonic()-began,steps=[])
    def snapshot(folder):
        return dict(train_manifest=sha(folder/"state/train.json"),
                    train_attempt=read(folder/"state/train.json")["attempt"],
                    optimizer=sha(folder/"train/fit/restart.pt"),model=sha(folder/model),
                    model_mtime_ns=(folder/model).stat().st_mtime_ns,
                    measured_scores={k:sha(folder/k/"scores.csv") for k in ("score_dev","score_confirm")})
    proof["initial"] = snapshot(source)
    if proof["initial"]!=snapshot(copy):
        raise RuntimeError("Copy mismatch")

    def execute(label, operation, *args, failure=None, interrupt=False, completed=()):
        log = out/(label+".log")
        cmd = [sys.executable,"-B","-m","scripts.phase13",operation,str(copy),*args]
        step = dict(name=label,command=cmd,log=log.name,started=now())
        proof["steps"].append(step)
        t = time.monotonic()
        with log.open("x") as stream, subprocess.Popen(
                cmd,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                cwd=REPO,start_new_session=True) as p:
            step["pid"]=p.pid
            if interrupt:
                while p.poll() is None:
                    status=read(copy/"status.json")
                    if (status.get("main_pid")==p.pid and status.get("status")=="running"
                            and status.get("stage")=="score_confirm" and (copy/"score_confirm/retrieval.json").is_file()):
                        event = score_child(p.pid,copy)
                        if event:
                            step["interruption"]=event
                            break
                    time.sleep(.05)
            step["exit_code"]=p.wait()
        state=read(copy/"status.json")
        step.update(attempt=state["id"],reused=state["reused"],completed=state["completed"],
                    seconds=time.monotonic()-t,log_sha256=sha(log),error=state.get("error"))
        write(out/"proof.json",proof)
        print(label,step["exit_code"],step["completed"],step.get("error"),flush=True)
        if failure:
            if step["exit_code"]==0 or failure not in str(step["error"]):
                raise RuntimeError(f"Expected a rejection due to {failure}")
        elif step["exit_code"]:
            raise RuntimeError(f"See {log}")
        if step["completed"]!=list(completed) or "train" not in step["reused"]:
            raise ValueError("Unexpected upstream recomputation")
        if interrupt and "interruption" not in step:
            raise ValueError("Missed the requested intervention")
        return step

    execute("01_clean","verify")
    # Withhold only the copy's final stage, then stop it after blind retrieval, before LPIPS finishes.
    (copy/"score_confirm").rename(out/"saved_confirmation")
    stopped=execute("02_interrupt","resume",interrupt=True,failure="score_confirm returned")
    interrupted=read(copy/"state/score_confirm.json")
    if interrupted["status"]!="failed" or (copy/"score_confirm/report.json").exists():
        raise ValueError("Expected an incomplete result and recorded failure")
    proof["child_exit"]=interrupted["exit_code"]
    execute("03_stale_rejected","verify",failure="score_confirm: incomplete")
    repaired=execute("04_resume","resume",completed=("score_confirm",))
    prior=copy/"superseded"/repaired["attempt"]/"score_confirm/retrieval.json"
    proof["interrupted_retrieval"]=sha(prior)
    if sha(prior)!=sha(copy/"score_confirm/retrieval.json"):
        raise ValueError("Blind retrieval did not reproduce")
    for name in ("report.json","scores.csv","retrieval.json"):
        if sha(copy/"score_confirm"/name)!=sha(out/"saved_confirmation"/name):
            raise ValueError(f"Recovery changed {name}")
    proof["after_resume"]=snapshot(copy)
    if stopped["attempt"]==repaired["attempt"] or proof["after_resume"]!=proof["initial"]:
        raise ValueError("Recovery reused a failed attempt or altered the model")
    execute("05_changed_parameter_rejected","verify","--examples","4",failure="score_dev: inputs changed")
    changed=execute("06_rescore","resume","--examples","4",completed=("score_dev","score_confirm"))
    proof["parameter_change"]={}
    for name in ("score_dev","score_confirm"):
        superseded=copy/"superseded"/changed["attempt"]/name/"report.json"
        before,after=read(superseded),read(copy/name/"report.json")
        if before["examples"]!=3 or after["examples"]!=4 or before["retrieval"]!=after["retrieval"]:
            raise ValueError("Diagnostic change propagated beyond requested summaries")
        for arm in "ABC":
            if (len(before["quality"][arm]["worst_lpips"])!=3
                    or len(after["quality"][arm]["worst_lpips"])!=4):
                raise ValueError("Output reused the former example count")
        proof["parameter_change"][name]=dict(old=sha(superseded),new=sha(copy/name/"report.json"))
    execute("07_reopen","verify")
    proof.update(final=snapshot(copy),original_after=snapshot(source),total_s=time.monotonic()-began)
    if proof["final"]!=proof["initial"] or proof["final"]!=proof["original_after"]:
        raise ValueError("A score, original or upstream checkpoint changed")
    proof["status"]="PASS"
    write(out/"proof.json",proof)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.source.resolve(strict=True), args.out.resolve())
