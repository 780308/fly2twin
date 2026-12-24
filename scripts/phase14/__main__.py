"""Phase XIV end-to-end launcher. Reuse only stages with matching inputs, opened code and products."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.phase12.runtime import DEFAULT, REPO, config, environment, now, read, revision, storage, write
from scripts.phase12.runner import lock
from .jobs import Lab
from .pipeline import Study, A


def drive(out, server):
    """Rerun the original protected route on the common signed ICL package, never an experimental map."""
    cfg = config(server)
    work = Path(cfg["work"])
    if out.exists() or not out.is_relative_to(work/"phase14_robot_view/icl"):
        raise ValueError("Use a new Phase XIV ICL drive directory")
    storage(cfg,out.parent)
    with lock(work/".phase12-gpu0.lock"):
        env = environment(cfg,out.parent/("_drive_"+out.name))
        code = ("from pathlib import Path; import sys; from scripts.phase13.wheel_probe import execute; "
                "sys.exit(0 if execute('icl',Path(sys.argv[1]),Path(sys.argv[2])) else 1)")
        subprocess.run([cfg["cpu_python"],"-B","-c",code,str(work/"phase13_real2sim"),str(out)],
                       cwd=REPO,env=env,check=True)


def execute(study, through):
    if through == "lists":
        return
    if through == "acquire":
        study.acquire()
        return
    if through == "H":
        study.develop(A[:1])
        return
    study.develop()
    gate = study.gate()
    print("Development decision", json.dumps(gate),flush=True)
    if through == "dev":
        return
    if through == "explore":
        study.explore()
        return
    study.develop_c(pilot_only=through == "pilot")
    if through in ("pilot","gaussian"):
        return
    study.explore()
    if through == "lock":
        return
    study.confirm(reload=through == "complete")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("drive","run","resume","verify"))
    cli.add_argument("root",type=Path)
    cli.add_argument("--drive",type=Path)
    cli.add_argument("--through",choices=("lists","acquire","H","dev","pilot","gaussian","explore","lock",
                                       "confirm","complete"),default="dev")
    cli.add_argument("--config",type=Path,default=DEFAULT)
    args = cli.parse_args()
    run = args.root.resolve()
    if args.action == "drive":
        drive(run,args.config)
        return
    if (args.action == "run") == run.exists():
        raise ValueError("run requires a new path, resume and verify require the existing path")
    lab = Lab(run,verify=args.action == "verify",server=args.config)
    route = args.drive.resolve() if args.drive else run.parent/"drive_001"
    with lock(run/".lock"):
        path = run/"_attempts"/lab.attempt/"run.json"
        record = dict(pid=os.getpid(),command=sys.argv,started=now(),source=revision(),status="running",
                      root=str(run), through=args.through,drive=str(route),cwd=str(Path.cwd()))
        write(path,record)
        try:
            execute(Study(lab,route),args.through)
            record.update(status="complete")
        except BaseException as exc:
            record.update(status="failed",error=repr(exc))
            raise
        finally:
            record.update(reused=lab.reused,computed=lab.replayed,ended=now())
            write(path,record)
            print(path,record["status"],len(lab.reused),"verified,",len(lab.replayed),"computed",flush=True)


if __name__ == "__main__":
    main()
