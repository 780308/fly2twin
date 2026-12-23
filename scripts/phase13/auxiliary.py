"""Run a read-only CPU diagnostic alongside an existing scene with its own output."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
from time import monotonic

from scripts.phase12.runtime import REPO, environment, now, read, revision, sandbox, sha, storage, write


def launch(run, out, module, args, inputs=()):
    config = read(run/"run.json")
    cfg = config["config"]
    out.mkdir(parents=True)
    env = environment(cfg, out)
    bare = [cfg["cpu_python"], "-B", "-u", "-m", "scripts.phase13."+module, "--run", str(run),
            "--out", str(out/"result"), *args]
    # Historical work and unrelated runs stay hidden. The original is bound read-only.
    command = sandbox(cfg, out, Path(config["raw"]))
    if command[-3:] != ["--chdir", str(REPO), "--"]:
        raise RuntimeError("Unexpected sandbox arguments")
    command = command[:-3]
    for path in (run, *inputs):
        command.extend(["--ro-bind",str(path),str(path)])
    command.extend(["--chdir",str(REPO),"--","/usr/bin/time","-o",str(out/"resources"),"-v",*bare])
    report = dict(started=now(),code=revision(),invocation=shlex.join(bare),main_pid=os.getpid(),
                  disk_free_gib=storage(cfg, out),inputs=list(map(str,(run,*inputs))))
    start = monotonic()
    with (out/"log.txt").open("x") as log:
        with subprocess.Popen(command, stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env) as p:
            report.update(pid=p.pid)
            write(out/"attempt.json",report)
            rc = p.wait()
    report.update(exit_code=rc, seconds=monotonic()-start,ended=now(),log_sha256=sha(out/"log.txt"))
    write(out/"attempt.json",report)
    print((out/"log.txt").read_text()[-2600:])
    if rc:
        raise SystemExit(rc)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--vr",type=Path,required=True)
    parser.add_argument("--split",choices=["dev","confirm"],default="dev")
    args = parser.parse_args()
    source = args.vr.resolve(strict=True)
    launch(args.run.resolve(strict=True),args.out.resolve(),"evaluation",
           [args.split,"--vr",str(source)],inputs=(source,))
