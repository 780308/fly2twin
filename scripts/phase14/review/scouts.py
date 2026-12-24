"""Read back the exploratory selector's frozen budget, private mounts and successful opens."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shlex
import sys

from scripts.phase14.review.freeze import REPO, git, read
from scripts.phase14.review.gaussian import sha


def check(run):
    rule=REPO/"study/phase14/explore-lock.md"
    prereg=git("log","--diff-filter=A","--format=%H","--",str(rule.relative_to(REPO))).decode().strip()
    assert git("show",f"{prereg}:study/phase14/explore-lock.md")==rule.read_bytes()
    build=run/"lists/build.json"
    family=read(run/"lists/groups.json")
    high=sorted(k for k in family["M36"] if k.endswith("_h140"))
    ids=[high[round(i*(len(high)-1)/71)] for i in range(72)]
    assert len(high)==326 and len(set(ids))==72
    depth=run/"inputs/M36/depth"
    expected={depth/(key+".png") for key in ids}
    state=read(run/"_state/guide.json")
    if state["status"]!="complete" or state["exit"]!=0: raise ValueError("Incomplete selector")
    assert {Path(name) for name in state["parents"] if name.startswith("/")}==expected|{rule,build}
    argv=state["command"]
    assert "--unshare-all" in argv and "--dev-bind" not in argv
    ro={Path(argv[i+1]) for i,v in enumerate(argv) if v=="--ro-bind"}
    rw={Path(argv[i+1]) for i,v in enumerate(argv) if v=="--bind"}
    assert {p for p in ro if p.is_relative_to(run.parents[1])}==expected|{build}
    assert all(p in (run/"guide",Path(state["log"]).with_name("open.trace"),Path(state["log"]).with_name("worker.time")) for p in rw)
    # Should the program access another scoped input through an absolute or
    # relative name, strace -yy annotates the actual resolved file descriptor.
    opens=set()
    trace=Path(state["log"]).with_name("open.trace")
    for line in trace.open(errors="replace"):
        if "O_WRONLY" in line or "O_DIRECTORY" in line: continue
        m=re.search(r'= [0-9]+<([^>]+)>$',line)
        if not m: continue
        p=Path(m[1])
        if p.is_relative_to(run/"guide"): continue
        if (p.is_relative_to(run.parents[1]) or p.is_relative_to(run.parents[2]/"phase13_real2sim")
                or p.is_relative_to(REPO/"study")):
            opens.add(p)
    assert opens==expected|{rule,build}
    out=run/"guide"
    declared=read(out/"selection.json")
    assert declared["scout_depth"]=={p.stem:sha(p) for p in expected}
    assert declared["precommit"]==sha(rule) and declared["build"]==sha(build)
    chosen=read(out/"groups.json")["G36"]
    scouts=set(ids)
    assert len(chosen)==len(set(chosen))==362 and scouts<=set(chosen)&set(family["M36"])
    low={key for key in chosen if key.endswith("_h018")}
    m36low={key for key in family["M36"] if key.endswith("_h018")}
    universe={key for key in family["L"] if key[:-4]+"h140" not in scouts}
    # IDs end with h018 or h140. Unselected alternative heights cannot enter construction.
    assert len(universe)==declared["eligible_low"]==290 and m36low<=universe and low<=universe
    assert len({key.rsplit("_",1)[0] for key in chosen})==362
    steps=declared["steps"]
    assert len(low)==36 and len(steps)==36 and {r["site"]+"_h018" for r in steps}==low
    assert all(r["gain"]>0 for r in steps)
    return dict(run="main_001/guide",started=state["start"],ended=state["end"],seconds=state["seconds"],
                cpu_s=state["worker_cpu_s"],rss_kib=state["peak_rss_kib"],rule_commit=prereg,
                implementation_revision=state["source"]["head"],rule_sha256=sha(rule),pose_sha256=sha(build),
                trace_sha256=sha(trace),charged_scouts=len(expected),other_image_reads=0,
                charged_high_ids=ids,remaining_low_candidates=len(universe),selected_low=len(low),
                selected_high=len(chosen)-len(low),M36_G36_low_overlap=len(low&m36low),group_sha256=sha(out/"groups.json"),
                selection_sha256=sha(out/"selection.json"),roi_voxels=declared["voxels"],uncertain_voxels=declared["unknown"])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run=REPO.parent/"fly2twin_work/phase14_robot_view/icl/main_001"
    result=check(run)
    result.update(status="PASS",checked_utc=datetime.now(timezone.utc).isoformat(),cwd=str(REPO),
                  python=sys.version.split()[0],review_sha256=sha(Path(__file__)),
                  command=shlex.join([sys.executable,"-B","-m","scripts.phase14.review.scouts",str(args.out)]))
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(result["charged_scouts"],result["remaining_low_candidates"],result["selected_low"])


if __name__=="__main__":
    main()
