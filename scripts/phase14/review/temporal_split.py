"""Check actual recorded pre-lock data opens and the independent post-lock confirmation acquisition."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys

from scripts.phase14.review.freeze import REPO,read,git
from scripts.phase14.review.gaussian import sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);opts=p.parse_args()
    fixed="525e17f"
    run=REPO.parent/"fly2twin_work/phase14_robot_view/icl/main_001"
    lock=json.loads(git("show",f"{fixed}:study/phase14/confirmation.json"))
    commit_time=datetime.fromisoformat(git("log","-1","--format=%cI",fixed).decode().strip())
    forbidden=("capture/confirm","observe/confirm","eligibility/confirm","local/confirm","score/confirm","compare/confirm",
               "reload/confirm","rescore/confirm")
    traces=attempts=0;last=None
    for key,product in lock["parents"].items():
        state=read(run/f"_state/{key}.json")
        assert state["status"]=="complete" and state["product"]==product
        end=datetime.fromisoformat(state["end"])
        assert end<=commit_time
        last=max(last,end) if last else end
        folder=Path(state["log"]).parent
        with (folder/"reads.json").open() as f: file_reads=json.load(f)
        for name in file_reads:
            assert not any(Path(name).is_relative_to(run/s) for s in forbidden), (key,name)
        # Scan the kernel trace independently as well. The path includes nested
        # JSON keys in other receipts, whereas strace contains the opened names.
        needles=[(str(run/s)+"/").encode() for s in forbidden]
        with (folder/"open.trace").open("rb") as f:
            for raw in f:
                if any(token in raw for token in needles):
                    raise ValueError(f"Unexpected confirmation data path in pre-lock receipt {key}")
        traces+=(folder/"open.trace").stat().st_size
        attempts+=1
    captures={}
    by_split={}
    for split in ("dev","confirm"):
        state=read(run/f"_state/capture/{split}.json")
        normal={Path(path) for path in state["parents"] if path.startswith("/")}
        camera=run/f"lists/{split}.json"
        assert camera in normal
        caps=read(run/f"capture/{split}/data/manifest.json")
        assert caps["input_sha256"]==sha(camera)
        by_split[split]={(tuple(r["base_xy_m"]),r["yaw_deg"],r["height_m"]) for r in caps["frames"]}
        assert len(by_split[split])==160
        captures[split]=dict(start=state["start"],end=state["end"],seconds=state["seconds"],
                             world_parent_paths=sorted(map(str,normal-{camera})),source_files=caps["source_sha256"])
    assert captures["dev"]["world_parent_paths"]==captures["confirm"]["world_parent_paths"]
    assert captures["dev"]["source_files"]==captures["confirm"]["source_files"]
    assert by_split["dev"].isdisjoint(by_split["confirm"])
    assert datetime.fromisoformat(captures["confirm"]["start"])>commit_time
    result=dict(status="PASS",run=run.name,second_lock=git("rev-parse",fixed).decode().strip(),
                commit_utc=commit_time.astimezone(timezone.utc).isoformat(),source_stages_checked=attempts,
                kernel_trace_bytes_checked=traces,last_registered_development_parent_end=last.isoformat(),
                shared_exact_XY_yaw_height_between_splits=0,captures=captures,
                command=shlex.join([sys.executable,"-B","-m","scripts.phase14.review.temporal_split",str(opts.out)]),
                cwd=str(REPO),review_sha256=sha(Path(__file__)),checked_utc=datetime.now(timezone.utc).isoformat())
    opts.out.write_text(json.dumps(result,indent=2)+"\n")
    print(attempts,traces,last,captures["confirm"]["start"])


if __name__=="__main__":main()
