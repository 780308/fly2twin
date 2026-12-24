"""Reproduce E3 from the fixed routes and two new visual builds without reusing physical predictions."""
import argparse
import shutil
import subprocess
from pathlib import Path

from scripts.phase12.runtime import DEFAULT,REPO,config,read,sha,storage,write
from scripts.phase12.runner import lock
from .acquire import FIRST, PROTOCOL


def receipts(official, agreement, out):
    # Both sources must match the same pre-confirmation hashes, including the original timings.
    (out/"sealed_builds").mkdir(parents=True)
    for arm in ("H","M90"):
        target = out/"sealed_builds"/(arm+".json")
        source = official/f"build_{arm}/result/build.json"
        if not source.exists():
            source = REPO/"study/phase14/evidence/sealed_builds"/(arm+".json")
        shutil.copyfile(source,target)
        if sha(target) != agreement["physical_builds"][arm]:
            raise ValueError("Unrecognized original physical build")


def replay(main, out, cfg):
    old = Path(cfg["work"])/"phase13_real2sim/icl"
    sim = old/"run_001"
    lockfile = PROTOCOL.with_name("confirmation.json")
    agreement = read(lockfile)
    official = Path(agreement["physical_root"])
    if out.exists() or not out.is_relative_to(Path(cfg["work"])/"phase14_robot_view/icl") or out.is_relative_to(official):
        raise ValueError("Use a fresh physical run outside the signed formal run")
    for arm in ("H","M90"):
        parent = read(main/f"_state/build/{arm}.json")
        if parent["status"] != "complete" or sha(main/f"inputs/{arm}/manifest.json") != read(
                main/f"build/{arm}/audit.json")["input_sha256"]:
            raise ValueError("Expected completed, matching mesh builds")
    storage(cfg,out.parent)
    receipts(official,agreement,out)
    with lock(out/".lock"):
        execute(old,sim,main,out,cfg)


def execute(old,sim,main,out,cfg):
    def stage(action,*args):
        cmd=[cfg["cpu_python"],"-B","-m","scripts.phase14.physical",action,*map(str,args)]
        print("RUN",*cmd,flush=True)
        subprocess.run(cmd,check=True,cwd=REPO)

    stage("freeze","--map",sim/"navigation/map/observed_free_map.npz",
          "--legacy-paths",sim/"queries/paths.json","--protocol",PROTOCOL,"--protocol-commit",FIRST,"--out",out/"freeze")
    for arm in ("H","M90"):
        stage("build","--arm",arm,"--manifest",main/f"inputs/{arm}/manifest.json",
              "--survey",main/f"build/{arm}/survey","--out",out/("build_"+arm))
    result = {}
    for split in ("dev","regression","confirm"):
        extra = ["--replay-root",out] if split=="confirm" else []
        ref=out/("reference_"+split)
        stage("reference","--split",split,*extra,"--candidates",out/f"freeze/result/{split}.json",
              "--calibration-run",sim,"--obj",old/"reference_001/raw/living-room.obj","--world",sim/"survey/world.json",
              "--basis",REPO/"study/phase13/physical/icl_obj_basis.json","--out",ref)
        for arm in ("H","M90"):
            stage("predict","--split",split,*extra,"--asset",out/f"build_{arm}/result",
                  "--paths",ref/"result/paths.json","--out",out/f"{split}_{arm}")
        score=out/("score_"+split)
        stage("score","--split",split,*extra,"--paths",ref/"result/paths.json","--reference",ref/"result/reference.json",
              "--h",out/f"{split}_H/result/predictions.json","--m90",out/f"{split}_M90/result/predictions.json","--out",score)
        stage("verify-table","--paths",score/"result/paths.csv","--summary",score/"result/summary.json")
        result[split] = sha(score/"result/paths.csv")
    write(out/"checksums.json",result)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    replay(args.run.resolve(strict=True),args.output.resolve(),config(DEFAULT))
