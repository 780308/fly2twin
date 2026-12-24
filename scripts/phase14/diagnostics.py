"""CPU-only, read-only post-hoc reprojections. Separate volume, never an input to reconstruction."""
import argparse
from pathlib import Path

from scripts.phase12.runtime import REPO, read, sha
from .jobs import Lab, lock
from .pipeline import A


def operate(run, lab, dev_only):
    output = lab.run
    if run == output or output.is_relative_to(run) or run.is_relative_to(output):
        raise ValueError("Keep the diagnostic workspace separate")
    parents = [run/"capture/build/data",run/"lists/build.json",run/"lists/groups.json"]
    lab.stage("range",["scripts.phase14.intake",*parents,output/"range"],parents)
    for split in (("dev",) if dev_only else ("dev","confirm")):
        if split == "confirm":
            receipt = read(REPO/"study/phase14/confirmation.json")
            if (sha(run/"lists/confirm_low.json") != receipt["lists"]["confirm_low.json"]
                    or read(run/"_state/rescore/confirm/C_M90.json")["status"] != "complete"):
                raise ValueError("Finish pre-registered confirmation before diagnosis")
        for group in A:
            name = f"support/{split}/{group}"
            paths = [run/"inputs"/group.removesuffix("_r"), run/"build"/group/"survey/registered_rgbd_tsdf.ply",
                     run/"capture"/split/"data",run/"lists"/(split+"_low.json")]
            lab.stage(name,["scripts.phase14.support",*paths,output/name],paths)
    print(len(lab.reused),"verified,",len(lab.replayed),"computed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--dev-only",action="store_true")
    cli.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    lab = Lab(args.output,verify=args.verify)
    with lock(lab.run/".lock"):
        operate(args.root.resolve(strict=True),lab,args.dev_only)
