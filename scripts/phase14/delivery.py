"""Create a relative file list and verify a relocated robot-view export with the originals hidden."""
import argparse
import subprocess
from pathlib import Path

from scripts.phase12.runtime import read,sha,write,storage
from scripts.phase12.runner import lock
from .jobs import Lab
from .pipeline import A


def inventory(main, physical, cases, out):
    selected = {}
    def add(path,digest):
        rel = str(path.relative_to(main.parent))
        if (path.is_symlink() or not path.is_file() or sha(path)!=digest or rel in selected
                or any(c in rel for c in "\\\r\n")):
            raise ValueError(f"Unverified file {rel}")
        selected[rel]=digest
    def product(name):
        state = read(main/"_state"/(name+".json"))
        if state["status"] != "complete" or state["stage"]!=name:
            raise ValueError(name)
        for key,digest in state["files"].items():
            add(main/name/key,digest)
    product("rig")
    product("lists")
    for g in (*A,"G36"):
        if not g.endswith("_r"):
            product(f"inputs/{g}")
        product(f"build/{g}")
        product(f"package/{g}")
    for g in ("H","M90"):
        name = "train/"+g
        state = read(main/"_state"/(name+".json"))
        if state["status"] != "complete" or state["stage"]!=name:
            raise ValueError(name)
        for key,digest in state["files"].items():
            if key.startswith("model/") or key in ("receipt.json","training_spec.json","fit/restart.pt"):
                add(main/name/key,digest)
        assets = physical/f"build_{g}/result"
        receipt = assets/"build.json"
        add(receipt,read(Path(__file__).resolve().parents[2]/"study/phase14/confirmation.json")["physical_builds"][g])
        for key,digest in read(receipt)["assets"].items():
            add(assets/key,digest)
    add(cases/"index.json",sha(cases/"index.json"))
    for item in read(cases/"index.json")["cases"].values():
        add(cases/item["file"],item["sha256"])
    out.mkdir(parents=True,exist_ok=False)
    names = sorted(selected)
    (out/"files.txt").write_text("".join(k+"\n" for k in names))
    (out/"SHA256SUMS").write_text("".join(selected[k]+"  "+k+"\n" for k in names))
    return dict(files=len(selected),bytes=sum((main.parent/k).stat().st_size for k in selected),
                base=str(main.parent),main=main.name,physical=physical.name,cases=cases.name,
                manifest_sha256=sha(out/"SHA256SUMS"),file_list_sha256=sha(out/"files.txt"))


def relocation(lab, source, original):
    run=lab.run
    evidence={}
    request=source/"rig/motion.json"
    for group in (*A,"G36"):
        inputs=[source/"build"/group,source/"inputs"/group.removesuffix("_r"),
                source/"package"/group/"scene",source/"rig"]
        name="mesh/"+group
        verified=lab.stage(name,["scripts.phase14.relocated_mesh",*inputs,original,run/name],inputs)
        record=read(verified/"reopen.json")
        evidence["A_"+group]={k:record[k] for k in ("status","model","physics","shader","slots","atlas","trajectory","motion")}
        evidence["A_"+group]["dataset"] = read(verified/"mount.json")
    for group in ("H","M90"):
        tag="C_"+group
        name="gaussian/"+group
        raw,build,train=source/"inputs"/group,source/"build"/group,source/"train"/group
        cmd=["scripts.phase14.observe","--tag",tag,"--out",run/name,"--train",train,
             "--build",build,"--raw",raw,"--requests","motion",request]
        actual=lab.stage(name,cmd,[train,build/"survey",raw,request],cuda=True)
        record=read(actual/"motion/manifest.json")
        if record["errors"] or record["total"]!=9 or record["requests_sha256"]!=sha(request):
            raise ValueError("Relocated C failed to return all motion views")
        evidence[tag]={r["id"]:{k:r[k] for k in ("rgb_sha256","z_sha256","alpha_sha256")} for r in record["frames"]}
    return evidence


def export(main,physical,cases,out):
    if out.exists() or not out.is_relative_to(main.parent) or out.is_relative_to(main):
        raise ValueError("Use an unused sibling directory on the test volume")
    work=Lab(out)
    with lock(out/".lock"):
        details=inventory(main,physical,cases,out/"index")
        free=storage(work.cfg,out)
        if free-details["bytes"]/2**30<work.cfg["min_disk_free_gib"]:
            raise RuntimeError("Insufficient reserve to copy the delivery")
        destination=out/"payload"
        destination.mkdir()
        subprocess.run(["rsync","-a","--files-from="+str(out/"index/files.txt"),str(main.parent)+"/",
                        str(destination)+"/"],check=True)
        subprocess.run(["sha256sum","--quiet","-c",str(out/"index/SHA256SUMS")],cwd=destination,check=True)
        receipt=relocation(work,destination/main.name,main)
        for g in ("H","M90"):
            tag="C_"+g
            expected=read(main/"observe/dev"/tag/"motion/manifest.json")
            for row in expected["frames"]:
                if any(row[k]!=v for k,v in receipt[tag][row["id"]].items()):
                    raise ValueError("Different relocated Gaussian rendering")
        write(out/"index/report.json",dict(**details,destination=str(destination),source=str(main),
                isolation="fresh read-only mount namespace per stage, original tree absent",
                status="PASS",reopen=receipt))
        print(details,"reopened",list(receipt))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("main","physical","cases","out"):
        p.add_argument(name,type=Path)
    export(**{k:v.resolve() for k,v in vars(p.parse_args()).items()})
