"""One-time lock after development. Never open a confirmation observation or path label here."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess

from scripts.phase12.runtime import REPO, now, read, revision, sha, write
from scripts.phase12.runner import lock
from .acquire import FIRST, HASH, PROTOCOL
from .pipeline import A, PNP
from .counts import assess, read_rows


def records(run):
    code, products = {}, {}
    for path in sorted((run/"_state").rglob("*.json")):
        record = read(path)
        name = record["stage"]
        if "confirm" in name or record["status"] != "complete" or record["exit"] != 0:
            raise RuntimeError(f"Ineligible development stage: {name}")
        if path != run/"_state"/(name+".json") or name in products:
            raise ValueError("Ambiguous stage")
        products[name] = record["product"]
        for filename,digest in record["code"].items():
            if code.setdefault(filename,digest) != digest:
                raise ValueError("Other implementation used by a development stage")
    files = ["jobs.py","pipeline.py","__main__.py","acquire.py","seal.py"]
    more = [REPO/"scripts/phase14"/name for name in files]
    more.extend(sorted((REPO/"scripts/phase14/physical").glob("*.py")))
    more.extend(sorted((REPO/"scripts/phase13/physical").glob("*.py")))
    more.extend([REPO/"scripts/phase12/runner.py",REPO/"scripts/phase12/server.json"])
    for path in more:
        code.setdefault(str(path.relative_to(REPO)),sha(path))
    for rel,digest in code.items():
        if (sha(REPO/rel) != digest or
                sha256(subprocess.check_output(["git","show","HEAD:"+rel],cwd=REPO)).hexdigest() != digest):
            raise ValueError(f"Commit the exact implementation first: {rel}")
    return products, dict(sorted(code.items()))


def prepare(run, physical, output):
    root = REPO/"study/phase14"
    if (output.exists() or (root/"confirmation.json").exists() or sha(PROTOCOL) != HASH or
            any((run/x/"confirm").exists() for x in ("capture","eligibility","observe","score","local"))
            or any((physical/x).exists() for x in ("reference_confirm","confirm_H","confirm_M90","score_confirm"))):
        raise RuntimeError("A confirmation product or seal already exists, or the protocol changed")
    path = root/"evidence/physical/frozen_paths.json"
    frozen = read(path)
    if frozen["protocol_commit"] != FIRST or frozen["protocol_sha256"] != HASH:
        raise ValueError("Wrong physical protocol")
    for key in ("dev", "confirm", "regression"):
        if sha(physical/frozen[key]["file"]) != frozen[key]["sha256"]:
            raise ValueError("Physical candidates changed")
    parents, code = records(run)
    lists = read(run/"lists/lock.json")["products"]
    for rel,digest in lists.items():
        if digest != sha(run/"lists"/rel) or digest != sha(root/"lists"/rel):
            raise ValueError("Camera or replacement list changed")
    labels = ["A_"+g for g in A]+["C_H","C_M90"]
    rows = []
    for tag in labels:
        for kind in ("score","local","observe"):
            if kind+"/dev/"+tag not in parents:
                raise ValueError(f"Missing development outcome: {kind} {tag}")
        rows.extend(read_rows(run/"score/dev"/tag/"frames.csv"))
    stats = assess(rows,labels)
    trigger = read(run/"decision/trigger.json")
    if (stats["effect"] != trigger["delta"] or trigger["E2"] != "GO_AFTER_RESOURCE_CHECK" or
            not trigger["explore"] or not {"guide","score/explore/A_M36","score/explore/A_G36",
                "local/dev/world","local/dev/A_H_high","witness/pilot_H"} <= parents.keys()):
        raise ValueError("Incomplete decision or exploratory record")
    exports = {}
    for g in ("H","M90"):
        witness = read(run/"witness"/g/"receipt.json")
        if (witness["iteration"] != 50000 or witness["status"] != "PASS"
                or witness["active_sh_degree"] != 3 or witness["training_cameras"] != 362):
            raise ValueError("Incomplete classic C")
        exports[g] = witness["export_sha256"]
    seal = dict(time_utc=now(), source=revision()["head"], protocol=HASH,
        development_root=str(run), labels_released_before_lock=False, lists=lists,
        arms=labels, localization=[*labels,"A_H_high","world"], local_geometry=list(PNP),
        repeated_builds={"A_H":"A_H_r","A_M90":"A_M90_r"}, alternative="A_M90_b",
        reload_and_rescore=["A_H","A_M90","C_H","C_M90"], gallery="gallery_low.json",
        physical_candidate_summary=sha(path), physical_root=str(physical),
        physical_paths=frozen["confirm"]["sha256"],
        physical_builds={g:sha(physical/("build_"+g)/"result/build.json") for g in ("H","M90")},
        exploration_only=["A_M36","A_G36"], exploration=sha(run/"guide/groups.json"),
        development_trigger=sha(run/"decision/trigger.json"), gaussian_export=exports, code=code, parents=parents)
    write(output,seal)
    print(output,sha(output),len(parents),"sealed parents",len(code),"dependencies")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("physical",type=Path)
    args = p.parse_args()
    run = args.run.resolve(strict=True)
    with lock(run/".lock"):
        prepare(run,args.physical.resolve(strict=True),PROTOCOL.with_name("confirmation.json"))
