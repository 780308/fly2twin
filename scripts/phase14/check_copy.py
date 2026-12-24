"""Verify the distributed standalone payload. Source receipts live in the checkout, not the copy."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

INDEX = Path(__file__).resolve().parents[2]/"study/phase14/evidence/delivery"


def digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(2**20),b""):
            result.update(block)
    return result.hexdigest()


def verify(root, index=INDEX):
    report = json.loads((index/"report.json").read_text())
    names = (index/"files.txt").read_text().splitlines()
    if (report["status"]!="PASS" or digest(index/"files.txt")!=report["file_list_sha256"]
            or digest(index/"SHA256SUMS")!=report["manifest_sha256"]
            or sorted(set(names))!=names or len(names)!=report["files"]):
        raise ValueError("Unexpected delivery manifest")
    size = 0
    for key,line in zip(names,(index/"SHA256SUMS").read_text().splitlines(),strict=True):
        checksum,name = line.split("  ",1)
        path = root/name
        if (key!=name or Path(name).is_absolute() or ".." in Path(name).parts or
                path.resolve(strict=True)!=path or not path.is_file() or digest(path)!=checksum):
            raise ValueError(f"Unverified payload entry {key}")
        size += path.stat().st_size
    if size!=report["bytes"]:
        raise ValueError("Incorrect payload size")
    print(len(names),"verified files,",size,"bytes",flush=True)
    return report


def reopen(root, report, out):
    from scripts.phase12.runtime import write
    from scripts.phase12.runner import lock
    from .delivery import relocation
    from .jobs import Lab
    if out.exists() or out.is_relative_to(root):
        raise ValueError("Choose a new check directory outside the copy")
    lab = Lab(out)
    with lock(out/".lock"):
        data = relocation(lab,root/report["main"],Path(report["source"]))
        expected = report["reopen"]
        for k,v in data.items():
            if k.startswith("A_"):
                path = Path(expected[k]["dataset"]["resolves_to"])
                expected[k]["dataset"]["resolves_to"] = str(root/path.relative_to(report["destination"]))
        if data!=expected:
            raise ValueError("Copy differs from the approved asset or renders")
        write(out/"confirmed.json",dict(payload=str(root),status="PASS",assets=list(data),files=report["files"],
            bytes=report["bytes"],manifest=report["manifest_sha256"],reopen=data))
        print("PASS",list(data))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("payload",type=Path)
    cli.add_argument("--reopen",type=Path,help="Additional server check in an empty run directory; requires GPU")
    args = cli.parse_args()
    root = args.payload.resolve(strict=True)
    result = verify(root)
    if args.reopen:
        reopen(root,result,args.reopen.resolve())
