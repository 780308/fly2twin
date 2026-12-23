"""Distribute each immutable server tar with data attribution and any robot license."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfileobj
from zipfile import ZipFile, ZipInfo

from .delivery import STUDY, read, sha

ROBOT = STUDY.parent / "phase6/2026-12-08/P0_robot_model/robot_description/LICENSE-TurtleBot3"
LICENSE_SHA256 = "f9946796a8a5bd5981565142fa42e3b0cc36aef6f80e86beaf5905b3c0fef1b5"


def write_member(z, name, source):
    info = ZipInfo(name)
    info.external_attr = 0o100644 << 16
    if isinstance(source, bytes):
        z.writestr(info, source)
    else:
        with source.open("rb") as f, z.open(info, "w") as out:
            copyfileobj(f, out, 1024 * 1024)


def distribute(root, out):
    out.mkdir(parents=True)
    if sha(ROBOT) != LICENSE_SHA256:
        raise ValueError("Unexpected TurtleBot3 license")
    notice = STUDY / "NOTICE.md"
    assets = STUDY / "evidence/artifacts.json"
    receipt = dict(source_sha256=sha(Path(__file__)), input_sha256=sha(assets), bundles={})
    for name, g in read(assets)["groups"].items():
        if "archive" not in g:
            continue
        src = root / g["archive"]
        if src.name != name + ".tar" or sha(src) != g["archive_sha256"]:
            raise ValueError(f"Archive drift: {name}")
        files = [src, notice]
        if not name.endswith("_H2"):
            files.append(ROBOT)
        hashes = {p.name: sha(p) for p in files}
        lines = "".join(f"{h}  {k}\n" for k, h in hashes.items()).encode("utf8")
        bundle = out / (name + ".zip")
        with ZipFile(bundle, "x") as z:
            for p in files:
                write_member(z, p.name, p)
            write_member(z, "SHA256SUMS", lines)
        with ZipFile(bundle, "r") as z:
            if z.namelist() != [*hashes, "SHA256SUMS"] or z.read("SHA256SUMS") != lines:
                raise ValueError(f"Incomplete bundle: {name}")
            for key, h in hashes.items():
                digest = sha256()
                with z.open(key) as f:
                    for b in iter(lambda: f.read(1024 * 1024), b""):
                        digest.update(b)
                if digest.hexdigest() != h:
                    raise ValueError(f"Content mismatch: {name}/{key}")
        row = dict(file=bundle.name, sha256=sha(bundle), size=bundle.stat().st_size, members=hashes)
        receipt["bundles"][name] = row
        print(name, row["size"], row["sha256"], flush=True)
    if len(receipt["bundles"]) != 7:
        raise ValueError("Incomplete tar set")
    (out / "bundles.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (out / "SHA256SUMS").write_text("".join(
        f"{r['sha256']}  {r['file']}\n" for r in receipt["bundles"].values()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    distribute(a.root.resolve(), a.out.resolve())
