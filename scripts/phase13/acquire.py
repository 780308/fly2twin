"""Rehydrate the frozen public inputs into a NEW folder and check their exact identity.

The default is offline. Local archives always take precedence. The OBJ and
calibration live outside all raw scene roots. No model or project is cloned.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from time import monotonic

from scripts.phase12.runtime import REPO, fingerprint, now, raw_images, read, sha, write
from .inputs import inventory

WORK = REPO.parent/"fly2twin_work"
ROOM = "rgbd_dataset_freiburg1_room"
OFFICE = "rgbd_dataset_freiburg3_long_office_household"
FR1 = dict(url=f"https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg1/{ROOM}.tgz",
           path="fr1/input_001/"+ROOM+".tgz",
           sha256="5ace47a1d2e53696bc939a84999293a04a7226958e848a609666691fd3cc38da")
INPUTS = dict(fr1="2c303e95d2d6f3de476af4bcb360addc5c526eb1ba683d84148fb37b8c4a74d5",
              fr3="a42c126656167816cd14780b431e6034247c69667582db88d1743f56eea696fc",
              icl="9b5419139a3c5679cbf4987de3c686ac34fd5ff8b2203dfb957e683d3ceee452")


def unpack(archive, dest):
    count = 0
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts or not (dest/path).resolve().is_relative_to(dest):
                raise ValueError(f"Unsafe archive path {path}")
            if member.isdir():
                (dest/path).mkdir(parents=True, exist_ok=True)
                continue
            if not member.isreg() or not path.parts:
                raise ValueError(f"Unexpected archive member {path}")
            target = dest/path
            target.parent.mkdir(parents=True, exist_ok=True)
            with stream.extractfile(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
            if target.stat().st_size != member.size:
                raise IOError(f"Incomplete extraction: {path}")
            count += 1
    return count


def obtain(row, cache, out, allow):
    rel = Path(row["path"])
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("Invalid relative archive location")
    paths = [cache/rel, cache/rel.name]
    if row == FR1:
        paths.extend([cache/"room_from_validated_ranges.tgz",
                      WORK/"phase2_20261201/m6_public_rgbd_01/room_from_validated_ranges.tgz"])
    src = next((p for p in paths if p.is_file()), None)
    dest = out/rel
    dest.parent.mkdir(exist_ok=True, parents=True)
    tic = monotonic()
    if src is None:
        if not allow:
            raise FileNotFoundError(f"No cached {rel}. Supply --cache or --download.")
        tmp = dest.with_suffix(dest.suffix+".part")
        cmd = ["curl", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
               "--retry", "4", "--connect-timeout", "20", "--max-time", "2700",
               "--output", str(tmp), row["url"]]
        subprocess.run(cmd, check=True)
        if sha(tmp) != row["sha256"]:
            raise ValueError(f"Changed upstream bytes: {row['url']}")
        tmp.rename(dest)
        src = dest
    elif sha(src) != row["sha256"]:
        raise ValueError(f"Local archive checksum mismatch: {src}")
    else:
        dest.symlink_to(src)
    verified = monotonic()
    folder = dest.parent/"raw"
    folder.mkdir(exist_ok=True)
    if rel.suffix == ".sim":
        with src.open("rb") as f, (folder/rel.name).open("xb") as g:
            shutil.copyfileobj(f, g)
        count = 1
    else:
        count = unpack(src, folder)
    return dict(path=rel.as_posix(), archive=str(src), sha256=row["sha256"], bytes=src.stat().st_size,
                extracted=count, verify_or_fetch_s=verified-tic, unpack_s=monotonic()-verified)


def build(cache, out, download):
    start = monotonic()
    out.mkdir(parents=True)
    if shutil.disk_usage(out).free < 60*2**30:
        raise RuntimeError("Allow space for fresh RGB-D inputs and a 50 GiB reserve")
    receipt = dict(pid=os.getpid(), source_sha256=sha(Path(__file__)), start=now(), archives=[],
                   scenes={}, download=download)
    inputs = [FR1, *read(REPO/"study/phase13/runs.json")["downloads"]]
    for row in inputs:
        entry = obtain(row, cache, out, download)
        receipt["archives"].append(entry)
        print(entry, flush=True)
        write(out/"acquisition.json", receipt)
    for name, suffix in (("fr1", ROOM), ("fr3", OFFICE), ("icl", "")):
        root = out/name/"input_001/raw"/suffix
        files = raw_images(root) if name == "fr1" else inventory(name, root)
        digest = fingerprint(files)
        if digest != INPUTS[name]:
            raise ValueError(f"Rehydrated {name} roster changed")
        receipt["scenes"][name] = dict(path=str(root), files=len(files), raw_sha256=digest)
    obj = out/"icl/reference_001/raw/living-room.obj"
    if sha(obj) != "510a92993ee7c87bbfe829334a0655860768b6a609439b55e2588f71aa75d968":
        raise ValueError("ICL independent reference changed")
    receipt.update(ended=now(), seconds=monotonic()-start, obj_sha256=sha(obj), status="PASS")
    write(out/"acquisition.json", receipt)
    print(receipt["scenes"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=WORK/"phase13_real2sim")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--download", action="store_true", help="If absent locally, fetch the five pinned public files")
    a = p.parse_args()
    build(a.cache.resolve(), a.out.resolve(), a.download)
