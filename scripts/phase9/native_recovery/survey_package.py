"""Stage a fresh, hash-checked engineering T0 package with two measured cameras."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()

def prepare(base, shots, output):
    manifest = json.loads((base / "package_receipt.json").read_text())
    output.mkdir()
    for name, digest in manifest["sha256"].items():
        if sha(base / name) != digest:
            raise ValueError(f"Package mismatch: {name}")
        shutil.copyfile(base / name, output / name)
    shutil.copyfile(shots, output / "survey_film.json")
    manifest["sha256"]["survey_film.json"] = sha(shots)
    (output / "package_receipt.json").write_text(json.dumps(manifest, indent=2) + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "shots", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    prepare(args.base, args.shots, args.output)
