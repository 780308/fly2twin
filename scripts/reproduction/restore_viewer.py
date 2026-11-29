"""Restore the two three.js modules omitted by the upstream Git build/ ignore rule."""
import argparse
import base64
import hashlib
from io import BytesIO
from pathlib import Path
import tarfile
from urllib.request import urlopen

VERSION = "0.180.0"
URL = f"https://registry.npmjs.org/three/-/three-{VERSION}.tgz"
SHA512 = "o+qycAMZrh+TsE01GqWUxUIKR1AL0S8pq7zDkYOQw8GqfX8b8VoCKYUoHbhiX5j+7hr8XsuHDVU6+gkQJQKg9w=="
DEST = Path(__file__).resolve().parents[2] / "viewer/vendor/three/build"


def restore(archive):
    if archive:
        data = archive.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            data = response.read()
    if hashlib.sha512(data).digest() != base64.b64decode(SHA512):
        raise ValueError("The three.js archive differs from the pinned npm package")
    with tarfile.open(fileobj=BytesIO(data)) as package:
        DEST.mkdir(parents=True, exist_ok=True)
        for name in ("three.module.js", "three.core.js"):
            content = package.extractfile(f"package/build/{name}").read()
            target = DEST / name
            if target.exists() and target.read_bytes() == content:
                continue
            temporary = target.with_suffix(".part")
            temporary.write_bytes(content)
            temporary.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    restore(parser.parse_args().archive)
