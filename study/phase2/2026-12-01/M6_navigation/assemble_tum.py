"""Join verified HTTP byte ranges with the TUM archive identity; validate gzip and extract."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
import time


RANGES = ((0, 99_999_999), (100_000_000, 199_999_999), (200_000_000, 299_999_999),
          (300_000_000, 399_999_999), (400_000_000, 527_460_483), (527_460_484, 654_920_966),
          (654_920_967, 782_381_449))
SIZE = 782_381_450
ETAG = "2ea2318a-4ae2a19f21e80"


def run(run_dir):
    archive = run_dir / "room_from_validated_ranges.tgz"
    parts = [(run_dir / f"{a}-{b}.bin", run_dir / f"{a}-{b}.headers", a, b) for a, b in RANGES]
    while not all(p.exists() and p.stat().st_size == b - a + 1 for p, _, a, b in parts):
        time.sleep(3)
    with archive.open("xb") as target:
        for file, header, a, b in parts:
            response = header.read_text().lower()
            if f"content-range: bytes {a}-{b}/{SIZE}" not in response or f'etag: "{ETAG}"' not in response:
                raise ValueError(f"Unexpected archive identity on {file}")
            with file.open("rb") as chunk:
                shutil.copyfileobj(chunk, target)
    assert archive.stat().st_size == SIZE
    with archive.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    (run_dir / "archive.sha256").write_text(f"{digest}  {archive.name}\n")
    target = run_dir / "input"
    target.mkdir(exist_ok=False)
    with tarfile.open(archive, mode="r:gz") as tar:
        tar.extractall(target, filter="data")
    print(f"TUM archive: {SIZE} bytes, SHA-256 {digest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    run(parser.parse_args().run_dir)
