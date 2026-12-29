"""Rebuild the local-only viewer in a fresh directory, validate all assets and play back the cards."""

import argparse
from pathlib import Path
import shutil
from scripts.phase12.runtime import REPO, files, read, sha
from ..paths import R, E
from ..portable import require
from . import build, browser, video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", help="New directory name inside the server execution root"
    )
    parser.add_argument("--browser", action="store_true")
    run = parser.parse_args()
    if not run.run.isidentifier():
        parser.error("Use an alphanumeric name starting with a letter")
    target = R / run.run
    target.mkdir()
    checks = target / "checks"
    pack = target / "pack"
    build.produce(pack, checks)
    shutil.copyfile(Path(__file__).with_name("index.html"), pack / "index.html")
    tools = read(REPO / "scripts/phase12/server.json")
    video.main(
        pack,
        checks,
        *[(REPO / tools[name]).resolve(strict=True) for name in ("ffmpeg", "ffprobe")],
    )
    if run.browser:
        browser.run((pack / "index.html").resolve(), checks)
    reference = read(E / "review/delivery.json")
    require(
        all(sha(pack / k) == v for k, v in reference["entry_sha256"].items()),
        "entry bytes",
    )
    actual = files(pack)
    require(
        len(actual) == reference["files"] and actual == files(R / "inspector_001"),
        "changed offline viewer",
    )
    print(
        "PASS",
        len(actual),
        "identical files, including query PNG, mask, heat, lossless rendering, HTML and MP4",
    )


if __name__ == "__main__":
    main()
