"""Resume a pinned public VGGT-1B safetensors download using verified HTTP ranges."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from threading import local
import time

import requests


REVISION = "860abec7937da0a4c03c41d3c269c366e82abdf9"
MODEL = "facebook/VGGT-1B"
NAME = "model.safetensors"
SIZE = 5_026_367_224
SHA256 = "f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e"
URL = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{NAME}"
ENDPOINTS = {
    "official": URL,
    "modelscope": f"https://modelscope.cn/models/{MODEL}/resolve/master/{NAME}",
    "hf-mirror": f"https://hf-mirror.com/{MODEL}/resolve/{REVISION}/{NAME}",
}


def download(root, workers, chunk_mib, endpoint):
    root.mkdir(parents=True, exist_ok=True)
    output = root / NAME
    block = chunk_mib * 1024**2
    parts = root / f"parts-{chunk_mib}MiB"
    started = time.monotonic()
    transport = ENDPOINTS[endpoint]
    sessions = local()
    if not output.is_file():
        parts.mkdir(exist_ok=True)

        def fetch(start):
            end = min(start + block, SIZE) - 1
            length = end - start + 1
            part = parts / f"{start:013d}"
            if part.is_file() and part.stat().st_size == length:
                return part
            tmp = part.with_suffix(".partial")
            if not hasattr(sessions, "http"):
                sessions.http = requests.Session()
                sessions.http.trust_env = endpoint == "official"
            for attempt in range(5):
                try:
                    size = tmp.stat().st_size if tmp.is_file() else 0
                    if size == length:
                        tmp.replace(part)
                        return part
                    if size > length:
                        raise ValueError("Resume part exceeds its assigned range")
                    offset = start + size
                    with sessions.http.get(
                        f"{transport}?download=true&part={start}&from={offset}",
                        headers={"Range": f"bytes={offset}-{end}"},
                        stream=True,
                        timeout=(20, 90),
                    ) as response:
                        expected = f"bytes {offset}-{end}/{SIZE}"
                        if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                            raise ValueError(f"HTTP {response.status_code}; expected Content-Range {expected}")
                        with tmp.open("ab") as stream:
                            for data in response.iter_content(1024**2):
                                stream.write(data)
                    if tmp.stat().st_size != length:
                        raise ValueError("Incomplete content-range response")
                    tmp.replace(part)
                    return part
                except (OSError, ValueError, requests.RequestException) as error:
                    if attempt == 4:
                        raise RuntimeError(f"Public checkpoint range failed at {start}: {type(error).__name__}") from None
                    time.sleep(2**attempt)
            raise AssertionError("Unreachable range retry state")

        sorted_parts = []
        ranges = range(0, SIZE, block)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(fetch, start) for start in ranges}
            last_report = started
            while pending:
                completed, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                sorted_parts.extend(future.result() for future in completed)
                now = time.monotonic()
                if now - last_report >= 29 or not pending:
                    received = 0
                    for part in parts.iterdir():
                        try:
                            received += part.stat().st_size
                        except FileNotFoundError:
                            pass  # A worker just renamed this part.
                    print(f"{len(sorted_parts)}/{len(ranges)} complete ranges, "
                          f"{received}/{SIZE} bytes staged in {now-started:.1f}s", flush=True)
                    last_report = now
        tmp_output = output.with_suffix(".partial")
        digest = hashlib.sha256()
        with tmp_output.open("wb") as target:
            for part in sorted(sorted_parts):
                with part.open("rb") as source:
                    while data := source.read(4 * 1024**2):
                        target.write(data)
                        digest.update(data)
        if tmp_output.stat().st_size != SIZE or digest.hexdigest() != SHA256:
            raise ValueError("Assembled file does not match upstream size and SHA-256")
        tmp_output.replace(output)
        for part in sorted_parts:
            part.unlink()
        parts.rmdir()
    else:
        with output.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256")
        if output.stat().st_size != SIZE or digest.hexdigest() != SHA256:
            raise ValueError("Existing file does not match upstream size and SHA-256")
    identity = {
        "model": MODEL, "revision": REVISION, "url": URL, "file": str(output.resolve()),
        "endpoint_for_this_invocation": endpoint, "transport_url": transport,
        "bytes": SIZE, "sha256": SHA256, "official_lfs_sha256_verified": True,
        "utc": datetime.now(timezone.utc).isoformat(),
        "seconds_this_invocation": round(time.monotonic() - started, 2),
    }
    (root / "weights.json").write_text(json.dumps(identity, indent=2) + "\n")
    print(json.dumps(identity, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--chunk-mib", type=int, default=32)
    parser.add_argument("--endpoint", choices=sorted(ENDPOINTS), default="official")
    args = parser.parse_args()
    if min(args.workers, args.chunk_mib) < 1:
        parser.error("Workers and chunk size must be positive")
    download(args.output, args.workers, args.chunk_mib, args.endpoint)
