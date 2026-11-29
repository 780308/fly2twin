"""Locate the approved Meta checkpoint or retrieve it from its official gated origin."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import urllib.error
import urllib.request

REPO = Path(__file__).resolve().parents[2]
WORK = REPO.parent / "fly2twin_work"
OUT = WORK / "progress/round2/omega"
NAME = "vggt_omega_1b_512.pt"
BYTES = 4576706117
HUB = "https://huggingface.co"
MODEL = "facebook/VGGT-Omega"
REVISION = "1041e80fc0e911235d3426b0a3d9a81075111a53"
URL = f"{HUB}/{MODEL}/resolve/main/{NAME}"


def token():
    # Credential values stay in memory and are attached only to the official HTTPS origin.
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.getenv(key):
            return os.environ[key].strip(), key
    hfhome = Path(
        os.getenv(
            "HF_HOME", Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"
        )
    )
    for path in (
        Path(os.getenv("HF_TOKEN_PATH", hfhome / "token")),
        Path.home() / ".huggingface/token",
    ):
        if path.is_file() and path.read_text().strip():
            return path.read_text().strip(), "HF active token file"
    git = subprocess.run(
        ["git", "-c", "credential.interactive=false", "credential", "fill"],
        input="protocol=https\nhost=huggingface.co\n\n",
        text=True,
        capture_output=True,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "/bin/false"},
    )
    for line in git.stdout.splitlines():
        if line.startswith("password=") and line[9:]:
            return line[9:], "Git credential helper for huggingface.co"
    return None, None


def fetch(url, method="GET", byte_range=False):
    req = urllib.request.Request(url, method=method)
    key, _ = token()
    if key:
        req.add_unredirected_header("Authorization", f"Bearer {key}")
    if byte_range:
        req.add_header("Range", "bytes=0-0")
    return urllib.request.urlopen(req, timeout=40)


def cached_files():
    home = Path(
        os.getenv(
            "HF_HOME", Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"
        )
    )
    hub = Path(os.getenv("HF_HUB_CACHE", os.getenv("HUGGINGFACE_HUB_CACHE", home / "hub")))
    paths = [
        Path(os.environ[k]).expanduser()
        for k in ("OMEGA_WEIGHTS", "VGGT_OMEGA_WEIGHTS")
        if os.getenv(k)
    ]
    paths += [
        OUT / "checkpoint" / NAME,
        REPO / "models" / NAME,
        REPO / "Data/Model" / NAME,
        REPO / "DataSet/Model" / NAME,
    ]
    paths += sorted((hub / "models--facebook--VGGT-Omega/snapshots").glob("*/" + NAME))
    return [p.resolve() for p in paths if p.is_file() and os.access(p, os.R_OK)]


def check_file(path, digest=None):
    if path.stat().st_size != BYTES:
        raise ValueError(f"File size differs from official 1B-512 metadata: {path}")
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if digest and actual.lower() != digest.lower():
        raise ValueError("Checkpoint SHA-256 differs from the supplied identity")
    return {"path": str(path), "sha256": actual, "bytes": BYTES}


def acquire():
    candidates = cached_files()
    if candidates:
        return {
            **check_file(candidates[0], os.getenv("OMEGA_SHA256")),
            "source": "local approved copy",
            "provided_digest_verified": bool(os.getenv("OMEGA_SHA256")),
        }
    with fetch(f"{HUB}/api/models/{MODEL}/tree/{REVISION}?expand=true") as r:
        row = next(x for x in json.load(r) if x["path"] == NAME)
    if row["size"] != BYTES:
        raise ValueError("Pinned checkpoint metadata differs in size")
    oid = row.get("lfs", {}).get("oid", "")
    expected = oid if re.fullmatch("[a-fA-F0-9]{64}", oid) else None
    dest = OUT / "checkpoint" / NAME
    dest.parent.mkdir(exist_ok=True)
    temp = dest.with_suffix(".partial")
    with fetch(f"{HUB}/{MODEL}/resolve/{REVISION}/{NAME}") as r, temp.open("wb") as f:
        shutil.copyfileobj(r, f, 4 * 1024 * 1024)
    identity = check_file(temp, expected)
    temp.replace(dest)
    return {
        **identity,
        "path": str(dest),
        "revision": REVISION,
        "source": "official HTTPS pinned revision",
        "official_lfs_sha256_verified": bool(expected),
    }


def probe():
    report = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "repo": MODEL,
        "checkpoint": NAME,
        "url": URL,
        "official_source": "https://github.com/facebookresearch/vggt-omega",
        "normal_auth_source": token()[1],
        "cached_files": [str(p) for p in cached_files()],
        "stored_tokens_file_exists": (
            Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface")) / "stored_tokens"
        ).is_file(),
        "netrc_file_exists": (Path.home() / ".netrc").is_file(),
        "official_size_bytes": BYTES,
    }
    try:
        with fetch(URL, byte_range=True) as r:
            report.update(http_status=r.status, first_byte_read=bool(r.read(1)))
    except urllib.error.HTTPError as e:
        report.update(
            http_status=e.code,
            server_error_code=e.headers.get("x-error-code"),
            first_byte_read=False,
        )
    except OSError as e:
        report.update(transport_error=type(e).__name__, first_byte_read=False)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("probe", "acquire"))
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == "probe":
        report = probe()
        path = OUT / "access.json"
    else:
        try:
            report = acquire()
        except urllib.error.HTTPError as e:
            raise SystemExit(
                f"Official checkpoint HTTP {e.code} {e.headers.get('x-error-code', '')}. See access.json."
            ) from None
        path = OUT / "weights.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(path)
    print(json.dumps(report, ensure_ascii=False))
