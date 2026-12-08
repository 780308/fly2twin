"""Freeze public bit-identical asset identities and publish a verified subset to object storage."""
import argparse
import hashlib
import json
from pathlib import Path

ORIGIN = "https://fly2twin-windsor-assets.buzzy-stoat-0775.chatgpt.site"
CHUNK = 8 * 1024 * 1024

def files(root):
    export = root / "phase4_20261208/w3_final_512_42_01/asset/export"
    video = root / "phase4_20261208/w1_windsor_512_s42_r2/video"
    surface = root / "phase2_20261201/m7_video_01/asset/surface"
    return [export / name for name in ("gaussians.ply","high.spz","medium.spz","cloud.ply","cameras.npz")] + [video / "walkthrough.mp4", video / "frames.npz", surface / "surface.ply", surface / "collision.obj"]

def index(root):
    result = {}
    for path in files(root):
        digest = hashlib.sha256()
        parts = []
        with path.open("rb") as stream:
            while block := stream.read(CHUNK):
                parts.append(hashlib.sha256(block).hexdigest())
                digest.update(block)
        result[path.name] = dict(bytes=path.stat().st_size,sha256=digest.hexdigest(), parts=parts, url=f"{ORIGIN}/assets/{path.name}")
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("worker",type=Path,help="Generated Worker entry")
    args = parser.parse_args()
    assets = index(args.work)
    args.manifest.write_text(json.dumps({"source_commit":"4466a0255ed2ba3484ced01814605ab62a5d8757", "chunk_bytes":CHUNK, "assets":assets},indent=2)+"\n")
    template = Path(__file__).with_name("media_worker.js").read_text()
    args.worker.write_text(template.replace("/* ASSET_INDEX */ {}",json.dumps(assets)))
