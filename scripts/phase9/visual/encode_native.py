"""Verify and encode the Isaac Sim Gaussian capture's native frame sequence."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from PIL import Image

from recon.io.common import dump


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(source, output, ffmpeg, ffprobe):
    capture = json.loads((source / "capture_receipt.json").read_text())
    ledger = source / capture["frame_ledger_file"]
    trajectory = source / capture["trajectory_file"]
    if capture["frame_ledger_sha256"] != sha(ledger) or capture["trajectory_sha256"] != sha(trajectory):
        raise ValueError("Native frame ledger or solver trajectory changed")
    if capture["physics_validation_sha256"] != sha(source / "physics_validation.json"):
        raise ValueError("Native physics receipt changed")
    if capture["native_visibility_sha256"] != sha(source / "native_visibility_receipt.json"):
        raise ValueError("Gaussian visibility control changed")
    rows = [json.loads(line) for line in ledger.open()]
    if len(rows) != capture["frame_count"]:
        raise ValueError("Recorded and actual native frame counts differ")
    indices = [row["index"] for row in rows]
    if indices != list(range(len(rows))):
        raise ValueError("Native frame numbers are not consecutive")
    iterations = [row["render"]["hydra_frame_number"] for row in rows]
    if any(two <= one for one, two in zip(iterations, iterations[1:])):
        raise ValueError("Native Hydra render sequence is not strictly increasing")
    file_digests = {row["render"]["sha256"] for row in rows}
    if len(file_digests) < len(rows)//2:
        raise ValueError("Native camera returned too many duplicate images")
    width, height = capture["capture_resolution"]
    for row in rows:
        file = source / row["render"]["file"]
        if sha(file) != row["render"]["sha256"]:
            raise ValueError(f"Native PNG hash differs for {file}")
        with Image.open(file) as image:
            if image.size != (width, height):
                raise ValueError(f"Native PNG resolution changed for {file}")
    output.mkdir()
    mp4 = output / "tum_t2_native_physx.mp4"
    fps = capture["native_capture_fps"]
    argv = [str(ffmpeg), "-v", "error", "-framerate", str(fps), "-i", str(source / "frames" / "%06d.png"),
            "-c:v", "libx264", "-crf", "17", "-threads", "3", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)]
    subprocess.run(argv, check=True)
    parsed = json.loads(subprocess.check_output([str(ffprobe), "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=codec_name,width,height,nb_read_frames,r_frame_rate:format=duration", "-of", "json", str(mp4)]))
    if int(parsed["streams"][0]["nb_read_frames"]) != len(rows):
        raise ValueError("Native MP4 did not decode every frame")
    dump(output / "visual_native_media_receipt.json", {
        "movie": mp4.name, "decoded": parsed, "movie_sha256": sha(mp4),
        "frame_count": len(rows), "fps": fps, "frame_ledger_sha256": sha(ledger),
        "unique_frame_pixel_source_sha256_n": len(file_digests), "hydra_frame_first_last": [iterations[0], iterations[-1]],
        "native_capture_receipt_sha256": sha(source / "capture_receipt.json"), "encode_argv": argv
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("source", "output", "ffmpeg", "ffprobe"):
        parser.add_argument(path, type=Path)
    args = parser.parse_args()
    run(args.source, args.output, args.ffmpeg, args.ffprobe)
