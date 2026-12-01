#!/usr/bin/env python3
"""Reuse the original PTS scan with a bounded-depth FFmpeg select expression."""

from pathlib import Path
import re
import subprocess
import time

import numpy as np

from recon.video.extract_frames import display_chain
from scripts.truck import frontend_video


def expression(indices):
    if len(indices) == 1:
        return f"eq(n\\,{indices[0]})"
    mid = len(indices) // 2
    return f"({expression(indices[:mid])}+{expression(indices[mid:])})"


def extract(video, out, dense, keep, meta, hdr, long_edge, quality):
    folder = out / "frames_sfm"
    folder.mkdir()
    chain = f"select='{expression(dense)}',showinfo=checksum=0,{display_chain(meta, hdr, long_edge)}"
    command = ["ffmpeg", "-v", "info", "-nostdin", "-threads", "4", "-copyts", "-i", str(video), "-map", "0:v:0", "-an",
               "-filter_threads", "2", "-vf", chain, "-fps_mode", "passthrough", "-q:v", str(quality),
               "-threads", "2", "-start_number", "1", "-f", "image2", str(folder / "%05d.jpg")]
    started = time.perf_counter()
    result = subprocess.run(command, capture_output=True, text=True)
    (out / "selected-showinfo.log").write_text(result.stderr)
    if result.returncode:
        raise RuntimeError(f"FFmpeg extraction failed. See {out / 'selected-showinfo.log'}")
    with np.load(out / "decoded_scan.npz", allow_pickle=False) as scan:
        expected_pts = scan["pts"][dense].tolist()
    observed_pts = [int(v) for v in re.findall(r"\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:", result.stderr)]
    sequence = sorted(folder.glob("*.jpg"), key=lambda p: int(p.stem))
    if len(sequence) != len(dense) or observed_pts != expected_pts:
        raise RuntimeError("Decoded PTS for the selected JPEGs differ from the PyAV ledger")
    staged = [p.rename(folder / f"stage{i:05d}.jpg") for i, p in enumerate(sequence)]
    for path, frame_index in zip(staged, dense):
        path.rename(folder / f"{frame_index:05d}.jpg")
    (out / "frames").symlink_to(folder.name, target_is_directory=True)
    return {"dense_frames": len(sequence), "kept_frames": len(keep), "seconds": time.perf_counter() - started,
            "ffmpeg_verified_pts": len(observed_pts), "ffmpeg_selected_trace": str(out / "selected-showinfo.log"),
            "select_expression": "balanced sum of exact decoded frame-index predicates"}


if __name__ == "__main__":
    frontend_video.extract = extract
    frontend_video.main()
