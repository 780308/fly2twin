"""Verify each native TUM engineering image, its live solver tick, and decoded movie PTS."""
import argparse
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(source, reference, output, ffmpeg, ffprobe, label):
    output.mkdir()
    capture = json.loads((source / "capture_receipt.json").read_text())
    physics = json.loads((source / "physics_validation.json").read_text())
    ledger = source / capture["frame_ledger_file"]
    track = source / capture["trajectory_file"]
    if physics["status"] != "PASS" or sha(track) != capture["trajectory_sha256"] or sha(ledger) != capture["frame_ledger_sha256"]:
        raise ValueError("Source physics or frame ledger mismatch")
    match = {name: sha(source/name) == sha(reference/name) for name in
             (track.name, "contacts_tum_patrol.csv")}
    if not all(match.values()):
        raise ValueError("Recorded solve differs from the frozen engineering reference")
    frames = [json.loads(line) for line in ledger.open()]
    with track.open() as stream:
        states = list(csv.DictReader(stream))
    rate = int(capture["native_capture_fps"])
    stride = int(capture["frame_tick_stride"])
    if (rate*stride != 120 or capture["frame_count"] != len(frames) or
            [f["tick"] for f in frames] != list(range(0, len(states), stride))):
        raise ValueError("Incomplete frame sequence")
    ndc_max = 0.
    min_std = np.inf
    hashes = set()
    for i, f in enumerate(frames):
        image = source/f["render"]["file"]
        if sha(image) != f["render"]["sha256"] or f["index"] != i:
            raise ValueError(f"Frame identity failure at {i}")
        if any(abs(f[k] - float(states[f["tick"]][k])) > 1e-9 for k in ("t_s","x_m","y_m","z_m","qx","qy","qz","qw")):
            raise ValueError(f"Solver pose mismatch at frame {i}")
        with Image.open(image) as im:
            im.load()
            if im.size != tuple(capture["capture_resolution"]):
                raise ValueError(f"Changed image dimensions at {i}")
            min_std = min(min_std, np.asarray(im.convert("RGB")).std())
        ndc_max = max(ndc_max, max(map(abs, f["render"]["robot_center_ndc"])))
        hashes.add(f["render"]["sha256"])
    if min_std < 8 or ndc_max > 1 or capture["room_mesh_blocks_robot_center_frames"] or len(hashes) < len(frames)//2:
        raise ValueError("Camera visibility or pixel variation checks failed")
    movie = output / f"tum_{label}_native_physx.mp4"
    subprocess.run([str(ffmpeg),"-v","error","-framerate",str(rate),"-i",str(source/"frames/%06d.png"),
                    "-c:v","libx264","-crf","17","-threads","3","-pix_fmt","yuv420p","-movflags","+faststart",str(movie)],check=True)
    p = json.loads(subprocess.check_output([str(ffprobe),"-v","error","-select_streams","v:0","-show_frames",
                                            "-show_entries","frame=pts:stream=time_base,width,height,codec_name",
                                            "-of","json",str(movie)]))
    timebase = Fraction(p["streams"][0]["time_base"])
    if [int(f["pts"])*timebase for f in p["frames"]] != [Fraction(f["tick"],120) for f in frames]:
        raise ValueError("Video PTS and live solver ticks differ")
    receipt = {"visual_layer":label,"renderer":capture["renderer"],"native_frames":len(frames),
               "decoded_frames":len(p["frames"]),"fps":rate,"dimensions":capture["capture_resolution"],
               "actual_xy_m":physics["native_metrics"]["path_length_m"],"frame_ticks":[frames[0]["tick"],frames[-1]["tick"]],
               "tick_stride":stride,"trajectory_states":len(states),"same_reference_hash":match,
               "robot_center_max_abs_ndc":ndc_max,"mesh_occluded_frames":capture["room_mesh_blocks_robot_center_frames"],
               "minimum_rgb_std":min_std,"unique_image_hashes":len(hashes),"pts_matches":len(frames),"movie":movie.name,
               "sha256":{str(path):sha(path) for path in (ledger,track,source/"physics_validation.json",movie)}}
    (output/"media_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    for key, i in (("start",0),("travel",len(frames)//2),("finish",len(frames)-1)):
        with Image.open(source/frames[i]["render"]["file"]) as im:
            im.convert("RGB").save(output/f"{key}.webp",quality=88)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","reference","output","ffmpeg","ffprobe"):
        parser.add_argument(name,type=Path)
    parser.add_argument("label",choices=("t0","t3_surface","t3_gaussian"))
    encode(**vars(parser.parse_args()))
