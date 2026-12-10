"""Read back an offline delivery, linked media, frame index and zipped USD dependencies."""
import argparse
import csv
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


class LocalLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("href","src","poster") and value and not value.startswith(("https://","http://","#")):
                self.links.add(value)


def validate(folder, ffmpeg, ffprobe):
    manifest = {}
    for line in (folder/"artifacts.sha256").read_text().splitlines():
        sha, name = line.split("  ",1)
        check(name not in manifest, f"Repeated digest for {name}")
        with (folder/name).open("rb") as data:
            check(digest(data) == sha, f"SHA-256 mismatch in {name}")
        manifest[name] = sha
    listed = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()}
    check(listed == set(manifest) | {"artifacts.sha256"}, "Missing or extra files in the delivery")
    parser = LocalLinks()
    parser.feed((folder/"index.html").read_text())
    check(parser.links <= listed, f"Broken HTML links: {parser.links-listed}")
    for archive in ("scene_package.zip","source.zip","recorded_source.zip","evidence.zip"):
        with ZipFile(folder/archive) as z:
            check(z.testzip() is None, f"Damaged ZIP: {archive}")
            if archive == "scene_package.zip":
                for line in z.read("inputs.sha256").decode().splitlines():
                    expected, name = line.split("  ",1)
                    with z.open(name.removeprefix("./")) as member:
                        check(digest(member) == expected, f"USD package dependency differs: {name}")
    video = json.loads((folder/"video_receipt.json").read_text())
    capture = json.loads((folder/"capture_receipt.json").read_text())
    check(manifest[video["video"]] == video["video_sha256"],"MP4 differs from encoder receipt")
    check(manifest["trajectory.csv"] == capture["trajectory_sha256"],"Trajectory differs from frame capture")
    check(manifest["native_frames.jsonl"] == capture["frame_ledger_sha256"],"Frame ledger differs from capture")
    with (folder/"trajectory.csv").open() as handle:
        trajectory = list(csv.DictReader(handle))
    with (folder/"native_frames.jsonl").open() as handle:
        frames = [json.loads(line) for line in handle]
    check(len(frames) == len(video["frame_mapping"]) == video["decoded_frames"],"Frame count differs")
    for index, (frame, mapping) in enumerate(zip(frames,video["frame_mapping"])):
        tick = frame["tick"]
        check(index == frame["index"] == mapping["frame"] and tick == mapping["physx_tick"] == int(trajectory[tick]["tick"])
              and frame["render"]["sha256"] == mapping["native_sha256"]
              and frame["t_s"] == float(trajectory[tick]["t_s"]), f"Evidence mismatch at frame {index}")
    videos = {}
    for movie in sorted(folder.glob("*.mp4")):
        info = json.loads(subprocess.check_output([ffprobe,"-v","error","-count_frames","-select_streams","v:0",
                       "-show_entries","stream=codec_name,width,height,r_frame_rate,nb_read_frames,duration","-of","json",str(movie)]))
        stream, = info["streams"]
        check(stream["codec_name"] == "h264" and stream["r_frame_rate"] == "30/1" and
              int(stream["nb_read_frames"]) == len(frames), f"Expected one output frame per native frame in {movie}")
        subprocess.run([ffmpeg,"-v","error","-xerror","-i",str(movie),"-f","null","-"],check=True)
        videos[movie.name] = stream
    return {"verified_artifacts": len(manifest),"html_local_targets": len(parser.links),
            "verified_native_frames": len(frames),"verified_solver_samples": len(trajectory),"decoded_media": videos}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--ffmpeg",default="ffmpeg")
    p.add_argument("--ffprobe",default="ffprobe")
    args = p.parse_args()
    print(json.dumps(validate(args.folder,args.ffmpeg,args.ffprobe),indent=2))
