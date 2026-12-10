"""Assemble a portable offline film, audit receipts, matching source and USD project."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image
from showcase import build


def copy_file(source, target):
    if not source.is_file():
        raise FileNotFoundError(source)
    shutil.copyfile(source, target)


def tree_files(root):
    return sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def write_zip(target, paths):
    with ZipFile(target, "x", ZIP_DEFLATED, compresslevel=5) as archive:
        for source, name in paths:
            archive.write(source, name)


def archived_record_code(repo, final, output):
    """Freeze the exact recorded file contents even if later inspection tools added features."""
    revision = (final/"source_commit.txt").read_text().strip()
    manifest = (final/"code.sha256").read_text()
    with ZipFile(output/"recorded_source.zip","x",ZIP_DEFLATED, compresslevel=5) as archive:
        recorded = set()
        for line in manifest.splitlines():
            expected, relative = line.split("  ", 1)
            raw = subprocess.check_output(["git","show",f"{revision}:{relative}"], cwd=repo)
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"Recording commit does not match {relative}")
            archive.writestr(relative,raw)
            recorded.add(relative)
        dependencies = subprocess.check_output(["git","ls-tree","-r","--name-only",revision,"--",
                                                "scripts/phase6","scripts/phase7","scripts/phase8/film"],
                                               text=True,cwd=repo).splitlines()
        for relative in sorted(set(dependencies)-recorded):
            archive.writestr(relative,subprocess.check_output(["git","show",f"{revision}:{relative}"],cwd=repo))
        archive.writestr("recorded_code.sha256",manifest)
        archive.writestr("source_commit.txt",revision+"\n")


def portable_report(source, output, repo):
    """Keep the report citations usable after moving the delivery directory."""
    work = repo.parent / "fly2twin_work"
    def resolve_link(match):
        label, target = match.groups()
        if target.startswith(("https://", "http://", "#")):
            return match.group(0)
        path = (source.parent / target).resolve()
        if path.parent == source.parent and path.suffix == ".md":
            return f"[{label}]({path.name})"
        if path.is_relative_to(repo):
            if path.is_relative_to(source.parent) and path.is_file():
                dest = output / path.relative_to(source.parent)
            else:
                return f"[{label}](https://github.com/780308/fly2twin/blob/main/{path.relative_to(repo).as_posix()})"
        elif path.is_relative_to(work):
            if path.parent.name == "delivery_001":
                return f"[{label}]({path.name})"
            if path.suffix in (".usd", ".usda", ".usdc") and "phase8_20261210" in path.parts:
                return f"[{label}](scene_package.zip)（包内 `{path.name}`）"
            if not path.is_file() or path.stat().st_size > 4_000_000 or path.suffix in (".mp4", ".zip"):
                return f"{label}（服务器 `fly2twin_work/{path.relative_to(work)}`）"
            dest = output / "references" / path.relative_to(work)
        else:
            return match.group(0)
        dest.parent.mkdir(parents=True, exist_ok=True)
        copy_file(path, dest)
        return f"[{label}]({dest.relative_to(output).as_posix()})"
    text = re.sub(r"\[([^]\n]+)\]\(([^()\s]+)\)", resolve_link, source.read_text())
    (output / source.name).write_text(text)


def bundle(spec, repo, output):
    final = Path(spec["run"])
    media = Path(spec["film"])
    package = Path(spec["package"])
    data = json.loads((final/"physics_validation.json").read_text())
    capture = json.loads((final/"capture_receipt.json").read_text())
    if data["status"] != "PASS":
        raise ValueError("Formal run failed its physics checks")
    output.mkdir()
    copy_file(media, output/"robot_patrol_real_scene_final.mp4")
    if spec.get("technical"):
        copy_file(Path(spec["technical"]),output/"robot_patrol_technical_demo.mp4")
    for key in ("capture_receipt.json","physics_validation.json","native_frames.jsonl"):
        copy_file(final/key,output/key)
    copy_file(Path(spec["video_receipt"]),output/"video_receipt.json")
    traj = final/capture["trajectory_file"]
    if digest(traj) != capture["trajectory_sha256"]:
        raise ValueError("Trajectory hash differs from recorded frames")
    copy_file(traj,output/"trajectory.csv")
    for name in ("experiment_report.md","scene_alignment_report.md","robot_asset_report.md","independent_review.md","reproduce.md"):
        portable_report(repo/"study/phase8"/name,output,repo)
    for name,path in spec["images"].items():
        with Image.open(path) as img:
            img.thumbnail((1600,900))
            img.convert("RGB").save(output/(name+".webp"), quality=89, method=4)
    write_zip(output/"scene_package.zip", ((p,p.relative_to(package)) for p in tree_files(package)))
    source_roots = ["scripts/phase6","scripts/phase7","scripts/phase8","study/phase6/2026-12-08/P0_robot_model/robot_description"]
    source_files = [p for root in source_roots for p in tree_files(repo/root)]
    source_files.append(repo/"study/phase8/delivery_spec.json")
    write_zip(output/"source.zip", ((p,p.relative_to(repo)) for p in source_files))
    archived_record_code(repo, final, output)
    evidence = []
    for group, location in spec["evidence"].items():
        path = Path(location)
        if not path.is_dir():
            raise FileNotFoundError(path)
        files = [p for p in tree_files(path) if p.suffix in {".json",".jsonl",".csv",".txt",".log",".sha256",".npz",".md",".ass",".webp",".jpg"}]
        evidence.extend((p,Path(group)/p.relative_to(path)) for p in files)
    write_zip(output/"evidence.zip",evidence)
    build(output)
    with (output/"artifacts.sha256").open("x") as f:
        for p in tree_files(output):
            if p.name != "artifacts.sha256":
                f.write(f"{digest(p)}  {p.relative_to(output)}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec",type=Path)
    parser.add_argument("new_output",type=Path)
    args = parser.parse_args()
    target = args.new_output.resolve()
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".delivery-") as temp:
        staged = Path(temp)/"bundle"
        bundle(json.loads(args.spec.read_text()),Path(__file__).resolve().parents[3],staged)
        staged.rename(target)
