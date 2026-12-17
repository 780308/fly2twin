"""Zip an accepted delivery and reopen it with the experiment volume hidden."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

from .runtime import REPO, environment, files, read, sha, write

BUNDLE = "Fly2Twin-Phase12"


def inspect(root):
    from pxr import Sdf, Usd, UsdGeom, UsdUtils
    from recon.io.ply import read_ply
    from scripts.phase10.film.media import decode
    from .check_model import check_splats, require, relative_file

    subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=root, check=True)
    manifest = read(root / "manifest.json")
    inventory = files(root)
    require(set(inventory) == set(manifest["products"]) | {"SHA256SUMS", "manifest.json"}
            and all(inventory[key] == row["sha256"] and (root/key).stat().st_size == row["bytes"]
                    for key, row in manifest["products"].items()), "Extracted inventory differs from the sealed manifest")
    entry = relative_file(root, manifest["scene"])
    usd = Usd.Stage.Open(str(entry))
    mesh = UsdGeom.Mesh.Get(usd, "/World/RealRoom/Surface")
    require(usd and mesh and UsdGeom.GetStageMetersPerUnit(usd) == 1 and
            UsdGeom.GetStageUpAxis(usd) == UsdGeom.Tokens.z, "Scene metric or mesh is missing")
    layers, textures, missing = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(entry)))
    paths = {Path(layer.realPath).resolve(strict=True) for layer in layers}
    paths.update(Path(p).resolve(strict=True) for p in textures)
    usd_ref = read(root / "evidence/scene_readback.json")
    relocated = {p.relative_to(entry.parent).as_posix(): sha(p) for p in paths}
    n_faces = len(mesh.GetFaceVertexCountsAttr().Get())
    require(not missing and relocated == usd_ref["dependencies"] and n_faces == usd_ref["triangles"],
            "USD composition differs after relocation")
    model = relative_file(root, manifest["model"])
    ref = read(model)
    ply = read_ply(relative_file(model.parent, ref["preferred_model"]["path"]))
    portable = relative_file(root, (model.parent / ref["checkpoint"]).resolve().relative_to(root))
    cfg, fields = check_splats(ply, portable)
    require(len(ply) == ref["gaussian_count"] and cfg["source_cameras_sha256"] == inventory["geometry/survey.npz"]
            and cfg["init_sha256"] == inventory["geometry/H2.npz"], "Moved H2 checkpoint does not match its camera or seed")
    witness = read(root / manifest["trace"])
    require(witness["model_sha256"] == inventory["model/export/gaussians.ply"] and
            all(inventory["evidence/witness/" + p] == h for p,h in witness["bundled_files_sha256"].items()),
            "Relocated source chain differs")
    ticks = [json.loads(s)["tick"] for s in
             (root / "evidence/C0_H2/native_frames.jsonl").read_text().splitlines()]
    ffmpeg, ffprobe = (Path(os.environ[k]) for k in ("TUM_FFMPEG", "TUM_FFPROBE"))
    movies = {p.name: decode(p, ffmpeg, ffprobe, ticks) for p in sorted((root / "media").glob("*.mp4"))}
    require({"main.mp4", "pair.mp4", "h2.mp4"} <= movies.keys(), "Missing a required film")
    print(json.dumps({"status": "PASS", "files": len(inventory), "manifest_sha256": inventory["manifest.json"],
                      "dependencies": relocated, "triangles": n_faces, "gaussians": len(ply), "fields": len(fields),
                      "media": movies, "witness_tick": witness["native_tick"]}))


def pack(run, archive, destination):
    start = monotonic()
    cfg = read(run / "run.json")["config"]
    source = run / "delivery"
    receipt = read(run / "state/delivery.json")
    if receipt["status"] != "complete" or receipt["files"] != files(source):
        raise ValueError("Delivery data is incomplete or changed. Verify the run first.")
    if destination.exists() or archive.exists() or archive.with_suffix(".json").exists():
        raise FileExistsError("Use fresh archive and extraction paths")
    if destination.is_relative_to(run) or archive.is_relative_to(run):
        raise ValueError("Choose paths outside the generating run")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive, "x", allowZip64=True) as bundle:
        for name in sorted(receipt["files"]):
            path = source / name
            kind = ZIP_STORED if path.suffix in (".mp4", ".png", ".webp", ".npz") else ZIP_DEFLATED
            bundle.write(path, f"{BUNDLE}/{name}", compress_type=kind, compresslevel=2)
    packed = monotonic()
    destination.mkdir(parents=True)
    with ZipFile(archive) as bundle:
        # Only extract the archive just created from our verified file inventory.
        bundle.extractall(destination)
    root = destination / BUNDLE
    if files(root) != receipt["files"]:
        raise ValueError("An extracted file differs from the delivery")
    unpacked = monotonic()
    with TemporaryDirectory(dir=destination.parent) as scratch:
        # The source, raw TUM, CAD, previous scenes and all original runs are hidden.
        work = Path(cfg["work"]).resolve()
        if not run.is_relative_to(work):
            raise ValueError("The isolated restore check requires the source run under the configured work volume")
        command = ["bwrap", "--die-with-parent", "--ro-bind", "/", "/", "--dev", "/dev",
                   "--proc", "/proc", "--tmpfs", str(work)]
        for path in (Path(cfg["cpu_python"]).parents[1], Path(cfg["usd"]), Path(cfg["metrics"]), root):
            if path.is_relative_to(work):
                command.extend(["--ro-bind", str(path), str(path)])
        command.extend(["--bind", scratch, scratch, "--chdir", str(REPO), "--", cfg["cpu_python"], "-B", "-m",
                        "scripts.phase12.portable", "inspect", str(root)])
        result = subprocess.check_output(command, cwd=REPO, text=True, env=environment(cfg, Path(scratch)))
    checked = json.loads(result.splitlines()[-1])
    result = {"archive": archive.name, "bytes": archive.stat().st_size, "sha256": sha(archive),
              "restore": str(root), "source_delivery_digest": receipt["product"], "original_volume_masked": True,
              "pack_s": round(packed-start, 3), "unpack_and_compare_s": round(unpacked-packed, 3),
              "reopen_s": round(monotonic()-unpacked, 3), **checked}
    write(archive.with_suffix(".json"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True, dest="action")
    compress = actions.add_parser("pack")
    for arg in ("run", "archive", "destination"):
        compress.add_argument(arg, type=Path)
    actions.add_parser("inspect").add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "pack":
        pack(args.run.resolve(strict=True), args.archive.resolve(), args.destination.resolve())
    else:
        inspect(args.root.resolve(strict=True))
