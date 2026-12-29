"""Prepare King's Hall or release only the RGB-D frames in the permitted camera list."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import re
import resource
import shutil
import subprocess
from time import perf_counter

import numpy as np
from PIL import Image

from scripts.phase12.runtime import read, sha, write
from scripts.phase13.onboard import K
from scripts.phase14.sensor.scene import metric_depth_png

from .room_geometry import SCENE, prepare, room_spec
from .room_sensor import ASSET, SHA256, SOURCE, THREADS, Room, sample_texture


EVAL_ROLES = ("gallery_low", "confirm_low", "confirm_high", "confirm")


def verify(path, digest):
    if path.is_symlink() or sha(path) != digest:
        raise ValueError(f"Frozen input differs: {path}")
    return path


def locked(root, name):
    folder = root / "lists"
    lock = read(folder / "lock.json")
    if lock["scene"] != SCENE or lock["glb_sha256"] != SHA256:
        raise ValueError("Wrong room lock")
    return verify(folder / name, lock["files"][name])


def permit(root, path, stage, name, design):
    record = read(path)
    commit = record.get("freeze_commit", "")
    if (record.get("stage") != stage or not re.fullmatch("[0-9a-f]{40}", commit)
            or record.get("room_lock_sha256") != sha(root / "lists" / "lock.json")
            or record.get("allowed", {}).get(name) != sha(design)):
        raise ValueError("Release requires the committed stage freeze, this room lock and the specific list digest")
    repo = Path(__file__).resolve().parents[2]
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], check=True, cwd=repo)
    # A valid ancestor alone does not prove a phase lock or a role grant.
    frozen_name = "study/phase15/evidence/locks/confirmation.json"
    try:
        payload = subprocess.check_output(["git", "show", commit + ":" + frozen_name],
                                          stderr=subprocess.PIPE, cwd=repo)
    except subprocess.CalledProcessError as exc:
        raise ValueError("The cited commit contains no confirmation lock") from exc
    if (repo / frozen_name).read_bytes() != payload:
        raise ValueError("The committed confirmation lock differs from the working copy")
    frozen = json.loads(payload)
    if (record["allowed"] != frozen["allowed"][stage]
            or frozen["room_lock_sha256"] != record["room_lock_sha256"]
            or frozen["pilot_sha256"] != sha(root / "pilot/manifest.json")):
        raise ValueError("The approved release and signed design disagree")
    for filename, digest in frozen["sources"].items():
        verify(repo / filename, digest)


def validate_frames(plan, frames):
    if (plan["scene"] != SCENE or plan["K"] != K.tolist() or (plan["width"], plan["height"]) != (640, 480)
            or plan["convention"] != "opencv_c2w" or plan["pixel_centres"] != "integer"):
        raise ValueError("Room camera identity changed")
    seen = set()
    for row in frames:
        key = row["id"]
        pose = np.asarray(row["c2w"], dtype=float)
        if (not re.fullmatch(r"(?:b\d{3}|g\d{3}|cal\d{3}|confirm[0-3]_\d{2})_h(?:018|140)", key)
                or key in seen or row["K"] != K.tolist() or (row["width"], row["height"]) != (640, 480)
                or row["height_m"] not in (.18, 1.4) or pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.array_equal(pose[3], [0., 0., 0., 1.]) or pose[2, 3] != row["height_m"]
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-10)
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-10)):
            raise ValueError(f"Invalid locked room camera {key}")
        seen.add(key)
    if not seen:
        raise ValueError("Empty room camera batch")


def brute_hit(vertices, edges1, edges2, origin, direction):
    """Independent double-precision Möller–Trumbore intersection on the source triangles."""
    cross = np.cross(direction, edges2)
    denom = np.einsum("ni,ni->n", edges1, cross)
    usable = np.abs(denom) > 1e-10
    denom, cross = denom[usable], cross[usable]
    tvec = origin - vertices[usable]
    u = np.einsum("ni,ni->n", tvec, cross) / denom
    inside = (u >= 0) & (u <= 1)
    q = np.cross(tvec[inside], edges1[usable][inside])
    v = (q @ direction) / denom[inside]
    z = np.einsum("ni,ni->n", edges2[usable][inside], q) / denom[inside]
    accepted = (v >= 0) & (u[inside] + v <= 1) & (z > 0)
    return float(z[accepted].min()) if accepted.any() else 0.


def calibration_checks(room, pending, frames):
    corners = room.vertices[room.faces].astype(np.float64)
    vertices = corners[:, 0]
    edges1, edges2 = corners[:, 1] - vertices, corners[:, 2] - vertices
    pixels = [(320, 240), (176, 146), (492, 289), (278, 417)]
    rows = []
    for row in frames:
        pose = np.asarray(row["c2w"])
        z = np.load(pending / row["z"], allow_pickle=False)
        with Image.open(pending / row["rgb"]) as file:
            image = np.asarray(file)
        with Image.open(pending / row["depth"]) as file:
            depth = np.asarray(file)
        if (image.shape != (480, 640, 3) or image.dtype != np.uint8 or not image.any()
                or not np.array_equal(depth, metric_depth_png(z)) or np.mean(z > 0) < .80):
            raise RuntimeError(f"Calibration coverage or image format failed: {row['id']}")
        for x, y in pixels:
            ray_camera = np.linalg.solve(K, [x, y, 1.])
            direction = pose[:3, :3] @ ray_camera
            ref = brute_hit(vertices, edges1, edges2, pose[:3, 3], direction)
            measured = float(z[y, x])
            if abs(ref - measured) > .001:
                raise RuntimeError(f"Independent first-hit check failed: {row['id']} pixel {(x, y)}")
            if ref:
                world = pose[:3, 3] + ref * direction
                camera = pose[:3, :3].T @ (world - pose[:3, 3])
                projection = K @ camera
                np.testing.assert_allclose(projection[:2] / projection[2], [x, y], atol=1e-8)
            rows.append(dict(id=row["id"], xy=[x, y], rendered_optical_z_m=measured,
                             brute_optical_z_m=ref, abs_error_m=abs(ref - measured)))
    height, width = room.texture.shape[:2]
    xy = np.array([(121, 4021), (630, 2731), (2029, 5103), (3402, 4441), (5882, 3300), (7702, 6402)])
    uv = (xy + .5) / (width, height)
    observed = sample_texture(room.texture, uv)
    np.testing.assert_array_equal(observed, room.texture[xy[:, 1], xy[:, 0]])
    reversed_uv = uv * [1, -1] + [0, 1]
    negative = float(abs(observed.astype(float) - sample_texture(room.texture, reversed_uv)).mean())
    if negative == 0 or not any(check["brute_optical_z_m"] > 0 for check in rows):
        raise RuntimeError("Calibration negative control was inconclusive")
    return dict(independent_method="double-precision Moller–Trumbore, windowless positive first hit, source triangles",
                max_abs_m=max(row["abs_error_m"] for row in rows), paired=len(rows), samples=rows,
                vertical_texture_flip_mean_abs_rgb8=negative, format="RGB8 + optical z metres",
                calibration_only=True)


def reference_frame(z, hashes, elapsed):
    valid = int(np.count_nonzero(np.isfinite(z) & (z > 0)))
    return dict(status="PASS" if valid else "EMPTY", valid=valid, reference_valid=valid,
                elapsed_s=elapsed, rgb_sha256=hashes["rgb"], z_sha256=hashes["z"])


def verify_preparation(root):
    """Read only the released calibration and scout images and all frozen list digests."""
    verify(root / "source" / ASSET, SHA256)
    lists = root / "lists"
    lock_path = lists / "lock.json"
    lock = read(lock_path)
    for name in lock["files"]:
        locked(root, name)
    build = read(lists / "build.json")
    rows = {row["id"]: row for row in build["frames"]}
    groups = read(lists / "groups.json")
    scouts = read(lists / "scouts.json")["scouts"]
    validate_frames(build, build["frames"])
    if len(rows) != 724 or len(scouts) != 72 or any(rows[key]["height_m"] != 1.4 for key in scouts):
        raise ValueError("Changed room build or scout budget")
    for group, count in (("H", 0), ("M36", 36), ("M90", 90)):
        frames = [rows[key] for key in groups[group]]
        if (len(frames) != 362 or len({row["site"] for row in frames}) != 362
                or sum(row["height_m"] == .18 for row in frames) != count
                or not set(scouts) <= set(groups[group])):
            raise ValueError(f"Room budget failed: {group}")
    products = {}
    for name, request, fields in (("calibration", read(lists / "calibration.json")["frames"], ("rgb", "depth", "z")),
                                  ("pilot", [rows[key] for key in scouts], ("rgb", "depth"))):
        directory = root / name
        manifest = directory / "manifest.json"
        record = read(manifest)
        if record["status"] != "PASS" or record["source_sha256"] != SHA256:
            raise ValueError(f"Wrong room sensor batch: {name}")
        images = []
        for frame, expected in zip(record["frames"], request, strict=True):
            if any(frame[k] != v for k, v in expected.items()):
                raise ValueError("Released camera differs from its frozen list")
            for field in fields:
                path = directory / frame[field]
                images.append(verify(path, frame["sha256"][field]))
            if name == "calibration":
                z = np.load(directory / frame["z"], allow_pickle=False)
                reference = reference_frame(z, frame["sha256"], frame["elapsed_s"])
                if reference["reference_valid"] != frame["valid"] or z.shape != (480, 640) or z.dtype != np.float32:
                    raise ValueError("Room quality denominator or format changed")
        if set(images) | {manifest} != {p for p in directory.rglob("*") if p.is_file()}:
            raise ValueError(f"Unexpected files in {name}")
        products[name] = dict(frames=len(request), files=len(images), sha256=sha(manifest))
    return dict(status="PASS", room_lock_sha256=sha(lock_path), products=products,
                root_entries=sorted(p.name for p in root.iterdir()))


def acquire(asset, root, output, plan, frames, role, inputs, pilot=None):
    validate_frames(plan, frames)
    output = output.resolve()
    root = root.resolve()
    if output == root or not output.is_relative_to(root) or output.exists():
        raise ValueError("Choose a new acquisition directory under this room preparation root")
    pending = output.with_name(output.name + ".pending")
    pending.mkdir(parents=True)
    t0 = perf_counter()
    dt = datetime.now(timezone.utc).isoformat()
    room = Room(asset, color=True)
    eval_mode = role in EVAL_ROLES
    full_depth = eval_mode or role == "calibration"
    folders = (["rgb", "z"] if eval_mode else ["rgb", "depth", "z"] if full_depth else ["rgb", "depth"])
    for name in folders:
        (pending / name).mkdir()
    records = []
    reused = 0
    for frame in frames:
        key = frame["id"]
        t1 = perf_counter()
        paths = {name: f"{name}/{key}{'.npy' if name == 'z' else '.png'}" for name in folders}
        row = frame | paths
        if pilot is not None and key in pilot:
            source = pilot[key]
            if any(source[k] != v for k, v in row.items()):
                raise ValueError(f"Pilot image has wrong calibration or path: {key}")
            for k, path in paths.items():
                shutil.copyfile(verify(root / "pilot" / path, source["sha256"][k]), pending / path)
            reused += 1
        else:
            rgb, z = room.render(K, np.asarray(frame["c2w"], dtype=np.float64))
            Image.fromarray(rgb).save(pending / paths["rgb"], compress_level=1)
            if "depth" in folders:
                Image.fromarray(metric_depth_png(z)).save(pending / paths["depth"], compress_level=1)
            if full_depth:
                np.save(pending / paths["z"], z, allow_pickle=False)
        hashes = {k: sha(pending / v) for k, v in paths.items()}
        row["sha256"] = hashes
        if full_depth:
            row.update(reference_frame(z, hashes, perf_counter() - t1))
        records.append(row)
    check = calibration_checks(room, pending, records) if role == "calibration" else None
    report = plan | dict(status="PASS", mode="rgbd", role=role, group=role, frames=records,
                         range_m=[.5, 6.], scale=5000, depth_scale=5000,
                         source=str(asset.resolve()), source_sha256=SHA256, source_url=SOURCE,
                         inputs={str(path.resolve()): sha(path) for path in inputs},
                         threads=THREADS, started_utc=dt, seconds=perf_counter() - t0,
                         peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                         reused_pilot=reused, renderer="Open3D/Embree opaque CPU nearest triangle",
                         appearance="embedded unlit base color; repeat; bilinear in linear light; RGB8 sRGB",
                         raw_z="first positive optical z in metres, 0 on miss", calibration=check)
    if role in EVAL_ROLES:
        report.update(asset="W", backend=report["renderer"], z_definition=report["raw_z"],
                      requests_sha256=sha(inputs[0]), total=len(records), errors=0,
                      empty=sum(row["status"] == "EMPTY" for row in records))
    write(pending / "manifest.json", report)
    pending.replace(output)
    print(f"{role}: {len(records)} frames ({reused} read-only pilot copies), {report['seconds']:.2f}s, {output}")


def run(args):
    root = args.root.resolve(strict=True)
    asset = root / "source" / ASSET
    if args.action == "prepare":
        print(prepare(asset, root)["budget"])
        return
    if args.action == "verify":
        print(json.dumps(verify_preparation(root)))
        return
    if args.action == "calibrate":
        poses = locked(root, "calibration.json")
        plan = read(poses)
        acquire(asset, root, root / "calibration", plan, plan["frames"], "calibration", [poses])
        return
    if args.action == "evaluate":
        poses = locked(root, args.role + ".json")
        permit(root, args.permit, "confirmation", args.role, poses)
        plan = read(poses)
        acquire(asset, root, args.out, plan, plan["frames"], args.role, [poses, args.permit])
        return

    poses = locked(root, "build.json")
    scout_list = locked(root, "scouts.json")
    build = read(poses)
    index = {row["id"]: row for row in build["frames"]}
    scout = read(scout_list)["scouts"]
    if len(scout) != 72 or len(set(scout)) != 72 or any(index[k]["height_m"] != 1.4 for k in scout):
        raise ValueError("Pilot list must expose exactly 72 distinct high cameras")
    if args.action == "scout":
        calibration = root / "calibration" / "manifest.json"
        checked = read(calibration)
        if checked["status"] != "PASS" or checked["source_sha256"] != SHA256 or not checked["calibration"]:
            raise ValueError("Independent calibration must pass before scouting")
        rows = [index[k] for k in scout]
        acquire(asset, root, root / "pilot", room_spec(rows), rows, "pilot", [poses, scout_list, calibration])
        return

    groups = args.groups or locked(root, "groups.json")
    permit(root, args.permit, "construction", args.group, groups)
    group = read(groups)[args.group]
    rows = [index[k] for k in group]
    scout_set = set(scout)
    if (len(rows) != 362 or len({row["site"] for row in rows}) != 362 or not scout_set <= set(group)
            or any(r["timestamp_s"] <= l["timestamp_s"] for l, r in zip(rows, rows[1:]))):
        raise ValueError("Construction budget, ordered one-height-per-site or common 72 scouts changed")
    low = sum(row["height_m"] == .18 for row in rows)
    expected = {"H": 0, "M90": 90}.get(args.group, 36)
    if low != expected:
        raise ValueError(f"Expected {expected} low views in {args.group}, got {low}")
    receipt = root / "pilot" / "manifest.json"
    pilot = read(receipt)
    if (pilot["role"] != "pilot" or pilot["status"] != "PASS" or pilot["source_sha256"] != SHA256
            or pilot["inputs"].get(str(scout_list.resolve())) != sha(scout_list)
            or [row["id"] for row in pilot["frames"]] != scout):
        raise ValueError("Wrong pilot batch")
    acquire(asset, root, args.out, room_spec(rows), rows, args.group, [poses, groups, receipt, args.permit],
            pilot={row["id"]: row for row in pilot["frames"]})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    commands = cli.add_subparsers(dest="action", required=True)
    for command in ("prepare", "calibrate", "scout", "verify"):
        commands.add_parser(command)
    construction = commands.add_parser("construct")
    construction.add_argument("--group", required=True)
    construction.add_argument("--groups", type=Path)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--role", choices=EVAL_ROLES, required=True)
    for command in (construction, evaluation):
        command.add_argument("--permit", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())


if __name__ == "__main__":
    main()
