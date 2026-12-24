"""CPU-only RGB retrieval and optional gallery RGB-D PnP for Phase XIV."""

import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from .isolation import HERE, PHASE13, THREAD_ENV, checkpoint, run_worker

if __name__ == "__main__":
    os.environ.update(THREAD_ENV)
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])

import numpy as np
from PIL import Image

from scripts.phase12.runtime import now, read, revision, sha, write
from scripts.phase13.evaluation import R_DEGREES, T_METRES, rate
from .scoring import PRIMARY, SHUFFLE_SEED, THRESHOLDS_M, geometry, grouped, local_summary, pair, report_scores, rows_for, summary

SIZE = (480, 640)
OPAQUE_SEED = 918286
SCHEMA = "phase14.localize.v1"
DEPTH_STATUS = ("VALID_DEPTH", "MISSING_DEPTH", "EMPTY_DEPTH", "INVALID_DEPTH")


def digest(data):
    return sha256(data).hexdigest()


def package_versions():
    versions = {"python": sys.version.split()[0]}
    for package in ("numpy", "Pillow", "torch", "torchvision"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def load_images(folder):
    photos = folder / "rgb"
    if not photos.is_dir():
        raise ValueError(f"No RGB directory: {photos}")
    inventory, images = {}, {}
    for path in sorted(photos.glob("*.png")):
        frame_id = path.stem
        row = {"status": "INVALID"}
        inventory[frame_id] = row
        try:
            data = path.read_bytes()
            row["sha256"] = digest(data)
            with Image.open(io.BytesIO(data)) as image:
                if image.format != "PNG" or image.mode != "RGB" or image.size != SIZE[::-1]:
                    raise ValueError("Expected 640x480 RGB8 PNG")
                pixels = np.array(image)
        except (OSError, SyntaxError, ValueError) as exc:
            row["error"] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            continue
        if np.any(pixels):
            row["status"] = "PASS"
            images[frame_id] = pixels
        else:
            row["status"] = "EMPTY"
    return inventory, images


def load_poses(path):
    payload = path.read_bytes()
    table = json.loads(payload)
    if (table["height"], table["width"]) != SIZE:
        raise ValueError(f"Expected fixed 640x480 camera: {path}")
    K = np.asarray(table["K"], dtype=float)
    if (K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] == 0 or K[1, 1] == 0
            or not np.array_equal(K[2], [0, 0, 1]) or K[0, 1] != 0 or K[1, 0] != 0):
        raise ValueError(f"Expected calibrated zero-skew intrinsics: {path}")
    seen = set()
    frames = []
    for row in table["frames"]:
        key = row["id"]
        if (not isinstance(key, str) or not key or Path(key).name != key
                or key in {".", ".."} or key in seen):
            raise ValueError(f"Invalid or duplicate pose id {key!r}: {path}")
        seen.add(key)
        pose = np.asarray(row["c2w"], dtype=float)
        if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-8, rtol=0)):
            raise ValueError(f"Invalid optical camera pose {key}: {path}")
        rotation = pose[:3, :3]
        if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5, rtol=0)):
            raise ValueError(f"Non-rigid optical camera pose {key}: {path}")
        segment = row.get("segment")
        frames.append({"id": key, "c2w": pose.tolist(), "segment": str(segment) if segment is not None else None})
    return {"K": K.tolist(), "width": SIZE[1], "height": SIZE[0], "frames": frames}, digest(payload)


def fill_inventory(images, table):
    known = {frame["id"] for frame in table["frames"]}
    if images.keys() - known:
        raise ValueError(f"Images outside the locked pose table: {sorted(images.keys() - known)}")
    return {row["id"]: images.get(row["id"], {"status": "MISSING"}) for row in table["frames"]}


def stack(images, order):
    return np.stack([images[key] for key in order]) if order else np.empty((0, *SIZE, 3), dtype=np.uint8)


def ranking_worker(query, gallery, out, audit):
    rng = np.random.default_rng(OPAQUE_SEED)
    q_order = rng.permutation(sorted(query)).tolist()
    g_order = rng.permutation(sorted(gallery)).tolist()
    shape = len(q_order), len(g_order)
    with tempfile.TemporaryFile(dir=out) as source, tempfile.TemporaryFile(dir=out) as reply:
        np.save(source, stack(query, q_order), allow_pickle=False)
        np.save(source, stack(gallery, g_order), allow_pickle=False)
        run_worker("rank", out, source, reply, audit, weight=checkpoint())
        ranks, similarity, control = [np.load(reply, allow_pickle=False) for _ in range(3)]
        if reply.read(1):
            raise ValueError("Unexpected data after ranking")
    if (ranks.shape != shape or similarity.shape != shape or ranks.dtype.kind not in "iu"
            or not np.isfinite(similarity).all() or np.any(np.diff(similarity, axis=1) > 0)
            or not np.all(np.sort(ranks, axis=1) == np.arange(shape[1]))
            or control.shape != (2,) or control.dtype.kind not in "iu"
            or not 0 <= control[0] <= control[1] == shape[1]):
        raise ValueError("Malformed isolated rankings")
    sealed = out / "ranking_opaque.npz"
    np.savez_compressed(sealed, ranks=ranks, cosine=similarity, self_query=control)
    audit["ranking_sealed"] = {"time_utc": now(), "monotonic_ns": time.monotonic_ns(),
                               "sha256": sha(sealed), "query_slots": shape[0],
                               "gallery_slots": shape[1]}
    write(out / "audit.json", audit)
    return ranks, similarity, control, q_order, g_order


def unseal_ranking(ranks, similarity, q_order, g_order):
    return {key: [{"id": g_order[j], "cosine": float(v)} for j, v in zip(rr, ss, strict=True)]
            for key, rr, ss in zip(q_order, ranks, similarity, strict=True)}


def load_depth(path):
    data_hash = None
    try:
        data = path.read_bytes()
        data_hash = digest(data)
        z = np.load(io.BytesIO(data), allow_pickle=False)
        if (not isinstance(z, np.ndarray) or z.shape != SIZE or z.dtype != np.float32):
            raise ValueError("Expected 640x480 float32 optical-axis depth")
        status = 0 if np.any(np.isfinite(z) & (z > 0)) else 2
    except FileNotFoundError:
        status = 1
    except (OSError, ValueError, EOFError):
        status = 3
    return (z if status == 0 else np.zeros(SIZE, dtype=np.float32)), status, data_hash


def localize_pnp(gallery_dir, out, audit, query, gallery, poses, rankings, q_order, g_order, retrieval):
    from .pnp import CONFIG

    # Feed only the candidates actually searched and strip all camera/frame labels.
    limit = CONFIG["candidate_limit"]
    max_candidates = min(limit, len(g_order))
    top = {key: [item["id"] for item in rankings[key][:max_candidates]] for key in q_order}
    used = {key for ids in top.values() for key in ids}
    g_order = [key for key in g_order if key in used]
    gallery_poses = {row["id"]: row["c2w"] for row in poses["gallery"]["frames"]}
    by_slot = {key: i for i, key in enumerate(g_order)}
    depths, statuses, depth_digests = [], [], {}
    for key in g_order:
        z, status, value = load_depth(gallery_dir / "z" / f"{key}.npy")
        depths.append(z)
        statuses.append(status)
        depth_digests[key] = {"status": DEPTH_STATUS[status], "sha256": value}
    raw = {"opencv": None, "rows": [{"selected_rank": None, "attempts": []} for _ in q_order]}
    if q_order and g_order:
        with tempfile.TemporaryFile(dir=out) as source, tempfile.TemporaryFile(dir=out) as reply:
            arrays = (
                stack(query, q_order), stack(gallery, g_order), np.stack(depths),
                np.asarray([gallery_poses[key] for key in g_order]),
                np.asarray(poses["query"]["K"]), np.asarray(poses["gallery"]["K"]),
                np.asarray([[by_slot[key] for key in top[q]] for q in q_order], dtype=np.int64),
                np.asarray(statuses, dtype=np.uint8),
            )
            for array in arrays:
                np.save(source, array, allow_pickle=False)
            run_worker("pnp", out, source, reply, audit)
            raw = json.load(reply)
    else:
        audit["workers"]["pnp"] = {"status": "SKIPPED", "reason": "NO_RGB_QUERY_OR_CANDIDATE"}
    write(out / "pnp_opaque.json", raw)
    audit["pnp_sealed"] = {"time_utc": now(), "monotonic_ns": time.monotonic_ns(),
                           "sha256": sha(out / "pnp_opaque.json")}
    write(out / "audit.json", audit)
    rows = score_pnp(raw, q_order, g_order, poses["query"]["frames"], retrieval)
    return {"config": CONFIG, "opencv": raw["opencv"], "candidate_depth": depth_digests,
            "query_slots": q_order, "candidate_slots": g_order, "all": local_summary(rows),
            "matchable": local_summary([r for r in rows if r["matchable"]]),
            "by_segment": {key: local_summary(items) for key, items in grouped(rows).items()}, "rows": rows}


def score_pnp(raw, q_order, g_order, query_rows, retrieval):
    estimates = dict(zip(q_order, raw["rows"], strict=True))
    rows = []
    for camera, coarse in zip(query_rows, retrieval, strict=True):
        frame_id = camera["id"]
        result = estimates.get(frame_id, {"selected_rank": None, "attempts": []})
        if camera["id"] != coarse["id"]:
            raise ValueError("Mismatched query order in local pose scoring")
        scored = []
        for rank, (attempt, candidate) in enumerate(zip(result["attempts"], coarse["list5"], strict=True), 1):
            slot = attempt["candidate_slot"]
            if (not 0 <= slot < len(g_order) or attempt["coarse_rank"] != rank
                    or g_order[slot] != candidate["id"]):
                raise ValueError(f"Wrong local candidate for opaque query {frame_id}")
            row = {**attempt, "gallery_id": g_order[slot]}
            if attempt["status"] == "SOLVED":
                t, r, _ = geometry([camera], [{"c2w": attempt["estimate_c2w"]}])
                row.update(translation_m=float(t[0, 0]), rotation_deg=float(r[0, 0]),
                           hit=bool(t[0, 0] <= T_METRES and r[0, 0] <= R_DEGREES))
            scored.append(row)
        best = next((r for r in scored if r["coarse_rank"] == result["selected_rank"]), None)
        if result["selected_rank"] is not None and (not best or best["status"] != "SOLVED"):
            raise ValueError(f"Selected local estimate missing for {frame_id}")
        status = "SOLVED" if best else "NO_VERIFIED_POSE"
        if not scored:
            status = "NO_CANDIDATE" if frame_id in estimates else "QUERY_RGB_" + coarse["query_rgb_status"]
        rows.append({"id": frame_id, "segment": camera["segment"], "status": status,
                     "matchable": coarse["matchable"], "selected_rank": result["selected_rank"],
                     "selected_gallery_id": best["gallery_id"] if best else None,
                     "translation_m": best["translation_m"] if best else None,
                     "rotation_deg": best["rotation_deg"] if best else None,
                     "hit": best["hit"] if best else False, "attempts": scored})
    return rows


def evaluate(args):
    out = args.out.resolve()
    out.mkdir(parents=True)
    audit = {
        "schema": SCHEMA, "command": [sys.executable, "-B", "-m", "scripts.phase14.localize", *sys.argv[1:]],
        "revision": ({"head": os.environ["PHASE14_COMMIT"]} if "PHASE14_COMMIT" in os.environ else revision()), "pid": os.getpid(), "start_utc": now(), "cwd": str(Path.cwd()),
        "parent_package_versions": package_versions(),
        "inputs": {key: str(getattr(args, key).resolve())
                   for key in ("gallery", "query", "gallery_poses", "query_poses")},
        "code_sha256": {file.name: sha(file) for file in
                        (*HERE.glob("*.py"), PHASE13 / "evaluation.py", PHASE13 / "blind.py")},
        "workers": {}, "status": "RUNNING", "retrieval_status": "RUNNING",
        "pnp_status": "PENDING" if args.pnp else "NOT_REQUESTED",
    }
    write(out / "audit.json", audit)
    try:
        q_inventory, q_pixels = load_images(args.query)
        g_inventory, g_pixels = load_images(args.gallery)
        ranks, cosine, control, q_order, g_order = ranking_worker(q_pixels, g_pixels, out, audit)

        # This is the first read of either pose file.
        audit["pose_unseal_start_utc"] = now()
        audit["pose_unseal_start_monotonic_ns"] = time.monotonic_ns()
        write(out / "audit.json", audit)
        q_table, q_hash = load_poses(args.query_poses)
        g_table, g_hash = load_poses(args.gallery_poses)
        q_inventory = fill_inventory(q_inventory, q_table)
        g_inventory = fill_inventory(g_inventory, g_table)
        poses = {"query": q_table, "gallery": g_table}
        rankings = unseal_ranking(ranks, cosine, q_order, g_order)
        unseal = {"poses": poses, "pose_sha256": {"query": q_hash, "gallery": g_hash},
                  "slot_ids": {"query": q_order, "gallery": g_order},
                  "rgb_inventory": {"query": q_inventory, "gallery": g_inventory},
                  "rankings": rankings}
        write(out / "unseal.json", unseal)
        retrieval = report_scores(q_table["frames"], g_table["frames"], rankings, q_inventory, g_order)
        report = {
            "schema": SCHEMA, "source": str(out), "feature": (
                "Phase XIII AlexNet 7be5be79, antialiased bilinear 224, features and pool 6x6, L2 cosine"
            ),
            "primary_gate": {"translation_m": T_METRES, "rotation_deg": R_DEGREES},
            "translation_sensitivity_m": THRESHOLDS_M, "opaque_seed": OPAQUE_SEED,
            "self_query_seed": 227, "self_query": rate(*control.tolist()),
            "shuffled_labels_seed": SHUFFLE_SEED, "shuffled_label_scope": "full locked gallery",
            "gallery_rgb_status": dict(Counter(r["status"] for r in g_inventory.values())),
            "query_rgb_status": dict(Counter(r["status"] for r in q_inventory.values())),
            "query_pose_sha256": q_hash, "gallery_pose_sha256": g_hash,
            "by_threshold_m": retrieval,
        }
        write(out / "retrieval.json", report)
        audit["retrieval_status"] = "PASS"
        audit["outputs_sha256"] = {name: sha(out / name) for name in
                                   ("ranking_opaque.npz", "unseal.json", "retrieval.json")}
        write(out / "audit.json", audit)
        print(json.dumps({"out": str(out), "coarse": retrieval[PRIMARY]["all"]}, ensure_ascii=False), flush=True)
        if args.pnp:
            pnp_report = localize_pnp(args.gallery, out, audit, q_pixels, g_pixels, poses, rankings,
                                      q_order, g_order, retrieval[PRIMARY]["rows"])
            write(out / "pnp.json", pnp_report)
            audit["outputs_sha256"].update({name: sha(out / name) for name in ("pnp.json", "pnp_opaque.json")})
            audit["pnp_status"] = "PASS"
            print(json.dumps({"out": str(out), "pnp": pnp_report["all"]}, ensure_ascii=False), flush=True)
        audit["status"] = "PASS"
    except Exception as exc:
        if audit["retrieval_status"] == "PASS":
            audit.update(status="PARTIAL", pnp_status="FAIL")
        else:
            audit.update(status="FAIL", retrieval_status="FAIL")
        audit["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        audit["end_utc"] = now()
        write(out / "audit.json", audit)


def checked_run(folder):
    audit = read(folder / "audit.json")
    if audit["schema"] != SCHEMA:
        raise ValueError(f"Incompatible localization run: {folder}")
    tracked = audit.get("outputs_sha256", {})
    required = {"unseal.json", "retrieval.json"}
    if audit["status"] not in {"PASS", "PARTIAL"} or not required <= tracked.keys():
        raise ValueError(f"Localization run is incomplete: {folder}")
    for name, expected in tracked.items():
        if sha(folder / name) != expected:
            raise ValueError(f"Digest mismatch: {folder / name}")
    evidence = read(folder / "unseal.json")
    pnp = read(folder / "pnp.json") if "pnp.json" in tracked else None
    return evidence, pnp


def compare(args):
    left, left_pnp = checked_run(args.base)
    right, right_pnp = checked_run(args.treatment)
    poses = left["poses"]
    if poses != right["poses"]:
        raise ValueError("Paired localization requires identically ordered query and gallery poses")
    if left["rgb_inventory"]["query"] != right["rgb_inventory"]["query"]:
        raise ValueError("Paired localization requires identical fixed query RGB inventory")
    query, gallery = poses["query"]["frames"], poses["gallery"]["frames"]
    pairs = (left, right)
    galleries = [set(item["slot_ids"]["gallery"]) for item in pairs]
    common_gallery = galleries[0] & galleries[1]
    usable_query = set(left["slot_ids"]["query"]) & set(right["slot_ids"]["query"])
    distances = geometry(query, gallery)
    comparisons = {}
    for gate in THRESHOLDS_M:
        def selected_rows(evidence, ids):
            return rows_for(query, gallery, evidence["rankings"], evidence["rgb_inventory"]["query"],
                            ids, distances, gate)

        raw = [selected_rows(evidence, ids) for evidence, ids in zip(pairs, galleries, strict=True)]
        common = [selected_rows(evidence, common_gallery) for evidence in pairs]
        subsets = {
            "all": raw,
            "matchable": [[r for r in rows if r["matchable"]] for rows in raw],
            "common_gallery_all_queries": common,
            "common_available": [[r for r in rows if r["id"] in usable_query] for rows in common],
            "common_available_matchable": [[r for r in rows if r["id"] in usable_query and r["available_match"]]
                                           for rows in common],
        }
        comparisons[f"{gate:.2f}"] = {name: {
            "base": summary(a), "treatment": summary(b), "paired": pair(a, b),
            "by_segment": {segment: pair(subset, grouped(b)[segment]) for segment, subset in grouped(a).items()},
        } for name, (a, b) in subsets.items()}
        comparisons[f"{gate:.2f}"]["rows"] = [
            {"id": a["id"], "segment": a["segment"], "base": a, "treatment": b,
             "base_common": c, "treatment_common": d}
            for a, b, c, d in zip(*raw, *common, strict=True)
        ]
    pnp = None
    if left_pnp is not None and right_pnp is not None:
        a, b = left_pnp["rows"], right_pnp["rows"]
        pnp = {"paired": pair(a, b, ("hit",)),
               "by_segment": {segment: pair(subset, grouped(b)[segment], ("hit",))
                              for segment, subset in grouped(a).items()},
               "base": local_summary(a), "treatment": local_summary(b)}
    out = args.out.resolve()
    out.mkdir(parents=True)
    write(out / "comparison.json", {
        "schema": SCHEMA, "base": str(args.base.resolve()), "treatment": str(args.treatment.resolve()),
        "base_audit_sha256": sha(args.base / "audit.json"), "treatment_audit_sha256": sha(args.treatment / "audit.json"),
        "command": [sys.executable, "-B", "-m", "scripts.phase14.localize", *sys.argv[1:]],
        "common_gallery_ids": sorted(common_gallery), "common_query_ids": sorted(usable_query),
        "by_threshold_m": comparisons, "pnp": pnp,
    })
    print(json.dumps({"out": str(out), "paired": comparisons[PRIMARY]["all"]["paired"]}, ensure_ascii=False))


def main():
    if sys.argv[1:2] == ["compare"]:
        parser = argparse.ArgumentParser(description="Pair existing localization results on fixed camera tables")
        parser.add_argument("--base", type=Path, required=True)
        parser.add_argument("--treatment", type=Path, required=True)
        parser.add_argument("--out", type=Path, required=True)
        compare(parser.parse_args(sys.argv[2:]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for name in ("gallery", "query", "gallery-poses", "query-poses", "out"):
            parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--pnp", action="store_true")
        evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
