"""Check scene and atlas support after sealed selection and image release."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from scripts.phase12.runtime import now, read, sha, write
from scripts.phase15.select import VALID_ID
from scripts.phase15.select_features import FEATURE_SETTINGS, image_points
from scripts.phase15.select_worker import save_table


PREDICTIONS = ("outside", "unknown", "occluded", "visible")


def sealed_receipt(selection, group, raw, model):
    seal = read(selection / "seal.json")
    if seal["mode"] != "formal" or not seal["absent"]["same_products"] or not seal["perturbed"]["same_products"]:
        raise ValueError("Selection is not sealed")
    paths = [selection / "groups.json", selection / "predictions.npz"]
    for path in paths:
        if sha(path) != seal["products_sha256"][path.name]:
            raise ValueError(f"Selection artifact changed: {path}")
    expected = read(paths[0])[group]
    raw_path = raw / "manifest.json"
    bundle = read(raw_path)
    if bundle["group"] != group or [row["id"] for row in bundle["frames"]] != expected or len(expected) != 362:
        raise ValueError("The released build inputs do not match the sealed ordered group")
    audit = read(model / "audit.json")
    if audit["input_sha256"] != sha(raw_path):
        raise ValueError("The model was not built from the sealed input group")
    return paths[1], bundle


def model_geometry(model):
    import open3d as o3d

    mesh_path = model / "survey/registered_rgbd_tsdf.ply"
    layout_path = model / "layout/layout.npz"
    doc = read(model / "layout/layout.json")
    if sha(mesh_path) != doc["mesh_sha256"] or sha(layout_path) != doc["layout_sha256"]:
        raise ValueError("Mesh and atlas layout do not share the expected digests")
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    with np.load(layout_path, allow_pickle=False) as layout:
        np.testing.assert_array_equal(layout["faces"], np.asarray(mesh.triangles))
        labels, frames = layout["labels"].copy(), layout["selected"].copy()
    if len(set(frames)) != len(frames) or (labels < -1).any() or (labels >= len(frames)).any():
        raise ValueError("Invalid source layout")
    if frames.tolist() != [row["frame"] for row in doc["selected"]]:
        raise ValueError("The source roster and physical face assignment disagree")
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene, labels, frames, doc


def observations(raw, row, first_hit, width, height, access):
    key = row["id"]
    if not VALID_ID.fullmatch(key) or row["depth"] != f"depth/{key}.png":
        raise ValueError("Invalid sealed low-view ID or depth path")
    path = raw / row["depth"]
    digest = sha(path)
    if digest != row["sha256"]["depth"]:
        raise ValueError(f"Acquired image differs from sealed build input {key}")
    measured = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    access[str(path)] = digest
    if measured is None or measured.dtype != np.uint16 or measured.shape != (height, width):
        raise ValueError(f"Invalid acquired range depth file {key}")
    if first_hit is None:
        return measured / 5000., None
    path = first_hit / f"{key}.npy"
    z = np.load(path, allow_pickle=False)
    if z.shape != measured.shape or not np.isfinite(z).all() or (z < 0).any():
        raise ValueError(f"Invalid acquired first-hit file {key}")
    keep = (z >= .5) & (z <= 6.)
    if not np.array_equal(measured > 0, keep) or not np.allclose(measured[keep] / 5000., z[keep], atol=.000101, rtol=0.):
        raise ValueError(f"First-hit depth does not reproduce acquired range file {key}")
    access[str(path)] = sha(path)
    return measured / 5000., z


def depth_class(first, expected, tolerance):
    if first <= 0.:
        return "unobserved"
    if first < .5:
        return "occluded_below_range"
    if first > 6.:
        return "hit_beyond_range"
    if first < expected - tolerance:
        return "occluded_in_range"
    if first > expected + tolerance:
        return "surface_behind_prediction"
    return "supported"


def verify(selection, group, raw, model, out, first_hit=None):
    import open3d as o3d

    start = perf_counter()
    cv2.setNumThreads(1)
    prediction_path, bundle = sealed_receipt(selection, group, raw, model)
    scene, face_labels, source_ordinals, layout = model_geometry(model)
    with np.load(prediction_path, allow_pickle=False) as prediction:
        sites = {key: i for i, key in enumerate(prediction["candidate_ids"])}
        points = prediction["feature_xyz_m"].copy()
        visibility = prediction["visibility"].copy()
        bins = prediction["task_cell"].copy()
    frames = bundle["frames"]
    if any(i < 0 or i >= len(frames) for i in source_ordinals):
        raise ValueError("Atlas points to a frame outside the released group")
    k = np.asarray(bundle["K"])
    tolerance = FEATURE_SETTINGS["visibility_tolerance_m"]
    sources = {int(i): frames[i]["id"] for i in source_ordinals}
    access = {}
    rows, frame_rows = [], []
    for ordinal, frame in enumerate(frames):
        if frame["height_m"] != .18:
            continue
        i = sites[frame["id"]]
        xyz_ids = np.flatnonzero(visibility[i] > 0)
        measured, first = observations(raw, frame, first_hit, bundle["width"], bundle["height"], access)
        pose = np.asarray(frame["c2w"])
        uv, expected = image_points(points[xyz_ids], pose, k)
        px, py = np.rint(uv).astype(int).T
        directions = (points[xyz_ids] - pose[:3, 3]) / expected[:, None]
        cast = np.concatenate((np.broadcast_to(pose[:3, 3], directions.shape), directions), axis=1)
        if len(xyz_ids):
            result = scene.cast_rays(o3d.core.Tensor(cast.astype("float32")), nthreads=2)
            mesh_z = result["t_hit"].numpy()
            faces = result["primitive_ids"].numpy()
        else:
            mesh_z, faces = [], []
        rows_here = []
        for j, (point, u, v, depth, face) in enumerate(zip(xyz_ids, px, py, mesh_z, faces, strict=True)):
            raw_z = float(measured[v, u])
            source_z = float(first[v, u]) if first is not None else raw_z
            truth = depth_class(source_z, expected[j], tolerance)
            mesh_hit = bool(np.isfinite(depth))
            on_surface = bool(mesh_hit and abs(float(depth) - expected[j]) <= tolerance)
            slot = int(face_labels[face]) if on_surface else -1
            owner = int(source_ordinals[slot]) if slot >= 0 else None
            rows_here.append({
                "group": group, "id": frame["id"], "point": int(point),
                "predicted": PREDICTIONS[visibility[i, point]], "task_cell": int(bins[i, point]),
                "u": float(uv[j, 0]), "v": float(uv[j, 1]), "predicted_z_m": float(expected[j]),
                "range_depth_m": raw_z, "first_hit_m": source_z if first is not None else None,
                "observed_range_support": bool(raw_z > 0 and abs(raw_z - expected[j]) <= tolerance),
                "truth_depth_class": truth, "mesh_hit_z_m": float(depth) if mesh_hit else None,
                "mesh_face": int(face) if mesh_hit else None, "landmark_mesh_supported": on_surface,
                "image_in_atlas_roster": ordinal in sources, "matched_face_source": sources.get(owner),
                "face_atlas_slot": slot if slot >= 0 else None,
                "face_source_height_m": frames[owner]["height_m"] if owner is not None else None,
                "face_use_this_image": owner == ordinal,
            })
        rows.extend(rows_here)
        frame_rows.append({
            "group": group, "id": frame["id"], "range_depth_pixels": int(np.count_nonzero(measured)),
            "near_blind_pixels": int(np.count_nonzero((first > 0) & (first < .5))) if first is not None else None,
            "in_atlas_roster": ordinal in sources,
            "atlas_faces": int(np.count_nonzero(face_labels == list(source_ordinals).index(ordinal)))
            if ordinal in sources else 0,
            "predicted_visible": sum(r["predicted"] == "visible" for r in rows_here),
            "visible_supported": sum(r["predicted"] == "visible" and r["truth_depth_class"] == "supported" for r in rows_here),
            "visible_this_face_source": sum(r["predicted"] == "visible" and r["face_use_this_image"] for r in rows_here),
        })
    if len(frame_rows) != 36:
        raise ValueError("The sealed group must provide exactly 36 selected low observations")
    out.mkdir(parents=True)
    save_table(out / "point_observations.csv", rows)
    save_table(out / "low_frames.csv", frame_rows)
    table = {}
    for predicted in PREDICTIONS[1:]:
        subset = [r for r in rows if r["predicted"] == predicted]
        table[predicted] = {
            "projections": len(subset), "truth_depth": Counter(r["truth_depth_class"] for r in subset),
            "mesh_support": sum(r["landmark_mesh_supported"] for r in subset),
            "this_frame_rostered": sum(r["image_in_atlas_roster"] for r in subset),
            "this_frame_assigned_to_face": sum(r["face_use_this_image"] for r in subset),
            "other_frame_assigned_to_face": sum(r["face_atlas_slot"] is not None and not r["face_use_this_image"] for r in subset),
            "assigned_face_but_landmark_truth_unsupported": sum(r["face_atlas_slot"] is not None
                and r["truth_depth_class"] != "supported" for r in subset),
        }
    write(out / "summary.json", {
        "utc": now(), "group": group, "first_hit_supplied": first_hit is not None,
        "pixel_rule": "nearest integer pixel, optical z",
        "tolerance_m": tolerance, "low_frames": len(frame_rows),
        "predictor_seal_sha256": sha(selection / "seal.json"),
        "raw_manifest_sha256": sha(raw / "manifest.json"),
        "mesh_sha256": layout["mesh_sha256"], "layout_sha256": layout["layout_sha256"],
        "texture_source_rule": "closest TSDF ray face with axial z within tolerance, independent of roster membership",
        "depth_files_opened": access, "by_prediction": table, "elapsed_s": perf_counter() - start,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("selection", "group", "raw", "model", "out"):
        parser.add_argument(arg, type=str if arg == "group" else Path)
    parser.add_argument("--first-hit", type=Path)
    verify(**vars(parser.parse_args()))
