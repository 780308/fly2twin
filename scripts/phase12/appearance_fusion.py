"""Bake C1 into the C0 tile interiors using only registered training cameras."""

from time import perf_counter

import numpy as np
import open3d as o3d

from recon.io.common import dump
from scripts.phase9.visual.input_data import digest
from scripts.phase10.display.layout import project, tile

from .appearance import read_rgb, write_rgb
from .appearance_sources import source_file

ATLAS_SIZE = 4096
MAX_SOURCES = 6
MEASURED_TOL_M = .065
HIT_TOL_M = .05
MIN_VIEW_COSINE = .12
HUBER_DELTA = .08
THREADS = 3
encoded = np.arange(256, dtype=np.float32) / 255
LINEAR = np.where(encoded <= .04045, encoded / 12.92, ((encoded + .055) / 1.055)**2.4)


def cast(scene, origin, directions, with_faces=False):
    origins = np.broadcast_to(origin, directions.shape)
    rays = np.concatenate((origins, directions), axis=-1).astype(np.float32, copy=False)
    result = scene.cast_rays(o3d.core.Tensor(rays), nthreads=THREADS)
    depth = result["t_hit"].numpy()
    if with_faces:
        return depth, result["primitive_ids"].numpy()
    return depth


def triangle_geometry(mesh):
    triangles = np.asarray(mesh.vertices, dtype=np.float32)[np.asarray(mesh.triangles)]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-12)
    return triangles.mean(axis=1), normal


def geometric_projection(points, normals, pose, K, measured):
    uv, depth = project(points, pose, K)
    inside = ((depth > 0) & (uv[:, 0] >= 0) & (uv[:, 0] <= 639)
              & (uv[:, 1] >= 0) & (uv[:, 1] <= 479))
    ids = np.flatnonzero(inside)
    nearest = np.rint(uv[ids]).astype(np.int32)
    observed = measured[nearest[:, 1], nearest[:, 0]]
    residual = np.abs(observed - depth[ids])
    view = pose[:3, 3] - points[ids]
    cosine = np.abs(np.einsum("ij,ij->i", view, normals[ids])) / np.linalg.norm(view, axis=1)
    good = (observed > 0) & (residual <= MEASURED_TOL_M) & (cosine >= MIN_VIEW_COSINE)
    confidence = np.maximum(.05, 1 - residual[good] / MEASURED_TOL_M)
    local_depth = depth[ids[good]]
    weight = cosine[good] / local_depth**2 * confidence
    return ids[good], uv[ids[good]], local_depth, weight, observed[good], cosine[good]


def coarse_candidates(scene, survey, frames, centers, normals):
    """Rank source slots by training-depth and first-hit agreement at each face centroid."""
    K = survey.K.astype(np.float32)
    poses = survey.rgb_poses[frames].astype(np.float32)
    scores = np.zeros((len(poses), len(centers)), dtype=np.float32)
    depths = []
    for slot, (frame, pose) in enumerate(zip(frames, poses)):
        registered, _ = survey.registered_depth(int(frame), 640, 480)
        depths.append(registered)
        ids, uv, depth, weight, _, _ = geometric_projection(centers, normals, pose, K, registered)
        nearest = np.rint(uv).astype(np.int32)
        hit = cast(scene, pose[:3, 3], survey.native_rays @ pose[:3, :3].T)
        visible = np.abs(hit[nearest[:, 1], nearest[:, 0]] - depth) <= HIT_TOL_M
        scores[slot, ids[visible]] = weight[visible]

    ranked = np.full((len(centers), MAX_SOURCES), -1, dtype=np.int8)
    for start in range(0, len(centers), 8192):
        columns = scores[:, start:start+8192]
        slots = np.argsort(-columns, axis=0, kind="stable")[:MAX_SOURCES]
        values = np.take_along_axis(columns, slots, axis=0)
        ranked[start:start+columns.shape[1]] = np.where(values > 0, slots, -1).T
    return poses, depths, ranked


def owned_texels(scene, slot, pose, K, labels):
    """Use exact optical subpixel rays at the centers of the original C0 slot."""
    left, top, width, height = tile(slot)
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    scale = 640 / width
    native_x = (xx.ravel() + .5) * scale - .5
    native_y = (yy.ravel() + .5) * scale - .5
    rays = np.column_stack(((native_x - K[0, 2]) / K[0, 0], (native_y - K[1, 2]) / K[1, 1],
                            np.ones(len(native_x), dtype=np.float32)))
    origin = pose[:3, 3]
    directions = rays @ pose[:3, :3].T
    depth, first_faces = cast(scene, origin, directions, with_faces=True)
    hits = np.flatnonzero(np.isfinite(depth) & (depth > 0))
    owned = hits[labels[first_faces[hits]] == slot]
    y, x = np.divmod(owned, width)
    xyz = origin + directions[owned] * depth[owned, None]
    return y + top, x + left, first_faces[owned], xyz, len(hits)


def qualifying_source(scene, points, normals, pose, K, measured):
    ids, uv, depth, weight, observed, cosine = geometric_projection(points, normals, pose, K, measured)
    origin = pose[:3, 3]
    hit = cast(scene, origin, (points[ids] - origin) / depth[:, None]) if len(ids) else depth
    good = np.abs(hit - depth) <= HIT_TOL_M
    return ids[good], uv[good], weight[good], depth[good], observed[good], hit[good], cosine[good]


def bilinear_linear(image, uv):
    x, y = np.floor(uv).astype(np.int32).T
    dx, dy = (uv - np.column_stack((x, y))).astype(np.float32).T
    x1, y1 = np.minimum(x + 1, 639), np.minimum(y + 1, 479)
    top = LINEAR[image[y, x]] * (1 - dx[:, None]) + LINEAR[image[y, x1]] * dx[:, None]
    bottom = LINEAR[image[y1, x]] * (1 - dx[:, None]) + LINEAR[image[y1, x1]] * dx[:, None]
    return top * (1 - dy[:, None]) + bottom * dy[:, None]


def robust_fusion(colors, weights):
    """Huber-reweight the geometry weights using each arm's linear-RGB median."""
    median = np.nanmedian(np.where(weights[..., None] > 0, colors, np.nan), axis=1)
    residual = np.sqrt(np.mean((colors - median[:, None])**2, axis=2))
    robust = np.minimum(1, HUBER_DELTA / np.maximum(residual, 1e-12))
    total = weights * robust
    fused = (colors * total[..., None]).sum(axis=1) / total.sum(axis=1, keepdims=True)
    encoded = np.where(fused <= .0031308, 12.92 * fused, 1.055 * fused**(1 / 2.4) - .055)
    return np.rint(255 * np.clip(encoded, 0, 1)).astype(np.uint8), total


def trace_texel(scene, x, y, face, point, source_slots, poses, K, depths, normals, images, records, atlases):
    contributions = []
    weights = []
    colors = {name: [] for name in images}
    for source in source_slots[source_slots >= 0]:
        _, uv, weight, depth, measured, first, cosine = qualifying_source(
            scene, point[None], normals[face, None], poses[source], K, depths[source])
        sample = {name: bilinear_linear(images[name][source], uv)[0].tolist() for name in images}
        contributions.append({
            "slot": int(source), "frame": records[source]["frame"], "source_xy_opencv": uv[0].tolist(),
            "projected_z_m": float(depth[0]), "registered_z_m": float(measured[0]),
            "tsdf_first_hit_z_m": float(first[0]), "incidence_cosine": float(cosine[0]),
            "geometric_weight": float(weight[0]), "linear_rgb": sample,
            "RGB": records[source]["RGB"], "H2": records[source]["H2"],
            "raw_inputs": records[source]["raw_inputs"],
        })
        weights.append(weight[0])
        for name in colors:
            colors[name].append(sample[name])
    resulting = {}
    for name, values in colors.items():
        rgb, robust_weights = robust_fusion(np.asarray(values, dtype=np.float32)[None], np.asarray(weights)[None])
        np.testing.assert_array_equal(rgb[0], atlases[name][y, x])
        resulting[name] = {"output_rgb8": rgb[0].tolist(), "weights_after_huber": robust_weights[0].tolist()}
    return {"atlas_xy": [int(x), int(y)], "face": int(face), "world_xyz_m": point.tolist(),
            "contributions": contributions, "results": resulting}


def fuse(run, output, survey, sources):
    start = perf_counter()
    path = survey.path / "registered_rgbd_tsdf.ply"
    mesh = o3d.io.read_triangle_mesh(str(path))
    faces = np.asarray(mesh.triangles)
    scene = o3d.t.geometry.RaycastingScene(nthreads=THREADS)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    with np.load(run / "layout/layout.npz", allow_pickle=False) as data:
        labels, frames = data["labels"], data["selected"]
        np.testing.assert_array_equal(data["faces"], faces)
    points, normals = triangle_geometry(mesh)
    poses, depths, ranked = coarse_candidates(scene, survey, frames, points, normals)
    np.savez_compressed(output / "face_candidates.npz", slots=ranked)
    K = survey.K.astype(np.float32)
    atlas = {name: read_rgb(run / "C0" / name / "appearance.png", ATLAS_SIZE, ATLAS_SIZE) for name in ("RGB", "H2")}
    images = {name: [read_rgb(source_file(run / "sources", name, frame)) for frame in frames] for name in atlas}
    ledger = output / "texel_sources"
    ledger.mkdir()
    report = []
    witness = None
    witness_priority = 0
    for slot in range(len(frames)):
        y, x, face, xyz, first_hits = owned_texels(scene, slot, poses[slot], K, labels)
        candidates = ranked[face]
        locations, ranks = np.nonzero(candidates >= 0)
        source_numbers = candidates[locations, ranks]
        order = np.argsort(source_numbers, kind="stable")
        boundaries = np.searchsorted(source_numbers[order], np.arange(len(frames) + 1))
        normal = normals[face]
        selected = np.full(candidates.shape, -1, dtype=np.int8)
        weights = np.zeros(candidates.shape, dtype=np.float32)
        samples = {name: np.zeros((*candidates.shape, 3), dtype=np.float32) for name in atlas}
        for source in np.flatnonzero(np.diff(boundaries)):
            group = order[boundaries[source]:boundaries[source+1]]
            center = locations[group]
            good, uv, weight, _, _, _, _ = qualifying_source(scene, xyz[center], normal[center], poses[source], K, depths[source])
            to = (center[good], ranks[group[good]])
            selected[to] = source
            weights[to] = weight
            for name in atlas:
                samples[name][to] = bilinear_linear(images[name][source], uv)

        count = (selected >= 0).sum(axis=1)
        qualified = count >= 2
        changed = {name: np.zeros(len(face), dtype=bool) for name in atlas}
        for name in atlas:
            new, _ = robust_fusion(samples[name][qualified], weights[qualified])
            index = y[qualified], x[qualified]
            changed[name][qualified] = np.any(atlas[name][index] != new, axis=1)
            atlas[name][index] = new
        file = ledger / f"{slot:03d}.npz"
        np.savez_compressed(file, atlas_flat=(y * ATLAS_SIZE + x).astype(np.uint32), face=face,
                            slots=selected, changed_rgb=changed["RGB"], changed_h2=changed["H2"])
        _, _, width, height = tile(slot)
        report.append({
            "slot": slot, "frame": int(frames[slot]), "interior_texels": width * height,
            "first_hit_texels": first_hits, "owned_texels": len(face), "provenance_sha256": digest(file),
            "accepted_source_histogram": np.bincount(count, minlength=MAX_SOURCES + 1).tolist(),
            "fallback_owned_texels": int((~qualified).sum()), "fused_texels": int(qualified.sum()),
            "changed_RGB": int(changed["RGB"].sum()), "changed_H2": int(changed["H2"].sum()),
        })
        witness_masks = (qualified, changed["RGB"] | changed["H2"], changed["RGB"] & changed["H2"])
        for priority in range(len(witness_masks), witness_priority, -1):
            options = np.flatnonzero(witness_masks[priority - 1])
            if options.size:
                index = options[len(options)//2]
                witness = trace_texel(scene, x[index], y[index], face[index], xyz[index], selected[index],
                                      poses, K, depths, normals, images, sources["records"], atlas)
                witness_priority = priority
                break
        if (slot + 1) % 20 == 0:
            print(f"Fused C1 tile interiors {slot + 1}/102", flush=True)
    paths = {name: output / f"{name}_atlas.png" for name in atlas}
    for name, file in paths.items():
        write_rgb(file, atlas[name])
    counters = ("interior_texels", "first_hit_texels", "owned_texels", "fallback_owned_texels", "fused_texels",
                "changed_RGB", "changed_H2")
    dump(output / "fusion.json", {
        "max_sources": MAX_SOURCES, "registered_depth_tolerance_m": MEASURED_TOL_M,
        "first_hit_tolerance_m": HIT_TOL_M, "minimum_cosine": MIN_VIEW_COSINE, "huber_delta_linear_rgb_rms": HUBER_DELTA,
        "rank": "centroid cosine / optical z² × max(.05, 1 − registered-z residual / .065m); ties by source slot",
        "registered_depth_sampling": "nearest pixel of the raw depth registered to the RGB timestamp",
        "first_hit": "exact optical subpixel ray into the new TSDF, in the owning tile and each candidate camera",
        "color": "bilinear in linear RGB; componentwise median; Huber weights from RMS residual, then weighted mean",
        "fallback": "copy C0 where fewer than two sources qualify; preserve every gutter, unassigned face and unused texel",
        "face_candidates_sha256": digest(output / "face_candidates.npz"),
        "atlas_sha256": {name: digest(file) for name, file in paths.items()},
        "totals": {key: sum(row[key] for row in report) for key in counters},
        "slots": report, "witness": witness, "seconds": perf_counter() - start,
    })
    return paths
