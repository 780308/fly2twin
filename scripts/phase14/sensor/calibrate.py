"""Recompute the calibration from published captures, original OBJ, and dedicated paired fixtures."""

import argparse
from pathlib import Path

from .__main__ import load_requests, sha, write

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from .scene import CAMERA_NEAR, Scene, metric_depth_png, pixel_rays, tensor


def analytic_hits(triangles, origin, directions):
    """Direct float64 Möller–Trumbore over all triangles, independent of Embree."""
    first, second, third = triangles.transpose(1, 0, 2)
    edge1, edge2 = second - first, third - first
    offset = origin - first
    q = np.cross(offset, edge1)
    results = np.zeros(len(directions), dtype=np.float64)
    for index, direction in enumerate(directions):
        p = np.cross(direction, edge2)
        det = np.einsum("ij,ij->i", edge1, p)
        active = np.flatnonzero(np.abs(det) > 1e-12)
        if not len(active):
            continue
        u = np.einsum("ij,ij->i", offset[active], p[active]) / det[active]
        v_numerator = np.einsum("ij,j->i", q[active], direction)
        v = v_numerator / det[active]
        z = np.einsum("ij,ij->i", q[active], edge2[active]) / det[active]
        intersects = (u >= -1e-10) & (v >= -1e-10) & (u + v <= 1 + 1e-10) & (z > 1e-10)
        if intersects.any():
            results[index] = float(z[intersects].min())
    return results


def comparisons(fast, other):
    pair = (fast > 0) & (other > 0)
    error = np.abs(fast[pair] - other[pair])
    return {
        "rays": int(fast.size), "matched_hits": int(pair.sum()),
        "matched_misses": int(((fast == 0) & (other == 0)).sum()),
        "mismatched_hit_state": int(((fast == 0) != (other == 0)).sum()),
        "abs_z_error_p50_m": float(np.median(error)) if error.size else None,
        "abs_z_error_max_m": float(error.max()) if error.size else None,
        "abs_z_gt_0_001_m": int((error > .001).sum()),
    }


def sample_geometry(scene, obj_triangles, k, pose, z):
    height, width = z.shape
    pixels = np.array([
        [0, 0], [width // 2, 0], [width - 1, 0], [0, height // 2],
        [width // 2 - 1, height // 2 - 1], [width // 2, height // 2],
        [width - 1, height // 2], [0, height - 1], [width // 2, height - 1],
        [width - 1, height - 1],
        *[(i * width // 5, j * height // 4) for i in range(1, 5) for j in range(1, 4)],
    ])
    camera_rays = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(k).T
    world_directions = camera_rays @ pose[:3, :3].T
    official = analytic_hits(scene.corners, pose[:3, 3], world_directions)
    obj = analytic_hits(obj_triangles, pose[:3, 3], world_directions)
    rendered = z[pixels[:, 1], pixels[:, 0]]
    official_comparison = comparisons(rendered, official)
    obj_comparison = comparisons(rendered, obj)
    if (official_comparison["mismatched_hit_state"] or official_comparison["abs_z_error_max_m"] is None
            or official_comparison["abs_z_error_max_m"] > 4e-5):
        raise ValueError(f"Embree vs analytic first-hit discrepancy: {official_comparison}")
    return {
        "pov_mesh_float64": official_comparison, "independent_obj_float64": obj_comparison,
        "witnesses": [
            {"pixel_uv": pixel.tolist(), "embree_z_m": float(a), "pov_brute_z_m": float(b), "obj_brute_z_m": float(c)}
            for pixel, a, b, c in zip(pixels, rendered, official, obj, strict=True)
        ],
    }


def source_metrics(scene, raw, frame, k, pose, rgb, z, input_globals):
    published = frame["source"]
    source_depth = raw / published["depth"]
    source_color = raw / published["rgb"]
    with Image.open(source_depth) as img:
        measured = np.asarray(img, dtype=float) / 5000
    with Image.open(source_color) as img:
        source_rgb = np.asarray(img.convert("RGB"), dtype=float) / 255
    height, width = z.shape
    px = np.linspace(8, width - 9, 32, dtype=int)
    py = np.linspace(8, height - 9, 24, dtype=int)
    v, u = np.meshgrid(py, px, indexing="ij")
    observed, estimate = measured[v, u], z[v, u]
    valid = observed > 0
    paired = valid & (estimate > 0)
    p50, p90 = np.quantile(abs(observed[paired] - estimate[paired]), [.5, .9])
    coverage = paired.sum() / valid.sum()
    if coverage < .8 or p50 > .04 or p90 > .15:
        raise ValueError(f"Failed Phase XIII published calibration: {frame['id']}")
    raw_pose_index = int(published["raw_index"])
    raw_pose = input_globals[raw_pose_index - 1]
    recovered_pov_basis = scene.world[:3, :3].T @ pose[:3, :3] @ np.diag([1., -1., 1.])
    proper_pov_rotation = Rotation.from_matrix(raw_pose[:, :3]).as_matrix()
    rotation_max = np.abs(recovered_pov_basis - proper_pov_rotation).max()
    translation_max_m = np.abs(scene.world[:3, :3] @ raw_pose[:, 3] + scene.world[:3, 3] - pose[:3, 3]).max()
    positive_camera = np.stack((u, v, np.ones_like(u)), axis=-1) @ np.linalg.inv(k).T
    negative = k.copy()
    negative[1, 1] *= -1
    negative_camera = np.stack((u, v, np.ones_like(u)), axis=-1) @ np.linalg.inv(negative).T
    negative_world = negative_camera @ proper_pov_rotation.T @ scene.world[:3, :3].T
    positive_world = positive_camera @ pose[:3, :3].T
    max_ray_delta = np.abs(negative_world - positive_world).max()
    source_timestamp = float(published["depth_s"])
    time_residual = max(abs(source_timestamp - raw_pose_index / 30), abs(source_timestamp - float(published["rgb_s"])))
    if rotation_max > 1e-10 or translation_max_m > 1e-10 or max_ray_delta > 1e-10 or time_residual > 1e-12:
        raise ValueError(f"Independent published pose/time or negative fy check failed: {frame['id']}")
    radial_z = estimate[paired] * np.linalg.norm(positive_camera[paired], axis=-1)
    range_p50 = np.median(abs(observed[paired] - radial_z))
    matched_pixel = (measured > 0) & (z > 0) & (np.abs(measured - z) <= .05)
    reversed_rgb, reversed_z, _ = scene.render(pixel_rays(k, width, height), pose, reverse_v=True)
    np.testing.assert_array_equal(z, reversed_z)

    def rgb_metrics(candidate):
        a, b = source_rgb[matched_pixel], candidate[matched_pixel].astype(float) / 255
        return {"rgb_rmse_0_1": float(np.sqrt(np.mean((a - b) ** 2))),
                "mean_rgb_intensity_correlation": float(np.corrcoef(a.mean(1), b.mean(1))[0, 1])}

    native_uv, flipped = rgb_metrics(rgb), rgb_metrics(reversed_rgb)
    if native_uv["rgb_rmse_0_1"] >= flipped["rgb_rmse_0_1"]:
        raise ValueError(f"Native UV didn't beat the upside-down UV diagnostic: {frame['id']}")
    return {
        "published_id": raw_pose_index, "published_timestamp_s": source_timestamp,
        "published_depth_sha256": sha(source_depth), "published_rgb_sha256": sha(source_color),
        "grid_samples": int(valid.size), "valid_published": int(valid.sum()),
        "paired": int(paired.sum()), "coverage": float(coverage),
        "abs_z_p50_m": float(p50), "abs_z_p90_m": float(p90),
        "range_instead_of_optical_z_abs_p50_m": float(range_p50),
        "raw_pose_rotation_max_delta": float(rotation_max), "raw_pose_translation_max_delta_m": float(translation_max_m),
        "negative_vs_positive_fy_world_ray_max_abs_delta": float(max_ray_delta),
        "rgb_depth_pose_time_max_delta_s": time_residual, "aligned_rgb_pixels": int(matched_pixel.sum()),
        "native_uv": native_uv, "reverse_v": flipped,
    }


def floor_controls(scene, original, floor):
    """Check a known OBJ point and a pose whose continuous near frustum cuts the floor."""
    point = original[floor["anchor_triangle"]].mean(axis=0)
    fixed_z = .25
    origin = point + np.array([0, 0, fixed_z])
    direction = np.array([0., 0., -1.])
    official_z = scene.cast.cast_rays(tensor([np.r_[origin, direction]]), nthreads=4)["t_hit"].numpy()[0]
    brute_z = analytic_hits(original, origin, np.array([direction]))[0]
    if max(abs(fixed_z - official_z), abs(fixed_z - brute_z)) >= 2e-6:
        raise ValueError("Known OBJ floor point disagrees with official first hit")
    rotation = np.diag([1., -1., -1.])
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[:, :3, :3] = rotation
    poses[0, :3, 3] = origin
    poses[1, :3, 3] = point + np.array([0, 0, .025])
    k = np.array([[420., 0., 319.5], [0., 420., 239.5], [0., 0., 1.]])
    visible, near_blocked = scene.inspect(k, 640, 480, poses)
    if (visible["status"] != "PASS" or near_blocked["status"] != "REJECT"
            or near_blocked["near_frustum_intersections"] < 1):
        raise ValueError("Continuous near-frustum controls were not distinguished")
    return {
        "known_obj_floor_point_m": point.tolist(), "projected_principal_point_uv": [319.5, 239.5],
        "analytic_offset_m": fixed_z, "official_first_hit_m": float(official_z),
        "obj_first_hit_m": float(brute_z), "unclipped_control": visible, "clipped_control": near_blocked,
    }


def inspect_batch(scene, original, raw, batch, spec_path, published, input_globals):
    spec, width, height, k, poses = load_requests(spec_path)
    geometry = scene.inspect(k, width, height, poses)
    rows = []
    panels = []
    for frame, pose, check in zip(spec["frames"], poses, geometry, strict=True):
        identifier = frame["id"]
        path = batch / "rgb" / f"{identifier}.png"
        z = np.load(batch / "z" / f"{identifier}.npy", allow_pickle=False)
        with Image.open(path) as img:
            rgb = np.asarray(img.convert("RGB"))
        with Image.open(batch / "depth" / f"{identifier}.png") as img:
            depth = np.asarray(img)
        np.testing.assert_array_equal(depth, metric_depth_png(z))
        np.testing.assert_equal(z.dtype, np.dtype("float32"))
        assert z.shape == (height, width)
        assert rgb.shape == (height, width, 3)
        check |= sample_geometry(scene, original, k, pose, z)
        if check["status"] != "PASS":
            raise ValueError(f"Camera failed geometric clearance: {identifier}")
        if published:
            check |= source_metrics(scene, raw, frame, k, pose, rgb, z, input_globals)
        paired = depth > 0
        check.update({
            "id": identifier, "world_center_m": pose[:3, 3].tolist(), "reference_valid": int((z > 0).sum()),
            "build_valid": int(paired.sum()), "z_under_0_5_m": int(((z > 0) & (z < .5)).sum()),
            "z_over_6_m": int((z > 6).sum()), "depth_quantization_max_m": float(abs(depth[paired] / 5000 - z[paired]).max()),
        })
        depth_display = np.where(z > 0, 255 * (1 - np.clip(z / 6, 0, 1)), 0).astype(np.uint8)
        panels.append((identifier, Image.fromarray(rgb), Image.fromarray(depth_display)))
        rows.append(check)
    return rows, panels


def contact_sheet(panels, output):
    width, height, label = 320, 240, 28
    sheet = Image.new("RGB", (width * 3, (height + label) * 4), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (frame, rgb, depth) in enumerate(panels):
        x, y = index // 2 * width, index % 2 * 2 * (height + label)
        draw.text((x + 6, y + 6), f"{frame} / RGB", fill="black")
        sheet.paste(rgb.resize((width, height)), (x, y + label))
        draw.text((x + 6, y + height + label + 6), "Optical depth z (6 m display range)", fill="black")
        sheet.paste(depth.resize((width, height)), (x, y + height + 2 * label))
    sheet.save(output, quality=90)


def main():
    from scripts.phase13.physical.reference import read_reference, support_reference

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--materials", type=Path, required=True)
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--obj-basis", type=Path, required=True)
    p.add_argument("--published-raw", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    scene = Scene(args.scene.resolve(strict=True), args.materials, args.world, threads=4)
    obj_vertices, obj_faces, basis = read_reference(args.scene / "living-room.obj", args.world, args.obj_basis)
    original = obj_vertices[obj_faces]
    np.testing.assert_allclose(scene.identity["world_from_obj"], basis["world_from_obj"], atol=1e-10, rtol=0)
    _, floor = support_reference(original)
    known_point_controls = floor_controls(scene, original, floor)
    globals_from_publication = np.loadtxt(args.published_raw / "livingRoom0n.gt.sim").reshape(-1, 3, 4)
    run = args.calibration
    published, _ = inspect_batch(scene, original, args.published_raw, run / "published",
                                 run / "published.json", True, globals_from_publication)
    paired, panels = inspect_batch(scene, original, args.published_raw, run / "pair",
                                  run / "paired_fixture.json", False, globals_from_publication)
    args.out.mkdir(parents=True, exist_ok=False)
    contact_sheet(panels, args.out / "high_low_calibration.jpg")
    report = {
        "status": "PASS", "usage": "calibration only",
        "published": published, "high_low": paired, "known_point_controls": known_point_controls,
        "reference": {"official_sha256": scene.identity["geometry_sha256"], "obj_sha256": basis["obj_sha256"],
                      "world_from_obj": basis["world_from_obj"], "independent_obj_floor": floor},
        "thresholds": {"min_published_coverage": .8, "max_published_z_p50_m": .04, "max_published_z_p90_m": .15,
                       "max_independent_pov_z_delta_m": 4e-5, "near_frustum_max_optical_z_m": CAMERA_NEAR},
        "inputs": {name: sha(run / name) for name in ("published.json", "paired_fixture.json",
                   "published/manifest.json", "pair/manifest.json", "camera_check/manifest.json")},
        "fixture_image_sha256": sha(args.out / "high_low_calibration.jpg"),
    }
    write(args.out / "calibration.json", report)
    print(f"PASS {len(published)} published and {len(paired)} high/low calibration poses")


if __name__ == "__main__":
    main()
