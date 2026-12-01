"""Recompute the frame-10 E01 sample through the selected initial Gaussian seed."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import cKDTree

from recon.geometry.transforms import normalization, resize_K
from recon_core import fusion


def read(path):
    return json.loads(path.read_text())


def reproject(world, pose, K):
    camera = pose[:3, :3].T @ (world - pose[:3, 3])
    pixel = K @ camera
    return camera, pixel[:2] / pixel[2]


def exercise(run):
    fid, u, v = 10, 258, 146
    prepared = run / "prepared"
    manifest = read(prepared / "manifest.json")
    split = read(prepared / "selection.json")
    train, dev = np.array(split["train_indices"]), np.array(split["test_indices"])
    rgb_paths = {f["frame_id"]: prepared / f["path"] for f in manifest["frames"]}
    with np.load(prepared / "cameras.npz", allow_pickle=False) as cameras:
        train_ids = cameras["frame_ids"][train]
        poses, K_native = cameras["c2w"][train], cameras["K"][train]
    i = int(np.flatnonzero(train_ids == fid)[0])
    width, height = read(run / "depth/windows.json")["resolution"]
    K = resize_K(K_native, width, height, *manifest["resolution"])
    cache = run / "geometry/cache"
    with np.load(cache / "frames.npz", allow_pickle=False) as table:
        np.testing.assert_array_equal(table["frame_ids"][train], train_ids)
        np.testing.assert_array_equal(table["K"][train], K)
    depth_cache = np.load(cache / "depth_m.npy", mmap_mode="r", allow_pickle=False)
    mask_cache = np.load(cache / "good.npy", mmap_mode="r", allow_pickle=False)
    assert np.count_nonzero(depth_cache[dev]) == np.count_nonzero(mask_cache[dev]) == 0
    depth, good = depth_cache[train], mask_cache[train]
    with np.load(run / "depth/K000/prediction.npz", allow_pickle=False) as prediction:
        np.testing.assert_array_equal(prediction["frame_ids"], train_ids)
        z_vggt, conf = prediction["depth"][i, :, :, 0], prediction["depth_conf"][i]
    scale = read(run / "geometry/scale.json")["windows"]["K000"]["scale"]
    np.testing.assert_array_equal(z_vggt * scale, depth[i])
    patch_range = (maximum_filter(z_vggt, 3)[v, u] - minimum_filter(z_vggt, 3)[v, u]) / z_vggt[v, u]
    local_z = float(depth[i, v, u])
    assert good[i, v, u] and conf[v, u] > np.median(conf) and patch_range <= fusion.EDGE_REL
    assert fusion.DEPTH_RANGE_M[0] < local_z < fusion.DEPTH_RANGE_M[1]
    pix = np.array([u, v, 1])
    ray = np.linalg.solve(K[i], pix)
    camera = ray * local_z
    R, C = poses[i, :3, :3], poses[i, :3, 3]
    world = R @ camera + C
    reprojected_xyz, reprojected_uv = reproject(world, poses[i], K[i])
    np.testing.assert_allclose(reprojected_xyz, camera, atol=1.e-12)
    np.testing.assert_allclose(reprojected_uv, pix[:2], atol=1.e-12)
    neighbors = fusion.partners(poses)
    comparisons = []
    for j in neighbors[i]:
        xyz, uv = reproject(world, poses[j], K[j])
        x, y = np.rint(uv).astype(int)
        visible = xyz[2] > .1 and 0 <= x < width and 0 <= y < height
        z_observed = float(depth[j, y, x]) if visible else None
        log_delta = abs(float(np.log(max(z_observed, 1.e-6) / max(xyz[2], 1.e-6)))) if visible else None
        comparisons.append(dict(frame_id=int(train_ids[j]), projected_uv=uv.tolist(), sampled_uv=[int(x), int(y)],
                                projected_z_work=float(xyz[2]), cached_z_work=z_observed, abs_log_ratio=log_delta,
                                target_prior_mask=bool(good[j, y, x]) if visible else None,
                                supports=bool(visible and log_delta < fusion.SUPPORT_LOG_RATIO)))
    seen = sum(row["cached_z_work"] is not None for row in comparisons)
    support = sum(row["supports"] for row in comparisons)
    required = min(2, max(seen, 1))
    assert support >= required
    rows, cols = (axis.ravel() for axis in np.mgrid[:height:2, :width:2])
    sample_index = int(np.flatnonzero((rows == v) & (cols == u))[0])
    frame_points, frame_colors, provenance = [], [], []
    for j, frame in enumerate(train_ids):
        points, supported = fusion.supported_points(j, poses, K, depth, good, neighbors, rows, cols)
        color = fusion.frame_image(rgb_paths[frame], height, width)
        if j == i:
            assert supported[sample_index]
            position = sum(map(len, frame_points)) + int(supported[:sample_index].sum())
            rgb_u8 = color[v//2, u//2, ::-1].tolist()
        frame_points.append(points)
        provenance.append(np.column_stack((np.full(len(points), frame), cols[supported], rows[supported])))
        frame_colors.append(fusion.frame_colors(color, supported.reshape(color.shape[:2])))
    xyz, rgb = np.concatenate(frame_points), np.concatenate(frame_colors)
    source_samples = np.concatenate(provenance)
    np.testing.assert_allclose(xyz[position], world, atol=1.e-12)
    geometry = read(run / "geometry/report.json")
    size = geometry["voxel_in_work_units"]
    if size != fusion.VOXEL_M:
        raise ValueError("This E01 lesson is for the one-step 0.02-work-unit voxel average")
    origin = xyz.min(axis=0) - size/2
    bins = np.floor((xyz-origin)/size).astype(np.int64)
    voxel, membership, counts = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
    membership = membership.reshape(-1)
    fused_row = int(membership[position])
    voxel_members = membership == fused_row
    with np.load(run / "geometry/initial.npz", allow_pickle=False) as init:
        fused, colors = init["points"], init["colors"]
    np.testing.assert_array_equal(np.mean(xyz[voxel_members], axis=0).astype(np.float32), fused[fused_row])
    np.testing.assert_array_equal(np.mean(rgb[voxel_members], axis=0).astype(np.float32), colors[fused_row])
    saved_indices = np.load(run / "train/init_indices.npy", allow_pickle=False)
    cap = read(run / "train/identity.json")["seed_cap"]
    np.testing.assert_array_equal(saved_indices, np.random.default_rng(42).choice(len(fused), min(cap, len(fused)), replace=False))
    seed = int(np.flatnonzero(saved_indices == fused_row)[0])
    center, radius, _ = normalization(poses, np.arange(len(poses)))
    from_scene = read(run / "export/scene.json")["world_from_normalized"]
    np.testing.assert_array_equal(center, from_scene["center"])
    assert radius == from_scene["meters_per_unit"]
    seeds_norm = ((fused[saved_indices]-center)/radius).astype(np.float32)
    distances, _ = cKDTree(seeds_norm).query(seeds_norm[seed], k=4)
    # A second real model pixel makes the z-vs-range difference clear away from the principal point.
    off_uv = [40, 146]
    off_z = float(depth[i, off_uv[1], off_uv[0]])
    off_ray = np.linalg.solve(K[i], [*off_uv, 1.0])
    wrong_native = R @ (local_z * np.linalg.solve(K_native[i], pix)) + C
    result = dict(
        frame=fid, pixel_uv=[u, v],
        corresponding_native_center_uv=((np.array([u, v])+.5)*np.array(manifest["resolution"])/[width, height]-.5).tolist(),
        rgb_u8=rgb_u8, K_depth=K[i].tolist(), c2w=poses[i].tolist(),
        z_vggt=float(z_vggt[v, u]), confidence=float(conf[v, u]), confidence_median=float(np.median(conf)),
        local_3x3_relative_range=float(patch_range), window_scale=scale, z_work=local_z,
        ray=ray.tolist(), camera_xyz=camera.tolist(), euclidean_range=float(np.linalg.norm(camera)),
        off_axis=dict(pixel_uv=off_uv, z_work=off_z, euclidean_range=float(off_z * np.linalg.norm(off_ray))),
        world_xyz=world.tolist(), reprojected_source_uv=reprojected_uv.tolist(),
        error_if_native_K_used_work=float(np.linalg.norm(world - wrong_native)),
        neighbor_comparisons=comparisons, seen=seen, support=support, required=required,
        concatenated_row=position, voxel_work=size, voxel_origin=origin.tolist(),
        voxel_index=voxel[fused_row].tolist(), voxel_samples=int(counts[fused_row]),
        voxel_sources_frame_u_v=source_samples[voxel_members].tolist(), fused_row=fused_row,
        fused_xyz=fused[fused_row].tolist(), fused_rgb=colors[fused_row].tolist(), seed_row=seed,
        normalization_center=center.tolist(), normalization_radius_work=radius,
        gaussian_mean=seeds_norm[seed].tolist(), gaussian_sigma=float(np.sqrt(np.mean(distances[1:]**2))),
        gaussian_opacity=.1, gaussian_sh0=((colors[fused_row]-.5)/.28209479177387814).tolist())
    traced = read(run / "teaching/pixel-trace.json")
    for key, archived in [("world_xyz", "point_xyz_work"), ("voxel_index", "final_voxel_xyz"),
                          ("fused_row", "fused_row"), ("seed_row", "sampled_seed_row"),
                          ("gaussian_mean", "initial_gaussian_mean_normalized")]:
        np.testing.assert_allclose(result[key], traced[archived], atol=1.e-12)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(exercise(args.run.resolve(strict=True)), indent=2, allow_nan=False))
