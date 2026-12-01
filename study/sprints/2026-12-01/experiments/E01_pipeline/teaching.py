"""Generate teaching images and verify a real pixel's route into an initialization row."""

import csv
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import cKDTree

from recon.geometry.transforms import resize_K
from recon.io.ply import read_ply
from recon_core import fusion
from run import EXPECTED_DEV, EXPECTED_TRAIN, read, sha, write


DARK = (24, 22, 20)
PALE = (233, 232, 222)
TEAL = (156, 213, 81)
ORANGE = (81, 143, 255)


def save(path, picture):
    if not cv2.imwrite(str(path), picture):
        raise IOError(path)


def caption(image, text, color=PALE):
    out = cv2.copyMakeBorder(image, 26, 0, 0, 0, cv2.BORDER_CONSTANT, value=DARK)
    cv2.putText(out, text, (7, 18), cv2.FONT_HERSHEY_SIMPLEX, .47, color, 1, cv2.LINE_AA)
    return out


def pixels(path, size):
    image = cv2.imread(str(path))
    if image is None:
        raise IOError(path)
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def trajectory_plot(points, frames, poses, train, dev):
    # Choose the two axes of greatest camera-center spread, and keep both plots isotropic.
    centers = poses[:, :3, 3]
    _, _, axes = np.linalg.svd(centers - centers.mean(axis=0))
    xy = lambda values: (values - centers.mean(axis=0)) @ axes[:2].T
    projected = xy(points)
    path = xy(centers)
    out = np.full((480, 1120, 3), DARK, np.uint8)
    for j, (cloud, label) in enumerate([(projected, "18 cameras + full D SfM reference cloud"),
                                         (np.empty((0, 2)), "Camera centers enlarged; arrows are optical +Z")]):
        origin = j * 560 + 280
        if len(cloud):
            box_min, box_max = np.percentile(cloud, [1, 99], axis=0)
            box_min = np.minimum(box_min, path.min(axis=0))
            box_max = np.maximum(box_max, path.max(axis=0))
        else:
            box_min, box_max = path.min(axis=0), path.max(axis=0)
        middle = (box_min + box_max) / 2
        scale = min(505 / max(.01, box_max[0]-box_min[0]), 365 / max(.01, box_max[1]-box_min[1]))
        def loc(positions):
            return np.rint((positions-middle) * [scale, -scale] + [origin, 251]).astype(int)
        dots = loc(cloud)
        col, row = dots.T
        use = (col >= j*560+12) & (col < (j+1)*560-12) & (row >= 52) & (row < 445)
        out[row[use], col[use]] = (90, 90, 90)
        cam = loc(path)
        forward = loc(xy(centers + .12 * poses[:, :3, 2]))
        cv2.polylines(out, [cam.astype(np.int32)], False, (134, 130, 120), 1, cv2.LINE_AA)
        for k, (fid, point) in enumerate(zip(frames, cam)):
            color = ORANGE if k in dev else TEAL
            cv2.circle(out, tuple(point), 3, color, -1, cv2.LINE_AA)
            if j:
                cv2.arrowedLine(out, tuple(point), tuple(forward[k]), color, 1, cv2.LINE_AA, tipLength=.25)
                if k in dev or k in (train[0], train[len(train)//2], train[-1]):
                    cv2.putText(out, str(fid), tuple(point+[3, 12]), cv2.FONT_HERSHEY_SIMPLEX, .46, color, 1, cv2.LINE_AA)
        cv2.putText(out, label, (j*560+18, 26), cv2.FONT_HERSHEY_SIMPLEX, .49, PALE, 1, cv2.LINE_AA)
        cv2.line(out, (j*560+24, 429), (j*560+24+int(.25*scale), 429), PALE, 1)
        cv2.putText(out, "0.25 work units", (j*560+24, 452), cv2.FONT_HERSHEY_SIMPLEX, .4, PALE, 1, cv2.LINE_AA)
    return out


def voxel_map(points, size):
    origin = points.min(axis=0) - size / 2
    voxels = np.floor((points - origin) / size).astype(np.int64)
    keys, memberships, counts = np.unique(voxels, axis=0, return_inverse=True, return_counts=True)
    return origin, keys, memberships.reshape(-1), counts


def traced_pixel(run, frames, train, paths, poses, K, depth, good, prediction, geometry, scene):
    height, width = depth.shape[-2:]
    rows, cols = (a.ravel() for a in np.mgrid[:height:2, :width:2])
    neighbors = fusion.partners(poses)
    supported_xyz, supported_rgb, kept = [], [], []
    for i, fid in enumerate(frames[train]):
        xyz, keep = fusion.supported_points(i, poses, K, depth, good, neighbors, rows, cols)
        color = fusion.frame_image(paths[fid], height, width)
        rgb = fusion.frame_colors(color, keep.reshape(color.shape[:2]))
        supported_xyz.append(xyz)
        supported_rgb.append(rgb)
        kept.append(keep)
    xyz, rgb = np.concatenate(supported_xyz), np.concatenate(supported_rgb)
    base_origin, base_keys, base_members, base_counts = voxel_map(xyz, fusion.VOXEL_M)
    base_xyz, base_rgb = fusion.voxel_down_sample(xyz, rgb, fusion.VOXEL_M)
    final_voxel = geometry["voxel_in_work_units"]
    if final_voxel == fusion.VOXEL_M:
        memberships = base_members
        final_xyz, final_rgb = base_xyz, base_rgb
        last_origin, last_keys, last_counts = base_origin, base_keys, base_counts
    else:
        last_origin, last_keys, base_to_final, last_counts = voxel_map(base_xyz, final_voxel)
        memberships = base_to_final[base_members]
        final_xyz, final_rgb = fusion.voxel_down_sample(base_xyz, base_rgb, final_voxel)
    with np.load(run / "geometry/initial.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["points"], final_xyz.astype(np.float32))
        np.testing.assert_array_equal(z["colors"], final_rgb.astype(np.float32))
        point32, color32 = z["points"], z["colors"]
    seeds = np.load(run / "train/init_indices.npy", allow_pickle=False)
    seed_by_point = {point: seed for seed, point in enumerate(seeds)}
    normal = scene["world_from_normalized"]
    normalized_points = ((point32[seeds]-normal["center"])/normal["meters_per_unit"]).astype(np.float32)
    i = len(train)//2
    fid = frames[train[i]]
    offset = sum(map(len, supported_xyz[:i]))
    # Trace the surviving, initialized stride-2 pixel closest to the image center of the middle training view.
    source_candidates = np.flatnonzero(kept[i])
    desired = np.square(cols[source_candidates] - width/2) + np.square(rows[source_candidates] - height/2)
    for j in np.argsort(desired, kind="stable"):
        ordinal = offset + j
        cloud_row = int(memberships[ordinal])
        if cloud_row in seed_by_point:
            break
    else:
        raise ValueError(f"No traced point from frame {fid} reached initialization")
    src = source_candidates[j]
    v, u = int(rows[src]), int(cols[src])
    z = float(depth[i, v, u])
    prediction_z = prediction["depth"][i, :, :, 0]
    confidence = prediction["depth_conf"][i]
    qz = float(prediction_z[v, u])
    intrinsic = K[i]
    ray = np.linalg.solve(intrinsic, [u, v, 1])
    camera = z * ray
    pose = poses[i]
    world = pose[:3, :3] @ camera + pose[:3, 3]
    np.testing.assert_allclose(world, xyz[ordinal], atol=1e-12)
    neighbor_rows = []
    for k in neighbors[i]:
        other = poses[k]
        p = other[:3, :3].T @ (world - other[:3, 3])
        projected = (K[k] @ p)[:2] / p[2]
        a, b = np.rint(projected).astype(int)
        inside = bool(p[2] > .1 and 0 <= a < width and 0 <= b < height)
        observed = float(depth[k, b, a]) if inside else None
        mismatch = abs(float(np.log(max(observed, 1e-6)/max(p[2], 1e-6)))) if inside else None
        neighbor_rows.append(dict(frame_id=int(frames[train[k]]), camera_xyz=p.tolist(), projected_uv=projected.tolist(),
                                  sample_uv=[int(a), int(b)], inside=inside, observed_z_work=observed,
                                  target_prior_mask=bool(good[k, b, a]) if inside else None,
                                  absolute_log_depth_ratio=mismatch,
                                  supports=inside and mismatch < fusion.SUPPORT_LOG_RATIO))
    support = sum(row["supports"] for row in neighbor_rows)
    seen = sum(row["inside"] for row in neighbor_rows)
    required = min(2, max(seen, 1))
    if support < required or not good[i, v, u]:
        raise ValueError("Pixel trace and the actual fusion support decision disagree")
    scale = read(run / "geometry/scale.json")["windows"]["K000"]["scale"]
    np.testing.assert_allclose(qz * scale, z, rtol=2.e-7)
    reference = pixels(paths[fid], (width, height))
    mixed_rgb = np.rint(rgb[ordinal] * 255).astype(int)
    np.testing.assert_array_equal(reference[v, u, ::-1], mixed_rgb)
    native = cv2.imread(str(paths[fid]))
    nh, nw = native.shape[:2]
    seed = seed_by_point[cloud_row]
    distances, _ = cKDTree(normalized_points).query(normalized_points[seed], k=4)
    base_row = int(base_members[ordinal])
    patch_range = (maximum_filter(prediction_z, 3)[v, u] - minimum_filter(prediction_z, 3)[v, u]) / qz
    trace = dict(frame_id=int(fid), depth_grid_wh=[width, height], pixel_uv=[u, v],
                 corresponding_native_center_uv=[(u+.5)*nw/width-.5, (v+.5)*nh/height-.5],
                 source_rgb_u8=mixed_rgb.tolist(), depth_z_vggt=qz, confidence=float(confidence[v, u]),
                 confidence_median=float(np.median(confidence)), depth_3x3_relative_range=float(patch_range),
                 prior_valid=bool(good[i, v, u]), vg_to_work_scale=scale, depth_z_work=z,
                 ray_length_work=float(np.linalg.norm(camera)), K_depth=intrinsic.tolist(), c2w_work=pose.tolist(),
                 ray_K_inverse_uv1=ray.tolist(), camera_xyz_work=camera.tolist(), point_xyz_work=world.tolist(),
                 source_candidate_stride=2, neighbors=neighbor_rows, seen=seen, support=support, required_support=required,
                 concatenated_supported_point_row=int(ordinal), voxel_base_work=fusion.VOXEL_M,
                 base_voxel_origin=base_origin.tolist(), base_voxel_xyz=base_keys[base_row].tolist(),
                 base_voxel_samples=int(base_counts[base_row]), base_cloud_row=base_row,
                 final_voxel_work=final_voxel, final_voxel_origin=last_origin.tolist(),
                 final_voxel_xyz=last_keys[cloud_row].tolist(), final_voxel_immediate_inputs=int(last_counts[cloud_row]),
                 fused_row=cloud_row, fused_xyz_work=point32[cloud_row].tolist(), fused_rgb=color32[cloud_row].tolist(),
                 sampled_seed_row=int(seed), normalization_center_work=normal["center"],
                 work_units_per_normalized_unit=normal["meters_per_unit"],
                 initial_gaussian_mean_normalized=normalized_points[seed].tolist(),
                 initial_gaussian_isotropic_sigma_normalized=float(np.sqrt(np.mean(distances[1:]**2))),
                 initial_gaussian_opacity=.1, initial_gaussian_sh0=((color32[cloud_row]-.5)/.28209479177387814).tolist(),
                 final_lineage_available=False)
    marked = []
    for row in [dict(frame_id=int(fid), sample_uv=[u, v], supports=True, inside=True), *neighbor_rows]:
        tile = pixels(paths[row["frame_id"]], (width, height))
        color = TEAL if row["supports"] else ORANGE
        if row["inside"]:
            cv2.drawMarker(tile, tuple(row["sample_uv"]), color, cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)
            cv2.circle(tile, tuple(row["sample_uv"]), 14, color, 1, cv2.LINE_AA)
        label = "source" if not marked else ("support" if row["supports"] else ("reject" if row["inside"] else "outside"))
        marked.append(caption(tile, f'{row["frame_id"]:02d}  {label}  {row["sample_uv"]}', color))
    while len(marked) % 2:
        marked.append(np.full_like(marked[0], DARK))
    save(run / "teaching/pixel-trace.jpg", np.vstack([np.hstack(marked[k:k+2]) for k in range(0, len(marked), 2)]))
    return trace


def training_plot(rows):
    out = np.full((300, 900, 3), DARK, np.uint8)
    for i, (key, title, color) in enumerate([("loss", "Sampled loss (one view per step)", ORANGE),
                                             ("gaussians", "Gaussian count", TEAL)]):
        xx = np.array([int(row["step"]) for row in rows])
        yy = np.array([float(row[key]) for row in rows])
        x = i * 450 + 28 + (xx - xx.min()) / max(1, np.ptp(xx)) * 365
        y = 240 - (yy - yy.min()) / max(1e-9, np.ptp(yy)) * 180
        points = np.rint(np.stack([x, y], axis=1)).astype(np.int32)
        cv2.putText(out, title, (i*450+26, 26), cv2.FONT_HERSHEY_SIMPLEX, .52, PALE, 1, cv2.LINE_AA)
        cv2.polylines(out, [points], False, color, 2, cv2.LINE_AA)
        for (a, b), step, value in zip(points, xx, yy):
            cv2.circle(out, (a, b), 5, color, -1, cv2.LINE_AA)
            cv2.putText(out, f"{value:.4g}", (a-8, b-12), cv2.FONT_HERSHEY_SIMPLEX, .46, color, 1, cv2.LINE_AA)
            cv2.putText(out, str(step), (a-5, 272), cv2.FONT_HERSHEY_SIMPLEX, .44, PALE, 1, cv2.LINE_AA)
    return out


def main(run):
    cv2.setNumThreads(1)
    out = run / "teaching"
    out.mkdir()
    prepared = run / "prepared"
    manifest = read(prepared / "manifest.json")
    split = read(prepared / "selection.json")
    train, dev = np.array(split["train_indices"]), np.array(split["test_indices"])
    paths = {row["frame_id"]: Path(row["path"]) for row in manifest["frames"]}
    with np.load(prepared / "cameras.npz", allow_pickle=False) as cameras:
        sparse = cameras["points"]
        frames, poses, native_K = [cameras[name] for name in ("frame_ids", "c2w", "K")]
    np.testing.assert_array_equal(frames[train], EXPECTED_TRAIN)
    np.testing.assert_array_equal(frames[dev], EXPECTED_DEV)
    intake = Path((run / "evidence/02-intake.log").read_text().splitlines()[-1])
    with np.load(intake / "pose/cameras.npz", allow_pickle=False) as checked:
        np.testing.assert_array_equal(checked["c2w"], poses)
        np.testing.assert_array_equal(checked["K"], native_K)
    contact = [caption(pixels(paths[fid], (212, 118)), f"{fid:02d}    {'dev' if i in dev else 'train'}",
                       ORANGE if i in dev else TEAL) for i, fid in enumerate(frames)]
    save(out / "01-input.jpg", np.vstack([np.hstack(contact[i:i+6]) for i in range(0, len(contact), 6)]))
    save(out / "02-cameras.jpg", trajectory_plot(sparse, frames, poses, train, dev))
    geometry = read(run / "geometry/report.json")
    windows = read(run / "depth/windows.json")
    name = windows["windows"][0]["id"]
    cache = run / "geometry/cache"
    depth = np.load(cache / "depth_m.npy", mmap_mode="r", allow_pickle=False)
    good = np.load(cache / "good.npy", mmap_mode="r", allow_pickle=False)
    if np.count_nonzero(depth[dev]) or np.count_nonzero(good[dev]):
        raise ValueError("The holdout depth slots must be empty")
    w, h = windows["resolution"]
    K = resize_K(native_K[train], w, h, *manifest["resolution"])
    scene = read(run / "export/scene.json")
    with np.load(run / f"depth/{name}/prediction.npz", allow_pickle=False) as prediction:
        np.testing.assert_array_equal(prediction["frame_ids"], frames[train])
        trace = traced_pixel(run, frames, train, paths, poses[train], K, depth[train], good[train],
                             prediction, geometry, scene)
    write(out / "pixel-trace.json", trace)
    with (run / "train/curve.csv").open(newline="") as stream:
        save(out / "05-training.jpg", training_plot(list(csv.DictReader(stream))))
    with np.load(run / "train/train_visits.npz", allow_pickle=False) as visits:
        np.testing.assert_array_equal(visits["frame_ids"], EXPECTED_TRAIN)
        total_visits = int(visits["visits"].sum())
        if total_visits != 500:
            raise ValueError(f"Expected 500 optimizer visits, got {total_visits}")
    with (run / "evaluation/ply/views.csv").open(newline="") as stream:
        views = list(csv.DictReader(stream))
    if [int(row["frame_id"]) for row in views] != EXPECTED_DEV:
        raise ValueError("Reopened PLY views differ from the frozen evaluation split")
    if any(float(row["alpha_above_half"]) <= 0 or float(row["reload_mean_channel"]) > .1 for row in views):
        raise ValueError("Evaluation renders must have nonempty alpha and reproduce the checkpoint")
    for fid in EXPECTED_DEV:
        render = cv2.imread(str(run / f"evaluation/ply/{fid}.png"))
        if render is None or not render.any():
            raise ValueError(f"Development frame {fid} rendered all black")
    cloud = read_ply(run / "export/cloud.ply")
    model = read_ply(run / "export/gaussians.ply")
    if len(cloud) != geometry["points"] or len(model) != scene["gaussian_count"]:
        raise ValueError("Point or Gaussian PLY count differs from the manifest")
    (run / "index.html").write_text((Path(__file__).parent / "index.html").read_text())
    files = ["prepared/manifest.json", "prepared/selection.json", "prepared/cameras.npz", "depth/windows.json",
             f"depth/{name}/prediction.npz", "geometry/initial.npz", "geometry/fused.ply", "train/final.pt",
             "export/scene.json", "export/cameras.npz", "export/cloud.ply", "export/gaussians.ply", "video/walkthrough.mp4"]
    write(out / "checks.json", dict(train_ids=EXPECTED_TRAIN, dev_ids=EXPECTED_DEV, depth_slot_nonzero_pixels_dev=0,
                                    prior_slot_nonzero_pixels_dev=0, optimizer_visits=total_visits,
                                    nonempty_render_count=len(views), scene_units=scene["units"],
                                    cloud_points=len(cloud), gaussian_count=len(model), views=views,
                                    artifacts={name: dict(bytes=(run/name).stat().st_size, sha256=sha(run/name))
                                               for name in files}))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(strict=True))
