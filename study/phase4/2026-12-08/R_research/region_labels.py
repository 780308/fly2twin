"""Create region labels before comparing any Gaussian residuals."""

import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from recon.geometry.transforms import resize_K
from recon.io.common import digest, dump
from recon_core import fusion


def read(path):
    return json.loads(path.read_text())


def rows_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def backproject(poses, K, depth, index):
    values = depth[index]
    rows, columns = np.nonzero(np.isfinite(values) & (values > 0))
    z = values[rows, columns]
    optical = np.column_stack(((columns - K[index, 0, 2]) * z / K[index, 0, 0],
                               (rows - K[index, 1, 2]) * z / K[index, 1, 1], z))
    return optical @ poses[index, :3, :3].T + poses[index, :3, 3], rows * values.shape[1] + columns


def project(world, pose, K, height, width):
    optical = (world - pose[:3, 3]) @ pose[:3, :3]
    front = np.flatnonzero(optical[:, 2] > .1)
    x, y, z = optical[front].T
    u = np.rint(K[0, 0] * x / z + K[0, 2]).astype(int)
    v = np.rint(K[1, 1] * y / z + K[1, 2]).astype(int)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return front[inside], v[inside] * width + u[inside], z[inside]


def train_labels(index, poses, K, depths, good, conf, neighbors):
    local = depths[index]
    height, width = local.shape
    world, pixels = backproject(poses, K, depths, index)
    counts = {key: np.zeros(local.size, "u1") for key in ("seen", "sampled", "support", "front_conflict")}
    for partner in neighbors:
        inside, dest, z = project(world, poses[partner], K[partner], height, width)
        source = pixels[inside]
        observed = depths[partner].ravel()[dest]
        finite = np.isfinite(observed) & (observed > 0)
        ratio = np.log(np.maximum(observed[finite], 1e-6) / np.maximum(z[finite], 1e-6))
        counts["seen"][source] += 1
        counts["sampled"][source[finite]] += 1
        counts["support"][source[finite][np.abs(ratio) < fusion.SUPPORT_LOG_RATIO]] += 1
        counts["front_conflict"][source[finite][ratio < -fusion.SUPPORT_LOG_RATIO]] += 1
    median, upper = np.quantile(conf, (.5, .75))
    conf_bin = np.where(conf > upper, 3, np.where(conf > median, 2, 1)).astype("u1")
    edge = (maximum_filter(local, 3) - minimum_filter(local, 3)) / np.maximum(local, 1e-6)
    conf_bin.ravel()[~(np.isfinite(local.ravel()) & (local.ravel() > 0))] = 0
    return world, pixels, dict(conf_bin=conf_bin, good=good[index], prior_z=local,
                               conf_score=conf, teacher_edge=edge > fusion.EDGE_REL,
                               **{key: value.reshape(local.shape) for key, value in counts.items()})


def laser_regions(z_m):
    valid = np.isfinite(z_m)
    close_side = np.zeros(z_m.shape, bool)
    far_side = np.zeros(z_m.shape, bool)
    neighbors = np.zeros(z_m.shape, "u1")
    for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        joint = valid[a] & valid[b]
        delta = np.zeros(joint.shape, "f4")
        np.subtract(z_m[a], z_m[b], out=delta, where=joint)
        cutoff = np.maximum(.05, .03 * np.minimum(z_m[a], z_m[b]))
        front, back = joint & (delta < -cutoff), joint & (delta > cutoff)
        close_side[a] |= front
        far_side[b] |= front
        far_side[a] |= back
        close_side[b] |= back
        neighbors[a] += joint
        neighbors[b] += joint
    distance = np.where(valid, np.digitize(z_m, [2, 4]) + 1, 0)
    visibility = np.select([close_side & far_side, close_side, far_side, valid & (neighbors == 4)],
                           [4, 2, 3, 1], default=0)
    return dict(laser_distance=distance.astype("u1"), laser_visibility=visibility.astype("u1"),
                laser_neighbors=neighbors, laser_valid=valid)


def raster_source(world, pixels, pose, k, height, width, unit_to_meter):
    source, destination, z = project(world, pose, k, height, width)
    depth = np.full(height * width, np.inf, "f4")
    owner = np.full(height * width, -1, "i4")
    order = np.argsort(z, kind="stable")
    _, unique = np.unique(destination[order], return_index=True)
    first = order[unique]
    depth[destination[first]] = z[first] * unit_to_meter
    owner[destination[first]] = pixels[source[first]]
    return depth, owner


def collect_dev(frames, sources, preselected, laser_z, output):
    rows = []
    height, width = laser_z.shape[1:]
    for frame, z_m in zip(frames, laser_z):
        source_ids = preselected[frame]
        projections = sources[frame]
        depths = np.stack([projections[source][0] for source in source_ids])
        prior_z = np.min(depths, axis=0)
        finite = np.isfinite(prior_z)
        delta = np.full_like(depths, np.inf)
        np.subtract(depths, prior_z, out=delta, where=finite)
        agree = np.isfinite(depths) & (delta <= np.maximum(.05, .03 * prior_z))
        conflict = np.isfinite(depths) & (delta > np.maximum(.05, .03 * prior_z))
        votes = agree.sum(axis=0)
        cross_front = conflict.sum(axis=0)
        slot = agree.argmax(axis=0)
        coherent = votes >= 2
        laser = z_m.ravel()
        has_laser = np.isfinite(laser)
        delta_to_laser = np.full(prior_z.shape, np.nan, "f4")
        np.subtract(prior_z, laser, out=delta_to_laser, where=finite & has_laser)
        matched = has_laser & (np.abs(delta_to_laser) <= np.maximum(.05, .03 * laser))
        selected = coherent & (~has_laser | matched)
        fields = dict(laser_regions(z_m), laser_z_m=z_m, train_label_ok=selected.reshape(height, width),
                      projected_sources=np.isfinite(depths).sum(axis=0).reshape(height, width),
                      transfer_votes=votes.reshape(height, width), cross_front=cross_front.reshape(height, width),
                      transfer_delta_laser_m=delta_to_laser.reshape(height, width),
                      transferred_depth_m=np.where(finite, prior_z, np.nan).reshape(height, width))
        labels = dict(good=np.zeros(height * width, bool), teacher_edge=np.zeros(height * width, bool))
        labels.update({key: np.zeros(height * width, "u1") for key in
                       ("conf_bin", "seen", "sampled", "support", "front_conflict")})
        labels.update({key: np.full(height * width, np.nan, "f4") for key in ("conf_score", "prior_z")})
        chosen = np.zeros(height * width, "i2")
        source_pixel = np.full(height * width, -1, "i4")
        for i, source in enumerate(source_ids):
            keep = coherent & (slot == i)
            px = projections[source][1][keep]
            chosen[keep] = source
            source_pixel[keep] = px
            train = np.load(output / "train_labels" / f"{source}.npz", allow_pickle=False)
            for key, values in labels.items():
                values[keep] = train[key].ravel()[px]
            train.close()
        fields.update({key: value.reshape(height, width) for key, value in labels.items()})
        fields.update(source_frame=chosen.reshape(height, width), source_pixel=source_pixel.reshape(height, width))
        np.savez_compressed(output / "dev_labels" / f"{frame}.npz", **fields)
        residual = np.abs(delta_to_laser[selected & has_laser])
        rows.append(dict(frame_id=frame, source_ids=" ".join(map(str, source_ids)), image_pixels=height * width,
                         laser_pixels=int(has_laser.sum()), laser_unknown=int((~has_laser).sum()),
                         teacher_any=int(finite.sum()), transfer_two_votes=int(coherent.sum()),
                         transfer_valid=int(selected.sum()), labeled_laser=int((selected & has_laser).sum()),
                         coherent_laser_disagree=int((coherent & has_laser & ~matched).sum()),
                         labeled_on_no_laser=int((selected & ~has_laser).sum()),
                         transfer_unknown=int((~selected).sum()), reference_abs_transfer_median_m=float(np.median(residual)),
                         reference_abs_transfer_p90_m=float(np.quantile(residual, .9))))
    rows_csv(output / "dev_coverage.csv", rows)


def main(history, output):
    cv2.setNumThreads(1)
    start = time.perf_counter()
    matrix = read(history / "frozen.json")
    prepared, baseline, reference = (Path(matrix[name]) for name in ("prepared", "baseline", "reference"))
    depth_folder = Path(read(baseline / "scale.json")["source_depth"])
    frozen_meta = read(depth_folder / "windows.json")
    output.mkdir(parents=True, exist_ok=True)
    (output / "train_labels").mkdir(exist_ok=True)
    (output / "dev_labels").mkdir(exist_ok=True)
    with np.load(prepared / "cameras.npz", allow_pickle=False) as metadata:
        ids, poses, native_k = (metadata[key] for key in ("frame_ids", "c2w", "K"))
        native_size = metadata["resolution"]
    with np.load(reference / "fixed-laser-depth.npz", allow_pickle=False) as metadata:
        dev_ids, laser_z = metadata["frame_ids"].tolist(), metadata["optical_z_m"]
    with np.load(baseline / "cache/frames.npz", allow_pickle=False) as metadata:
        np.testing.assert_array_equal(ids, metadata["frame_ids"])
    laser_meta = read(reference / "geometry.json")
    units = laser_meta["meters_per_work_unit"]
    train_ids = matrix["train_ids"]
    train_indices, dev_indices = (np.searchsorted(ids, values) for values in (train_ids, dev_ids))
    np.testing.assert_array_equal(ids[train_indices], train_ids)
    np.testing.assert_array_equal(ids[dev_indices], dev_ids)
    assert dev_ids == matrix["dev_ids"] and not set(dev_ids) & set(train_ids)
    prior = np.load(baseline / "cache/depth_m.npy", mmap_mode="r")
    prior_mask = np.load(baseline / "cache/good.npy", mmap_mode="r")
    assert not np.any(prior_mask[dev_indices])
    depths, good, train_poses = prior[train_indices], prior_mask[train_indices], poses[train_indices]
    depth_k = resize_K(native_k[train_indices], depths.shape[2], depths.shape[1], *native_size)
    dev_k = resize_K(native_k[dev_indices], laser_z.shape[2], laser_z.shape[1], *native_size)
    train_neighbors = fusion.partners(train_poses)
    preselected = {frame: sorted(train_ids, key=lambda src: (abs(src - frame), src))[:8] for frame in dev_ids}
    targets = {frame: [j for j, dev_frame in enumerate(dev_ids) if frame in preselected[dev_frame]] for frame in train_ids}
    sources = {frame: {} for frame in dev_ids}
    manifest = [history / "frozen.json", reference / "geometry.json", reference / "fixed-laser-depth.npz",
                prepared / "cameras.npz", prepared / "manifest.json", prepared / "selection.json",
                baseline / "cache/good.npy", baseline / "cache/depth_m.npy", baseline / "cache/frames.npz",
                baseline / "report.json", baseline / "scale.json", baseline / "scales.npz", depth_folder / "windows.json"]
    rgb = {row["frame_id"]: prepared / row["path"] for row in read(prepared / "manifest.json")["frames"]}
    manifest += [rgb[frame] for frame in dev_ids]
    rows = []
    parity_frames = []
    for window in frozen_meta["windows"]:
        folder = depth_folder / window["id"]
        prediction = folder / "prediction.npz"
        prediction_sha = digest(prediction)
        assert read(folder / "report.json")["prediction_sha256"] == prediction_sha
        manifest += [prediction, folder / "report.json"]
        with np.load(prediction, allow_pickle=False) as saved:
            conf = saved["depth_conf"]
        for frame in window["new"]:
            native_conf = conf[window["idx"].index(frame)]
            i = train_ids.index(frame)
            world, pixels, labels = train_labels(i, train_poses, depth_k, depths, good, native_conf, train_neighbors[i])
            np.savez_compressed(output / "train_labels" / f"{frame}.npz", **labels)
            active = labels["good"]
            if i in (0, len(train_ids) // 2, len(train_ids) - 1):
                rr, cc = np.mgrid[:active.shape[0]:2, :active.shape[1]:2]
                _, expected = fusion.supported_points(i, train_poses, depth_k, depths, good, train_neighbors,
                                                      rr.ravel(), cc.ravel())
                passes = active & (labels["support"] >= np.minimum(2, np.maximum(labels["seen"], 1)))
                actual = passes & (labels["prior_z"] > fusion.DEPTH_RANGE_M[0]) & (labels["prior_z"] < fusion.DEPTH_RANGE_M[1])
                np.testing.assert_array_equal(actual[::2, ::2].ravel(), expected)
                parity_frames.append(frame)
            w, h = laser_meta["resolution"]
            raster_good = cv2.resize(active.astype("u1"), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            raster_conf = cv2.resize(labels["conf_bin"], (w, h), interpolation=cv2.INTER_NEAREST)
            raster_support = cv2.resize(labels["support"], (w, h), interpolation=cv2.INTER_NEAREST)
            rows.append(dict(frame_id=frame, owner_window=window["id"], pixels=active.size,
                             positive_z=len(pixels), good_pixels=int(active.sum()),
                             good_conf_q50_q75=int((active & (labels["conf_bin"] == 2)).sum()),
                             good_conf_above_q75=int((active & (labels["conf_bin"] == 3)).sum()),
                             good_support_0=int((active & (labels["support"] == 0)).sum()),
                             good_support_1=int((active & (labels["support"] == 1)).sum()),
                             good_support_2up=int((active & (labels["support"] >= 2)).sum()),
                             good_seen_atleast_2=int((active & (labels["seen"] >= 2)).sum()),
                             good_front_conflict=int((active & (labels["front_conflict"] > 0)).sum()),
                             render_grid_good=int(raster_good.sum()),
                             render_grid_good_conf_q50_q75=int((raster_good & (raster_conf == 2)).sum()),
                             render_grid_good_conf_above_q75=int((raster_good & (raster_conf == 3)).sum()),
                             render_grid_good_support_0_1=int((raster_good & (raster_support <= 1)).sum()),
                             selected_neighbors=" ".join(str(train_ids[j]) for j in train_neighbors[i])))
            for j in targets[frame]:
                sources[dev_ids[j]][frame] = raster_source(world, pixels, poses[dev_indices[j]], dev_k[j],
                                                           *laser_z.shape[1:], units)
        print(f"Processed {window['id']}, {len(rows)} train frames, {time.perf_counter() - start:.1f}s", flush=True)
    assert [row["frame_id"] for row in rows] == train_ids
    rows_csv(output / "training_coverage.csv", rows)
    collect_dev(dev_ids, sources, preselected, laser_z, output)
    sha = {str(path): digest(path) for path in manifest}
    for path, value in matrix["files"].items():
        if path in sha:
            assert sha[path] == value, path
    dump(output / "labels_identity.json", dict(seconds=time.perf_counter() - start, train_frames=len(train_ids),
         dev_frames=len(dev_ids), prior_resolution=list(depths.shape[:0:-1]), dev_resolution=laser_meta["resolution"],
         work_to_meter=units, transfer_source_count=8, minimum_coherent_sources=2,
         transfer_threshold_min_m=.05, transfer_threshold_relative=.03, fusion_mask_parity_frame_ids=parity_frames,
         frozen_inputs_sha256=sha))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.history, args.output)
