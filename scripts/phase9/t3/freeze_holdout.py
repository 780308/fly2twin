"""Select new TUM fixed camera pairs using timestamp metadata only, before scoring."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def index(root, name):
    with (root / name).open() as stream:
        rows = [line.split()[:2] for line in stream if line.strip() and not line.startswith('#')]
    times = np.array([float(timestamp) for timestamp, _ in rows])
    paths = [file for _, file in rows]
    if not np.all(np.diff(times) > 0) or len(set(paths)) != len(paths):
        raise ValueError(f'Non-unique or unsorted index in {name}')
    return times, paths


def poses(gt, times, transform):
    mocap_times = gt[:, 0] - gt[0, 0]
    query = times - gt[0, 0]
    transforms = np.tile(np.eye(4), (len(query), 1, 1))
    transforms[:, :3, :3] = Slerp(mocap_times, Rotation.from_quat(gt[:, 4:8]))(query).as_matrix()
    transforms[:, :3, 3] = np.column_stack([np.interp(query, mocap_times, xyz) for xyz in gt[:, 1:4].T])
    return transform @ transforms


def source_paths(survey, root):
    return {
        "survey/frames.csv": survey / "frames.csv",
        "survey/survey.npz": survey / "survey.npz",
        "raw/rgb.txt": root / "rgb.txt",
        "raw/depth.txt": root / "depth.txt",
        "raw/groundtruth.txt": root / "groundtruth.txt",
        "code/freeze_holdout.py": Path(__file__).resolve(),
    }


def freeze(survey, output, *, relocatable=False):
    root = Path(json.loads((survey / 'survey.json').read_text())['dataset_root'])
    with (survey / 'frames.csv').open() as stream:
        old = list(csv.DictReader(stream))
    old_rgb = {r['rgb'] for r in old}
    old_depth = {r['depth'] for r in old}
    rgb_t, rgb = index(root, 'rgb.txt')
    depth_t, depth = index(root, 'depth.txt')
    gt = np.loadtxt(root / 'groundtruth.txt')
    if len(old_rgb) != 453 or len(old_depth) != 453 or not np.all(np.diff(gt[:, 0]) > 0):
        raise ValueError('Unexpected frozen source or ground-truth trajectory')
    # First match by absolute time difference, uniquely, considering only unused source files.
    candidates = []
    for i, timestamp in enumerate(rgb_t):
        if rgb[i] in old_rgb:
            continue
        lo, hi = np.searchsorted(depth_t, [timestamp - .025, timestamp + .025])
        for j in range(lo, hi):
            if depth[j] in old_depth:
                continue
            times = np.array([timestamp, depth_t[j]])
            bracket = np.searchsorted(gt[:, 0], times)
            if min(bracket) == 0 or max(bracket) == len(gt):
                continue
            gap = max(gt[bracket, 0] - gt[bracket - 1, 0])
            if gap <= .040:
                candidates.append((abs(timestamp - depth_t[j]), i, j, gap))
    matched, used_rgb, used_depth = [], set(), set()
    for _, i, j, gap in sorted(candidates):
        if i not in used_rgb and j not in used_depth:
            used_rgb.add(i)
            used_depth.add(j)
            matched.append((i, j, gap))
    matched.sort()
    # Select the pair closest to each equally spaced temporal stratum's midpoint.
    times = rgb_t[[i for i, _, _ in matched]]
    edges = np.linspace(times[0], np.nextafter(times[-1], np.inf), 92)
    selected = []
    for a, b in zip(edges, edges[1:]):
        options = np.flatnonzero((times >= a) & (times < b))
        if not len(options):
            raise ValueError('Time stratum without any eligible pair')
        choice = options[np.argmin(abs(times[options] - (a + b) / 2))]
        selected.append(matched[choice])
    with np.load(survey / 'survey.npz') as source:
        transform = source['T_world_from_mocap']
        K = source['K']
        # Validate pose convention and interpolation against both historical camera streams.
        for column in ('rgb', 'depth'):
            sample = np.array([float(row[column + '_s']) for row in old])
            np.testing.assert_allclose(poses(gt, sample, transform), source[column + '_c2w'], atol=1e-9, rtol=0)
    output.mkdir(parents=True, exist_ok=False)
    records = [dict(frame_id=n, rgb=rgb[i], depth=depth[j], raw_index=i, rgb_s=rgb_t[i],
                    depth_s=depth_t[j], pose_gap_s=gap, training=False)
               for n, (i, j, gap) in enumerate(selected)]
    with (output / 'frames.csv').open('w') as file:
        writer = csv.DictWriter(file, fieldnames=records[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    rgb_times = np.array([r['rgb_s'] for r in records])
    depth_times = np.array([r['depth_s'] for r in records])
    np.savez(output / 'survey.npz', K=K, rgb_c2w=poses(gt, rgb_times, transform),
             depth_c2w=poses(gt, depth_times, transform), T_world_from_mocap=transform,
             train=np.empty(0, dtype=int), holdout=np.arange(len(records)))
    train_times = [float(r['rgb_s']) for r in old if r['training'] == 'True']
    nearest = np.min(abs(rgb_times[:, None] - train_times), axis=1)
    sources = source_paths(survey, root)
    observed = {name if relocatable else str(path): digest(path) for name, path in sources.items()}
    receipt = dict(dataset_root=str(root), eligible_unique_pairs=len(matched), selected=len(records),
                   train_frames=0, overlapping_old_rgb=len(old_rgb & {r['rgb'] for r in records}),
                   overlapping_old_depth=len(old_depth & {r['depth'] for r in records}),
                   time_span_s=float(rgb_times[-1] - rgb_times[0]), nearest_training_rgb_ms_min_median_max=
                   (1000 * np.percentile(nearest,[0,50,100])).tolist(), max_rgb_depth_skew_s=max(abs(rgb_times-depth_times)),
                   max_pose_gap_s=max(r['pose_gap_s'] for r in records),
                   selection='Unique unpublished RGB and depth pairs, max 25 ms skew, max 40 ms mocap gap. Closest to each of 91 equal temporal-bin midpoints. No image or depth values read.',
                   geometry='Same-scene temporal interpolation; navigation used original off-survey depth images.',
                   observed_at_freeze=observed,
                   frozen_sha256={f:digest(output / f) for f in ['frames.csv','survey.npz']})
    (output / 'freeze_receipt.json').write_text(json.dumps(receipt,indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('survey', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    freeze(args.survey.resolve(), args.output.resolve())
