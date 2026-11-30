#!/usr/bin/env python3
"""Verify A/official RGB correspondence and emit trusted training trajectory indices."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from input_prepare import save_json
from input_sources import read_official_mapping


def read_reference(mapping, log):
    raw, raw_frames = read_official_mapping(mapping)
    samples = len(raw)
    route = log.read_text().splitlines()
    if len(route) != 5 * samples:
        raise ValueError('Reference LOG length differs from official sample mapping')
    headers = np.array([list(map(int, line.split())) for line in route[::5]])
    if not np.array_equal(headers[:, 0], np.arange(samples)):
        raise ValueError('Official LOG headers have a different ordering from sample indices')
    poses = np.array([[list(map(float, line.split())) for line in route[i + 1:i + 5]]
                      for i in range(0, len(route), 5)])
    rotations = poses[:, :3, :3]
    valid = np.isfinite(poses).all(axis=(1, 2)) & np.all(np.isclose(poses[:, 3], [0, 0, 0, 1]), axis=1)
    valid &= np.isclose(np.linalg.det(rotations), 1) & np.all(
        np.isclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-5), axis=(1, 2))
    return raw, valid, raw_frames


def features(path, sift):
    original = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if original is None:
        raise ValueError(f'Cannot decode {path}')
    gray = cv2.resize(original, (640, 360), interpolation=cv2.INTER_AREA)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    return gray, keypoints, descriptors


def compare(a, official, matcher):
    gray_a, keys_a, desc_a = a
    gray_b, keys_b, desc_b = official
    if desc_a is None or desc_b is None:
        return None
    matches = [pair[0] for pair in matcher.knnMatch(desc_a, desc_b, k=2)
               if len(pair) == 2 and pair[0].distance < 0.7 * pair[1].distance]
    if len(matches) < 4:
        return None
    points_a = np.array([keys_a[match.queryIdx].pt for match in matches], dtype=np.float32)
    points_b = np.array([keys_b[match.trainIdx].pt for match in matches], dtype=np.float32)
    H, mask = cv2.findHomography(points_b, points_a, cv2.RANSAC, 2.0)
    if H is None:
        return None
    warped = cv2.warpPerspective(gray_b, H, (640, 360))
    central = np.s_[45:-45, 70:-70]
    a_region, b_region = gray_a[central].ravel(), warped[central].ravel()
    return dict(
        sift_ratio_matches=len(matches), homography_inliers=int(mask.sum()),
        central_gray_median_absolute_difference=float(np.median(np.abs(a_region.astype(np.int32) - b_region))),
        central_gray_pearson=float(np.corrcoef(a_region, b_region)[0, 1]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--official-images', type=Path, required=True)
    parser.add_argument('--reference-log', type=Path, required=True)
    parser.add_argument('--mapping', type=Path, required=True)
    parser.add_argument('--report-stem', default='official_reference')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    video_frame, valid, video_count = read_reference(args.mapping, args.reference_log)
    manifest = json.loads((args.prepared / 'manifest.json').read_text())
    train = set(json.loads((args.prepared / 'selection.json').read_text())['train_frame_ids'])
    if len(manifest['frames']) != len(video_frame):
        raise ValueError('A image count differs from official sample mapping')
    official = {path.name: path for path in args.official_images.rglob('*.jpg')}
    sift, matcher = cv2.SIFT_create(nfeatures=1800), cv2.BFMatcher()
    evidence = []
    for row in manifest['frames']:
        name = Path(row['path']).name
        sampled = official.get(name)
        if sampled is None:
            continue
        frame = row['frame_id']
        reference_index = int(sampled.stem) - 1  # First official ZIP image is 000001.jpg.
        comparison = compare(features(row['path'], sift), features(sampled, sift), matcher)
        accepted = bool(comparison and comparison['homography_inliers'] >= 100
                        and comparison['central_gray_median_absolute_difference'] <= 8
                        and comparison['central_gray_pearson'] >= 0.90 and valid[reference_index])
        evidence.append({
            'frame_id': frame, 'reference_index': reference_index, 'raw_video_index': int(video_frame[reference_index]),
            'official_name': name, 'official_sha256': hashlib.sha256(sampled.read_bytes()).hexdigest(),
            'development_holdout': frame not in train, 'reference_pose_valid': bool(valid[reference_index]),
            'visually_verified': accepted, **(comparison or {}),
        })
    if not evidence:
        raise ValueError('No decoded official images matched A names')
    output = args.prepared / f'{args.report_stem}_pairs.csv'
    pairs = [{'frame_id': row['frame_id'], 'reference_index': row['reference_index']}
             for row in evidence if row['visually_verified'] and not row['development_holdout']]
    with output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=('frame_id', 'reference_index'))
        writer.writeheader()
        writer.writerows(pairs)
    save_json(args.prepared / f'{args.report_stem}_evidence.json', {
        'method': 'same filename, SIFT ratio matching, 640x360 homography RANSAC and central grayscale agreement',
        'source_images': str(args.official_images.resolve()), 'reference_trajectory': str(args.reference_log.resolve()),
        'official_mapping': str(args.mapping.resolve()), 'official_samples': len(video_frame), 'raw_frame_count': video_count,
        'reference_valid_poses': int(valid.sum()), 'visually_verified_train_pairs': len(pairs),
        'evidence_rows': evidence,
    })
    print(f'{len(pairs)} visual training correspondences written to {output}')


if __name__ == '__main__':
    main()
