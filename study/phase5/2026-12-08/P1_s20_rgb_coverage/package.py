"""Package local fixed-view evidence and the existing offline Gaussian/point viewer."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from evaluate import model_root
from prepare import HERE, REPO, identity, read_json, write_json
from s20_diagnostics import render_points


def read_metrics(folder):
    with (folder / 'roi.csv').open() as source:
        rois = {row['frame']: row for row in csv.DictReader(source)}
    with (folder / 'per_view.csv').open() as source:
        return [dict(frame=int(row['frame']), psnr=float(row['psnr']), ssim=float(row['ssim']),
                     lpips_alex=float(row['lpips_alex']),
                     roi={key: cast(rois[row['frame']][key]) for key, cast in (
                         ('roi', str), ('valid_pixels', int), ('rgb_mae', float))}) for row in csv.DictReader(source)]


def projection_depth(root, output):
    with np.load(root / 'fuse/initial.npz', allow_pickle=False) as cloud:
        points, colors = cloud['points'], cloud['colors']
    near, far = .015, .25
    for camera in read_json(root / 'input/views.json'):
        if camera['split'] != 'test':
            continue
        intrinsics = np.asarray(camera['K']).copy()
        intrinsics[:2] /= 2
        z, _ = render_points(points, colors, np.asarray(camera['c2w']), intrinsics, (512, 512))
        mask = cv2.imread(camera['mask'], cv2.IMREAD_GRAYSCALE)[::2, ::2] > 0
        valid = np.isfinite(z) & mask
        values = np.zeros(z.shape, dtype=np.uint8)
        values[valid] = np.rint(255 * np.clip((z[valid] - near) / (far - near), 0, 1)).astype(np.uint8)
        image = cv2.applyColorMap(values, cv2.COLORMAP_VIRIDIS)
        image[~valid] = 0
        path = output / f'{camera["id"]}_depth.png'
        if not cv2.imwrite(str(path), image):
            raise OSError(f'Could not save {path}')


def package(run):
    site = run / 'review'
    site.mkdir()
    shutil.copyfile(HERE / 'index.html', site / 'index.html')
    shutil.copyfile(REPO / 'scripts/reproduction/round2_serve.py', site / 'serve.py')
    shutil.copytree(REPO / 'viewer', site / 'viewer', ignore=shutil.ignore_patterns('node_modules', '*.map'))
    export = site / 'A2/export'
    export.mkdir(parents=True)
    for name in ('scene.json', 'cameras.npz', 'gaussians.ply', 'cloud.ply', 'preview.splat'):
        shutil.copyfile(run / 'A2_s42/export' / name, export / name)
    shutil.copyfile(run / 'paired_walkthrough.mp4', site / 'paired_walkthrough.mp4')
    by_arm = {}
    for arm in ('A0_s42', 'A1_s42', 'A2_s42'):
        fixed = run / arm / 'fixed'
        evidence = site / 'fixed' / arm
        evidence.mkdir(parents=True)
        for path in fixed.glob('*.png'):
            shutil.copyfile(path, evidence / path.name)
        projection_depth(model_root(run, arm), evidence)
        by_arm[arm] = read_metrics(fixed)
    (site / 'review_data.js').write_text('const reviewData = ' + json.dumps(by_arm, ensure_ascii=False) + ';\n')
    proof = []
    for path in sorted(site.rglob('*')):
        if path.is_file():
            proof.append(identity(path))
    write_json(run / 'review_receipt.json', dict(entry=identity(site / 'index.html'), assets=proof))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    package(parser.parse_args().run.resolve())
