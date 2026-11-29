"""Compare appearance and projected opacity inside and outside the S20 training interval."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from fit_scene import inputs, load_export, score, views_from
from recon.gaussian.render import render
from recon.io.common import dump


@torch.no_grad()
def inspect(root):
    records = views_from(root)
    train_config = json.loads((root / 'train/config.json').read_text())
    identity = json.loads((root / 'train/run_identity.json').read_text())
    data, image, domain, _ = inputs(root, records, train_config['resolution'][0], identity['arm'],
                                   identity['seed_cap'], train_config)
    model = load_export(root / 'export/gaussians.ply', data['center'], data['meters_per_unit'])
    train_indices = data['train_indices']
    centers = data['c2w_m'][:, :3, 3]
    width, height = data['width'], data['height']
    rows = []
    for i, view in enumerate(records):
        fid = view['id']
        if view['split'] == 'train' and fid not in (962, 992, 1017, 1032):
            continue
        distances = np.linalg.norm(centers[train_indices] - centers[i], axis=1)
        rgb, alpha, _ = render(model, data['c2w'][i:i + 1], data['K'][i:i + 1], width, height)
        rgb = rgb[0].clamp(0, 1).cpu().numpy()
        valid = domain(i, width, height)
        alpha = alpha[0, :, :, 0].cpu().numpy()
        psnr, ssim, _ = score(rgb, image(fid, width, height).astype(np.float32) / 255, valid)
        rows.append(dict(id=fid, split=view['split'], psnr=psnr, ssim=ssim,
                         nearest_train_id=records[train_indices[distances.argmin()]]['id'],
                         camera_distance_scene_units=float(distances.min()),
                         valid_pixels=int(valid.sum()), alpha_above_half=float((alpha[valid] > .5).mean())))
    dump(root / 'evaluation/support.json', dict(views=rows, units='historical normalized SfM scene_unit',
        model='export/gaussians.ply', alpha='Fraction of valid pixels with accumulated Gaussian opacity > 0.5'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    cv2.setNumThreads(1)
    inspect(parser.parse_args().root.resolve())
