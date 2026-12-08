"""Train a paired S20 arm with the Week 48 settings and actual update audit."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts/reproduction'))

import cv2
import torch
from fit_scene import inputs, views_from
from recon.gaussian.train import train
from recon.io.export import export_scene
from s20_prepare import checked, identity, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=('S55', 'S80'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.run.resolve() / args.arm
    receipt = read_json(args.report / 'input_receipt.json')
    geometry = read_json(args.report / 'geometry_receipt.json')[args.arm]['initial']
    view = checked(receipt['arms'][args.arm]['views'])
    normalization = checked(receipt['historical_normalization'])
    checked(geometry)
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    records = views_from(root)
    data, image, _, geometry_path = inputs(root, records, 512, 'off', 40_000, read_json(normalization['path']))
    if len(data['points']) != 40_000 or geometry_path != Path(geometry['path']):
        raise ValueError('The registered Gaussian seed count or geometry input changed')
    for name in ('train', 'export', 'fuse'):
        (root / name).mkdir()
    shutil.copyfile(geometry_path, root / 'fuse/initial.npz')
    settings = dict(steps=2000, seed=42, scale_densification=True, depth_lambda=.1,
                    aniso_lambda=.1, audit_updates=True)
    write_json(root / 'train/run_identity.json', dict(
        settings=settings, executable=sys.executable,
        git_sha=subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
        views=view, geometry=geometry, normalization=normalization, actual_seeds=len(data['points']),
        code=[identity(path) for path in (Path(__file__), REPO / 'scripts/reproduction/fit_scene.py',
              *(REPO / 'recon/gaussian').glob('*.py'), REPO / 'recon/io/export.py', REPO / 'recon/geometry/transforms.py')],
        gpu=dict(name=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0)),
    ))
    train(data, root / 'train', None, image, settings)
    export_scene(root, root / 'export', data, name=f'S20 outdoor1 {args.arm}', subtitle='Phase IV')


if __name__ == '__main__':
    main()
