"""Replay the Phase IV training and export entry points on the frozen P1 manifests."""
import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / 'scripts/reproduction'))
from fit_scene import inputs, views_from
from recon.gaussian.train import train
from recon.io.export import export_scene
from s20_prepare import checked, identity, read_json, write_json


def fit(run, arm):
    receipt = read_json(run / 'input_receipt.json')
    old = receipt['historical_inputs']['S80']
    historic_views = read_json(checked(old['views'])['path'])
    rules = checked(receipt['experiment_design'])
    a2 = run / 'A2_s42'
    root = run / arm
    selected = {index for region in receipt['candidates'].values() for index in region['selected']}
    if not selected:
        raise ValueError('No legal RGB intervention; A2 training cannot run')
    seed = int(arm[-2:])
    if arm in ('A0_s43', 'A2_s43'):
        (root / 'input').mkdir(parents=True)
        source = (a2 / 'input') if arm == 'A2_s43' else Path(old['views']['path']).parent
        for name in ('views.json', 'selection.json'):
            shutil.copyfile(source / name, root / 'input' / name)
    records = views_from(root)
    original = [record for record in records if record['id'] not in selected]
    historic = {view['id']: view for view in historic_views}
    if {view['id']: view for view in original} != historic:
        raise ValueError('Historical camera, RGB, mask or depth changed')
    if arm.startswith('A2'):
        actual = {view['id'] for view in records if view['id'] not in historic}
        if actual != selected or any(view['depth'] is not None for view in records if view['id'] in selected):
            raise ValueError('RGB-only comparison has different candidate IDs or nonempty candidate depth')
    initial = (identity(root / 'geometry/off/initial.npz') if arm.startswith('A3') else checked(old['initial']))
    (root / 'geometry/off').mkdir(parents=True, exist_ok=True)
    init_path = root / 'geometry/off/initial.npz'
    if not init_path.exists():
        init_path.symlink_to(initial['path'])

    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    normalization = checked(receipt['historical_normalization'])
    data, image, _, geometry_path = inputs(root, records, 512, 'off', 40_000, read_json(normalization['path']))
    assert len(data['points']) == 40_000 and identity(geometry_path) == initial
    if arm.startswith('A2'):
        for index, view in enumerate(records):
            if view['id'] in selected:
                _, valid = data['external_prior'](index, 512, 512)
                assert valid.dtype == np.bool_ and not valid.any()
    for name in ('train', 'export', 'fuse'):
        (root / name).mkdir()
    shutil.copyfile(geometry_path, root / 'fuse/initial.npz')
    settings = dict(steps=2000, seed=seed, scale_densification=True, depth_lambda=.1,
                    aniso_lambda=.1, audit_updates=True)
    code = [Path(__file__), REPO / 'scripts/reproduction/fit_scene.py', REPO / 'recon/io/export.py',
            REPO / 'recon/geometry/transforms.py', *(REPO / 'recon/gaussian').glob('*.py')]
    write_json(root / 'train/run_identity.json', dict(
        rules=rules, settings=settings, executable=sys.executable,
        git_sha=subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
        views=identity(root / 'input/views.json'), geometry=initial, normalization=normalization,
        actual_seeds=len(data['points']), initialization_sha256={
            key: hashlib.sha256(data[key].tobytes()).hexdigest() for key in ('points', 'colors')},
        code=[identity(path) for path in code],
        historical_train_code=read_json(Path(old['train_config']['path']).with_name('run_identity.json'))['code'],
        gpu=dict(name=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0)),
    ))
    train(data, root / 'train', None, image, settings)
    config = read_json(root / 'train/config.json')
    historical = read_json(old['train_config']['path'])
    expected = dict(historical, seed=seed, training_settings=settings)
    if config != expected:
        raise ValueError(f'Training parity failed for fields {[k for k in expected if config.get(k) != expected[k]]}')
    export_scene(root, root / 'export', data, name=f'S20 outdoor1 {arm}', subtitle='Phase V')
    depths = read_json(root / 'train/prior_pixels.json')
    visits = np.load(root / 'train/frame_sequence.npy', allow_pickle=False)
    rgb_only_ids = {int(index) for index, count in depths.items() if not count}
    if arm.startswith('A2') and rgb_only_ids != selected:
        raise ValueError('Unexpected set of RGB-only frames in actual updates')
    original_updates = int((~np.isin(visits, list(selected))).sum())
    depth_updates = int(sum(depths[str(index)] >= 2 for index in visits))
    write_json(root / 'train/exposures.json', dict(
        old_rgb_steps=original_updates, new_rgb_steps=len(visits) - original_updates,
        depth_loss_eligible_steps=depth_updates, total_updates=len(visits),
        rgb_only_frame_ids=sorted(rgb_only_ids), train_prior_valid_pixels=sum(depths.values()),
        per_frame_updates={str(index): int((visits == index).sum()) for index in sorted(set(visits))},
        input_geometry=initial, export_cloud=identity(root / 'export/cloud.ply'),
    ))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=('A2_s42', 'A0_s43', 'A2_s43', 'A3_s42', 'A3_s43'))
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    fit(args.run.resolve(), args.arm)
