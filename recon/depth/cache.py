# SPDX-License-Identifier: Apache-2.0
"""Import frozen predicted depth windows and validate their explicit frame ownership."""
from pathlib import Path
import re

import numpy as np

from recon.io.common import load_json


def window_table(folder):
    table = load_json(Path(folder) / 'windows.json')
    rows = table.get('windows') if isinstance(table, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f'{folder}/windows.json needs a nonempty windows array')
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not all(k in row for k in ('id', 'idx', 'new')):
            raise ValueError(f'Invalid window entry: {row!r}')
        window = row['id']
        if not isinstance(window, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', window) or window in seen:
            raise ValueError(f'Invalid or duplicate depth window id: {window!r}')
        seen.add(window)
        for key in ('idx', 'new'):
            values = row[key]
            if not isinstance(values, list) or any(type(v) is not int for v in values):
                raise ValueError(f'Depth window {window} {key} needs integer frame IDs')
        if not row['idx']:
            raise ValueError(f'Depth window {window} idx is empty')
    return rows


def prediction_files(folder):
    yield folder / 'windows.json'
    for row in window_table(folder):
        yield folder / row['id'] / 'prediction.npz'


def iter_windows(folder, ids, width=512, height=288):
    folder = Path(folder)
    windows = window_table(folder)
    if sorted(f for win in windows for f in win['new']) != ids.tolist():
        raise ValueError('Every keyframe must have exactly one Omega new-owner window; compare windows.json with prepared frame IDs')
    for win in windows:
        idx, new = np.asarray(win['idx'], dtype=np.int64), np.asarray(win['new'], dtype=np.int64)
        path = folder / win['id'] / 'prediction.npz'
        try:
            with np.load(path, allow_pickle=False) as z:
                depth, conf, E = z['depth'], z['depth_conf'], z['extrinsic'].astype(np.float64)
                if 'frame_ids' in z and not np.array_equal(z['frame_ids'], idx):
                    raise ValueError(f'frame_ids differ from the window table ({idx.tolist()})')
        except (OSError, KeyError, ValueError) as exc:
            raise ValueError(f'Cannot load depth window {win["id"]} ({path}): {exc}') from exc
        if (depth.shape != (len(idx), height, width, 1) or conf.shape != (len(idx), height, width)
                or E.shape != (len(idx), 3, 4) or depth.dtype.kind not in 'fiu' or conf.dtype.kind not in 'fiu'
                or not np.isfinite(depth).all()
                or not np.isfinite(conf).all() or not np.isfinite(E).all()
                or np.any(np.diff(idx) <= 0) or not np.isin(idx, ids).all()
                or not np.isin(new, idx).all()):
            raise ValueError(f'Invalid prediction/window {path}; verify shape, finite values and frame IDs {idx.tolist()}')
        rotations = E[:, :, :3].transpose(0, 2, 1)
        if not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-3) or not np.allclose(
                np.linalg.det(rotations), 1, atol=1e-3):
            raise ValueError(f'Invalid extrinsic rotations in {path}; use proper w2c rotations')
        centers = -np.einsum('nij,nj->ni', rotations, E[:, :, 3])
        yield dict(id=win['id'], idx=idx, new=new, vc=centers, vR=rotations,
                   depth=depth[..., 0], conf=conf)


def load_windows(folder, ids, width=512, height=288):
    return list(iter_windows(folder, ids, width, height))
