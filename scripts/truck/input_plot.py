#!/usr/bin/env python3
"""Plot the camera sequence and local sparse reconstruction in prepared coordinates."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prepared', type=Path)
    args = parser.parse_args()
    archive = args.prepared / 'cameras.npz'
    selection = json.loads((args.prepared / 'selection.json').read_text())
    with np.load(archive, allow_pickle=False) as camera:
        center = camera['c2w'][:, :3, 3]
        forward = camera['c2w'][:, :3, 2]
        points = camera['points']
        colors = camera['colors']
    lo, hi = center.min(axis=0) - 0.6, center.max(axis=0) + 0.6
    local = np.flatnonzero(((points >= lo) & (points <= hi)).all(axis=1))
    sampled = local[np.linspace(0, len(local) - 1, min(20000, len(local))).astype(int)]
    figure, panels = plt.subplots(1, 2, figsize=(11.8, 5.7), constrained_layout=True)
    train, holdout = selection['train_indices'], selection['test_indices']
    for panel, (x, y) in zip(panels, ((0, 2), (0, 1))):
        panel.scatter(points[sampled, x], points[sampled, y], s=1.5, c=colors[sampled], alpha=0.38,
                      rasterized=True, linewidths=0, label='Local sparse points')
        panel.plot(center[:, x], center[:, y], c='0.45', lw=0.65, alpha=0.72, label='Frame order')
        panel.scatter(center[train, x], center[train, y], s=9, c='#147e77', label='Training camera')
        panel.scatter(center[holdout, x], center[holdout, y], s=17, c='#e77631', label='Development camera')
        arrow = slice(0, len(center), 10)
        panel.quiver(center[arrow, x], center[arrow, y], forward[arrow, x], forward[arrow, y],
                     angles='xy', scale_units='xy', scale=2.8, color='#17365c', alpha=0.6,
                     width=0.0026, label='Optical forward')
        for index, label in ((0, 'first'), (-1, 'last')):
            panel.annotate(label, (center[index, x], center[index, y]), xytext=(4, 5),
                           textcoords='offset points', fontsize=9)
        panel.set(xlabel=f'{"XYZ"[x]} (work units)', ylabel=f'{"XYZ"[y]} (work units)',
                  xlim=(lo[x], hi[x]), ylim=(lo[y], hi[y]), aspect='equal')
        panel.grid(alpha=0.22)
    panels[0].legend(loc='lower left', fontsize=8)
    figure.suptitle('Truck cameras and sparse points near the camera trajectory')
    figure.savefig(args.prepared / 'camera_trajectory.png', dpi=170)


if __name__ == '__main__':
    main()
