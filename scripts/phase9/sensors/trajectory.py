"""Orientation-preserving similarity fit from camera centres (row-vector interface)."""
import numpy as np


def similarity(source, target):
    x = source - source.mean(axis=0)
    y = target - target.mean(axis=0)
    u, sigma, vt = np.linalg.svd(x.T @ y)
    sign = np.sign(np.linalg.det(u @ vt))
    rotation = (vt.T * [1, 1, sign]) @ u.T
    scale = float(sigma @ [1, 1, sign] / np.square(x).sum())
    translation = target.mean(axis=0) - scale * rotation @ source.mean(axis=0)
    return scale, rotation, translation
