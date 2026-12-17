"""Deterministic four-block RANSAC for the TUM floor in the registered depth frame.

Under parallel early stopping a faster thread sees more hypotheses. Preserve the
seed and the four contiguous blocks, process one sample from each in turn, and
refit the chosen plane on its entire support. No stored plane or inlier list.
"""
import math
import numpy as np


def refit(points):
    # Use sequential sums so reductions cannot change when BLAS threads change.
    centroid = np.cumsum(points, axis=0)[-1] / len(points)
    x, y, z = (points - centroid).T
    xx, xy, xz, yy, yz, zz = (np.cumsum(a)[-1] for a in (x*x, x*y, x*z, y*y, y*z, z*z))
    minors = [yy*zz-yz*yz, xx*zz-xz*xz, xx*yy-xy*xy]
    adjugate = np.array([[minors[0], xz*yz-xy*zz, xy*yz-xz*yy],
                         [xz*yz-xy*zz, minors[1], xy*xz-yz*xx],
                         [xy*yz-xz*yy, xy*xz-yz*xx, minors[2]]])
    abc = adjugate[np.argmax(minors)]
    abc /= math.sqrt(sum(abc*abc))
    return np.r_[abc, -sum(abc*centroid)]


class FloorPlanes:
    def __init__(self):
        self.rng = np.random.RandomState(42)
        self.rounds = []

    def __call__(self, points):
        count = len(points)
        # Three distinct indices per sample, from the same MT19937 uint32 stream.
        ids = self.rng.randint(0, 2**32, size=(3000, 3), dtype=np.uint32) % count
        if np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
            raise ValueError("Unexpected duplicate RANSAC sample on the frozen depth roster")
        samples = points[ids]
        normals = np.cross(samples[:, 1]-samples[:, 0], samples[:, 2]-samples[:, 0])
        length = np.linalg.norm(normals, axis=1)
        normals /= np.where(length > 0, length, 1)[:, None]
        offsets = -np.sum(normals*samples[:, 0], axis=1)
        # Preserve the original confidence, threshold, sample budget and selection
        # rule. Iteration order is independent of CPU scheduling or open tracing.
        limit = 3000
        best = (0, -math.inf)
        selected = None
        tested = 0
        for index in np.arange(3000).reshape(4, -1).T.ravel():
            if tested > limit:
                break
            if length[index] == 0:
                continue
            distances = np.abs(points @ normals[index] + offsets[index])
            mask = distances < .025
            n = np.count_nonzero(mask)
            tested += 1
            if n < max(3, best[0]):
                continue
            score = (n, -float(np.mean(distances[mask]**2)))
            if score > best:
                best, selected, winner = score, np.flatnonzero(mask), int(index)
                if n == count:
                    break
                limit = min(3000, math.log(1-.99999999) / math.log1p(-(n/count)**3))
        if selected is None:
            raise ValueError("No supported plane in the registered depth samples")
        plane = refit(points[selected])
        self.rounds.append({"points": count, "tested": tested, "winning_index": winner,
                            "support": len(selected), "plane": plane.tolist()})
        return plane, selected
