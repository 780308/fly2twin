"""Bound horizontal clearance between swept robot and observed TSDF in a height slab."""
import numpy as np
from scipy.spatial import cKDTree


def clip_height(vertices, height, sign):
    """Clip one polygon against sign * (z - height) >= 0."""
    clipped = []
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        ia = sign * (a[2] - height) >= 0
        ib = sign * (b[2] - height) >= 0
        if ia:
            clipped.append(a)
        if ia != ib:
            clipped.append(a + (b - a) * ((height - a[2]) / (b[2] - a[2])))
    return np.asarray(clipped)


class HeightSlab:
    def __init__(self, points, faces, bottom, top):
        tri = points[faces].astype("f8")
        lo, hi = np.min(tri[:, :, 2], axis=1), np.max(tri[:, :, 2], axis=1)
        inside = (lo >= bottom) & (hi <= top)
        clipped = list(tri[inside, :, :2])
        for raw in tri[(lo <= top) & (hi >= bottom) & ~inside]:
            poly = clip_height(raw, bottom, +1)
            if len(poly):
                poly = clip_height(poly, top, -1)
            for j in range(1, len(poly) - 1):
                clipped.append(poly[[0, j, j + 1], :2])
        self.tri = np.array(clipped)
        self.centers = self.tri.mean(axis=1)
        self.max_radius = np.max(np.linalg.norm(self.tri - self.centers[:, None, :], axis=2))
        self.index = cKDTree(self.centers)

    def distance(self, pos):
        """Exact distance to closest projected triangle, including edge-on projections."""
        d, nearest = self.index.query(pos)
        # d bounds the distance to nearest triangle (its centroid belongs to it).
        possible = self.index.query_ball_point(pos, d + self.max_radius + 1e-9)
        t = self.tri[possible]
        edges = np.roll(t, -1, axis=1) - t
        delta = pos - t
        signs = edges[:, :, 0]*delta[:, :, 1] - edges[:, :, 1]*delta[:, :, 0]
        # Ignore zero-area projections in the inside test; their edges remain below.
        area = edges[:, 0, 0]*edges[:, 1, 1] - edges[:, 0, 1]*edges[:, 1, 0]
        inside = (np.abs(area) > 1e-14) & ((signs >= -1e-14).all(1) | (signs <= 1e-14).all(1))
        if inside.any():
            return 0.
        length_sq = (edges * edges).sum(2)
        length_sq[length_sq == 0.] = 1.
        frac = np.clip((edges * delta).sum(2) / length_sq, 0., 1.)
        return np.linalg.norm(delta - frac[:, :, None] * edges, axis=2).min()


def slab_audit(slab, xy, robot_radius):
    positions = np.unique(xy, axis=0)
    distances = np.array([slab.distance(p) for p in positions])
    j = np.argmin(distances)
    half_step = .5 * np.linalg.norm(np.diff(xy, axis=0), axis=1).max()
    return {
        "tested_unique_centers":len(positions),
        "worst_center_xy_m":positions[j].tolist(),
        "minimum_sampled_center_to_projected_triangle_m":float(distances[j]),
        "maximum_interpolation_uncertainty_m":float(half_step),
        "swept_disk_radius_m":float(robot_radius),
        "lower_bound_continuous_disk_to_surface_m":float(distances[j] - robot_radius - half_step),
    }
