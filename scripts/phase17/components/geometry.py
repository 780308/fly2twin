"""MeshLoc effective inlier scoring on an existing pinhole pose."""

import math

import numpy as np


def meshloc_hashes(uv, *, width=640, height=480, cx=319.5, cy=239.5):
    """Hash undistorted pixel coordinates with the released 16 px formula."""
    points = np.asarray(uv, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("uv must contain finite (x, y) coordinates in an N x 2 array")
    if min(width, height) < 1 or not math.isfinite(cx) or not math.isfinite(cy):
        raise ValueError("invalid pinhole image dimensions or principal point")
    # Match the C++ int cast (truncate towards zero) and its image-size clamp.
    centered_bins = np.trunc((points - (cx, cy)) / 16.0 + 0.5)
    x, y = np.clip(centered_bins, 0, (width - 1, height - 1)).astype(np.int64).T
    return x + 100_000 * y


def meshloc_score(uv, squared_error, *, width=640, height=480,
                  cx=319.5, cy=239.5, threshold_px=3.0):
    """Count occupied hash bins with squared reprojection error below the gate.

    Supply all PnP correspondences, the fixed-pose residuals, and +inf for
    points that cannot project in front of the camera. The protocol supplies
    the pixel error gate (3 px for Fly2Twin). Greater scores rank first.
    """
    hashes = meshloc_hashes(uv, width=width, height=height, cx=cx, cy=cy)
    error = np.asarray(squared_error, dtype=np.float64)
    if error.shape != hashes.shape or np.any(error < 0.0):
        raise ValueError("squared_error must supply one nonnegative residual per coordinate")
    if not math.isfinite(threshold_px) or threshold_px <= 0:
        raise ValueError("threshold_px must be finite and positive")
    return int(np.unique(hashes[error < threshold_px * threshold_px]).size)
