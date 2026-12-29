"""InLoc-inspired post-render scoring with VLFeat's native PHOW operations."""

from dataclasses import dataclass
import ctypes
from pathlib import Path

import cv2
import numpy as np


_DOWNSAMPLE = 8
# Antialiased bicubic kernel at 1/8 scale, evaluated around a half-pixel.
_distance = np.abs(np.arange(-15.5, 16.0) / _DOWNSAMPLE)
_CUBIC = np.where(_distance < 1.0,
                  (1.5 * _distance - 2.5) * _distance**2 + 1.0,
                  ((-0.5 * _distance + 2.5) * _distance - 4.0) * _distance + 2.0)
_CUBIC /= _CUBIC.sum()
_LOW_COORDINATES = slice(_DOWNSAMPLE // 2, None, _DOWNSAMPLE)
_GRAY_WEIGHTS = (0.298936021293775, 0.587043074451121, 0.114020904255103)


@dataclass(frozen=True)
class InLocQuery:
    rgb_shape: tuple
    gray: np.ndarray


@dataclass(frozen=True)
class InLocScore:
    median_distance: float | None
    reciprocal: float | None
    valid_centers: int
    occupied_tiles: int
    projected_pixels: int
    distances: np.ndarray
    centers_xy: np.ndarray
    reason: str


def _rgb(image):
    rgb = np.asarray(image)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("expected an H x W x 3 uint8 RGB image")
    if min(rgb.shape[:2]) < 8 or any(length % _DOWNSAMPLE for length in rgb.shape[:2]):
        raise ValueError("image dimensions must be positive multiples of 8")
    return rgb


def _decimate(image):
    filtered = cv2.sepFilter2D(image, cv2.CV_64F, _CUBIC, _CUBIC,
                              borderType=cv2.BORDER_REFLECT)
    return filtered[_LOW_COORDINATES, _LOW_COORDINATES]


def _gray(rgb):
    rgb_uint = np.floor(np.clip(rgb, 0.0, 255.0) + 0.5)
    return np.floor(np.einsum("hwc,c->hw", rgb_uint, _GRAY_WEIGHTS) + 0.5)


def _normalize(gray, valid):
    pixels = gray[valid]
    if pixels.size < 2:
        return None
    mean = pixels.mean()
    stddev = pixels.std(ddof=1)
    if not stddev > 0.0:
        return None
    normalized = np.zeros_like(gray, dtype=np.float32)
    normalized[valid] = (pixels - mean) / stddev
    return normalized


def _rootsift(descriptors):
    des = descriptors.astype(np.float32)
    return np.sqrt(des / (des.sum(axis=1, keepdims=True) + np.float32(1e-12)))


class InLocScorer:
    """Use the explicitly supplied, isolated VLFeat bridge shared object."""

    def __init__(self, library_path):
        self._library = ctypes.CDLL(str(Path(library_path).resolve(strict=True)))
        self._phow = self._library.phase17_phow
        self._phow.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="F_CONTIGUOUS"),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=2, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags="C_CONTIGUOUS"),
        ]
        self._phow.restype = ctypes.c_int

    @staticmethod
    def prepare(rgb):
        """Prepare the 1/8-scale grayscale query for multiple candidate renders."""
        image = _rgb(rgb)
        return InLocQuery(image.shape, _gray(_decimate(image)))

    def _describe(self, normalized):
        h, w = normalized.shape
        if min(h, w) < 25:
            return np.empty((0, 2), dtype=np.int32), np.empty((0, 128), dtype=np.uint8)
        capacity = ((h - 25) // 4 + 1) * ((w - 25) // 4 + 1)
        centers = np.empty((capacity, 2), dtype=np.int32)
        descriptors = np.empty((capacity, 128), dtype=np.uint8)
        count = self._phow(np.asfortranarray(normalized), h, w, capacity, centers, descriptors)
        if count != capacity:
            raise RuntimeError(f"VLFeat emitted {count} centers, expected {capacity}")
        return centers, descriptors

    def score(self, prepared_query, render_rgb, hit):
        """Score an A first-hit render. Lower finite distance is preferred.

        The caller supplies the conservative evidence gate and B0 tie-break.
        Validity covers PHOW centers, matching InLoc. Distances are retained
        in VLFeat center order and center coordinates are 0-based at 1/8 scale.
        """
        render = _rgb(render_rgb)
        hit = np.asarray(hit)
        if render.shape != prepared_query.rgb_shape or hit.shape != render.shape[:2] or hit.dtype != np.bool_:
            raise ValueError("render RGB and boolean hit mask must align with the prepared query")
        valid = hit[_LOW_COORDINATES, _LOW_COORDINATES]
        projected = int(valid.sum())
        distances = np.empty(0, dtype=np.float32)
        centers = np.empty((0, 2), dtype=np.int32)
        if projected == 0:
            return InLocScore(None, 0.0, 0, 0, projected, distances, centers, "NO_PROJECTED_PIXELS")

        query_normalized = _normalize(prepared_query.gray, valid)
        if query_normalized is None:
            return InLocScore(None, None, 0, 0, projected, distances, centers, "DEGENERATE_QUERY")
        if hit.all():
            synth_rgb = _decimate(render)
        else:
            weights = _decimate(hit.astype(np.float64))
            weighted_rgb = _decimate(render * hit[..., None])
            synth_rgb = render[_LOW_COORDINATES, _LOW_COORDINATES].astype(np.float64)
            np.divide(weighted_rgb, weights[..., None], out=synth_rgb,
                      where=(valid & (weights > 1e-6))[..., None])
        synth_normalized = _normalize(_gray(synth_rgb), valid)
        if synth_normalized is None:
            return InLocScore(None, None, 0, 0, projected, distances, centers, "DEGENERATE_SYNTHESIS")

        candidates, query_descriptors = self._describe(query_normalized)
        chosen = valid[candidates[:, 1], candidates[:, 0]]
        centers = candidates[chosen]
        if not len(centers):
            return InLocScore(None, None, 0, 0, projected, distances, centers, "NO_VALID_CENTERS")
        _, synth_descriptors = self._describe(synth_normalized)
        delta = _rootsift(query_descriptors[chosen]) - _rootsift(synth_descriptors[chosen])
        distances = np.sqrt(np.sum(delta * delta, axis=1))
        median = float(np.median(distances))
        h, w = valid.shape
        division = (centers * 4) // (w, h)
        tiles = np.unique(division[:, 0] + 4 * division[:, 1]).size
        return InLocScore(median, 1.0 / median if median != 0.0 else float("inf"),
                          len(centers), int(tiles), projected, distances, centers, "OK")
