"""Cache the frozen training pixels as native 640×480 arrays."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import argparse

import cv2
import numpy as np

from recon.io.common import dump
from .inputs import HEIGHT, SEED_POINTS, WIDTH, old_survey, read
from scripts.phase9.visual.input_data import digest


def build(output, *, survey=None):
    if (output / "receipt.json").exists():
        return
    started = perf_counter()
    cv2.setNumThreads(1)
    historical = survey is None
    if historical:
        survey = old_survey()
    output.mkdir(parents=True, exist_ok=True)
    height, width = HEIGHT, WIDTH
    count = len(survey.train)
    shape = (count, height, width)
    rgb = np.lib.format.open_memmap(output / "rgb.npy", mode="w+", dtype=np.uint8, shape=(*shape, 3))
    depth = np.lib.format.open_memmap(output / "depth.npy", mode="w+", dtype=np.float32, shape=shape)
    mask = np.lib.format.open_memmap(output / "mask.npy", mode="w+", dtype=np.bool_, shape=shape)
    if historical and digest(SEED_POINTS) != read(SEED_POINTS.parent / "initialization.json")["initial_sha256"]["T2"]:
        raise ValueError("Changed Phase IX metric initialization")

    def frame(i):
        index = int(survey.train[i])
        z, valid = survey.registered_depth(index, width, height)
        if valid.sum() < 2:
            raise ValueError(f"Training frame {index} has no usable Kinect depth")
        rgb[i] = survey.rgb(index, width, height)
        depth[i] = z
        mask[i] = valid
        return {key: digest(survey.root / survey.rows[index][key]) for key in ("rgb", "depth")}

    with ThreadPoolExecutor(max_workers=4) as workers:
        raw_hashes = list(workers.map(frame, range(count)))
    for array in (rgb, depth, mask):
        array.flush()
    dump(output / "receipt.json", {
        "resolution": [width, height], "frames": survey.train.tolist(),
        "K_native": survey.K.tolist(), "raw_inputs_sha256": dict(zip(map(str, survey.train), raw_hashes)),
        "arrays_sha256": {name: digest(output / name) for name in ("rgb.npy", "depth.npy", "mask.npy")},
        **({"seed_xyz_rgb_sha256": digest(SEED_POINTS)} if historical else {
            "survey_protocol_sha256": digest(survey.path / "protocol.json"),
            "source_cameras_sha256": digest(survey.path / "survey.npz"),
        }),
        "seconds": perf_counter() - started,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
