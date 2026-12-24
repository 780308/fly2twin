"""Training-only camera and RGB-D binding for the Phase XIV H2 worker."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from scripts.phase9.visual.input_data import Survey
from scripts.phase10.training import uniform_seed
from scripts.phase10.training.inputs import HEIGHT, WIDTH
from scripts.phase12.model_training import INIT_SEED
from scripts.phase12.runtime import read, sha, write

CALIBRATION = np.array([[420., 0., 319.5], [0., 420., 239.5], [0., 0., 1.]])
BUILD_SCHEMA = "fly2twin.phase13.build.v1"
COUNT = 362
ARRAYS = ("rgb.npy", "depth.npy", "mask.npy")


def open_training(build, raw):
    path = build / "survey"
    spec = read(path / "protocol.json")
    if (spec["schema"] != BUILD_SCHEMA or spec["scene"] != "icl" or spec["raw_tables"] != []
            or spec["depth_png_units_per_m"] != 5000 or spec["depth_range_m"] != [.5, 6.]):
        raise ValueError("Expected the locked Phase XIV ICL training survey and optical depth calibration")
    survey = Survey(path, spec)
    if (len(survey.train) != COUNT or not np.array_equal(survey.K, CALIBRATION)
            or not np.array_equal(survey.world_from_mocap, np.eye(4))):
        raise ValueError("Expected all 362 fixed-calibration training pairs in the shared world")
    if not all(np.allclose(poses[:, 3], [0., 0., 0., 1.], atol=1e-8, rtol=0)
               for poses in (survey.rgb_poses, survey.depth_poses)):
        raise ValueError("Nonhomogeneous training pose")
    survey.root = raw.resolve(strict=True)
    manifest = path / "raw_inputs.sha256"
    manifest_sha = sha(manifest)
    if manifest_sha != spec["raw_manifest_sha256"] or manifest_sha != spec["frozen_survey_sha256"][manifest.name]:
        raise ValueError("Training raw manifest does not match the survey")
    entries = [line.split("  ", 1) for line in manifest.read_text().splitlines()]
    raw_files = {name: expected for expected, name in entries}
    used = [row[stream] for row in survey.rows for stream in ("rgb", "depth")]
    if len(set(used)) != 2 * COUNT or set(used) != raw_files.keys() or len(entries) != len(used):
        raise ValueError("Training raw manifest must bind exactly one RGB and one depth per locked camera")
    for name in used:
        relative = Path(name)
        if (relative.is_absolute() or ".." in relative.parts
                or not (survey.root / relative).resolve(strict=True).is_relative_to(survey.root)):
            raise ValueError(f"Training image escapes the isolated raw input: {name}")
    return survey, raw_files


def verify_raw(survey, raw_files, indices=None):
    frames = survey.train if indices is None else indices
    for i in frames:
        for stream in ("rgb", "depth"):
            name = survey.rows[i][stream]
            if sha(survey.root / name) != raw_files[name]:
                raise ValueError(f"Training observation digest changed: {name}")


def build_cache(survey, raw_files, folder):
    """Keep RGB and the original validity mask even when a frame has no depth."""
    start = perf_counter()
    folder.mkdir()
    shape = (len(survey.train), HEIGHT, WIDTH)
    rgb = np.lib.format.open_memmap(folder / "rgb.npy", mode="w+", dtype=np.uint8, shape=(*shape, 3))
    depth = np.lib.format.open_memmap(folder / "depth.npy", mode="w+", dtype=np.float32, shape=shape)
    mask = np.lib.format.open_memmap(folder / "mask.npy", mode="w+", dtype=np.bool_, shape=shape)
    cv2.setNumThreads(1)

    def frame(i):
        verify_raw(survey, raw_files, (i,))
        z, valid = survey.registered_depth(i, WIDTH, HEIGHT)
        rgb[i] = survey.rgb(i, WIDTH, HEIGHT)
        depth[i] = z
        mask[i] = valid
        return int(valid.sum())

    with ThreadPoolExecutor(max_workers=4) as workers:
        support = list(workers.map(frame, map(int, survey.train)))
    for array in (rgb, depth, mask):
        array.flush()
    write(folder / "receipt.json", {
        "resolution": [WIDTH, HEIGHT], "frames": survey.train.tolist(), "K_native": survey.K.tolist(),
        "survey_protocol_sha256": sha(survey.path / "protocol.json"),
        "source_cameras_sha256": sha(survey.path / "survey.npz"),
        "raw_manifest_sha256": survey.config["raw_manifest_sha256"],
        "raw_inputs_sha256": {str(i): {key: raw_files[row[key]] for key in ("rgb", "depth")}
                              for i, row in enumerate(survey.rows)},
        "arrays_sha256": {name: sha(folder / name) for name in ARRAYS},
        "registered_depth_pixels": support, "rgb_only_frames": [i for i, n in enumerate(support) if n == 0],
        "single_depth_pixel_frames": [i for i, n in enumerate(support) if n == 1],
        "seconds": perf_counter() - start,
    })


def build_seed(survey, raw_files, output):
    if any(output.iterdir()):
        raise ValueError("Seed output must be an empty, dedicated directory")
    start = perf_counter()
    with TemporaryDirectory(prefix=".seed-", dir=output) as scratch:
        scratch = Path(scratch)
        cache = scratch / "cache"
        build_cache(survey, raw_files, cache)
        initializer = scratch / "H2.npz"
        uniform_seed.run(cache, initializer, INIT_SEED, survey=survey)
        for path in (cache, initializer, initializer.with_suffix(".json")):
            path.rename(output / path.name)
    cache, identity = check_seed(survey, output)
    write(output / "receipt.json", {
        **identity, "training_count": len(survey.train), "seconds": perf_counter() - start,
        "rgb_only_frames": cache["rgb_only_frames"], "single_depth_pixel_frames": cache["single_depth_pixel_frames"],
        "registered_depth_pixels": cache["registered_depth_pixels"],
    })


def check_seed(survey, seed, *, verify_arrays=True):
    cache_path = seed / "cache/receipt.json"
    init_path = seed / "H2.json"
    cache_sha, init_sha = sha(cache_path), sha(seed / "H2.npz")
    cache, initializer = read(cache_path), read(init_path)
    protocol_sha, cameras_sha = sha(survey.path / "protocol.json"), sha(survey.path / "survey.npz")
    if (cache["survey_protocol_sha256"] != protocol_sha or cache["source_cameras_sha256"] != cameras_sha
            or cache["raw_manifest_sha256"] != survey.config["raw_manifest_sha256"]
            or cache["frames"] != survey.train.tolist()
            or len(cache["registered_depth_pixels"]) != len(survey.train)
            or not all(isinstance(n, int) and 0 <= n <= WIDTH * HEIGHT for n in cache["registered_depth_pixels"])):
        raise ValueError("Seed cache belongs to a different build or has an invalid depth support table")
    if (initializer["seed"] != INIT_SEED or initializer["voxel_width_m"] != uniform_seed.VOXEL_M
            or initializer["point_count"] != uniform_seed.COUNT or initializer["train_frames"] != survey.train.tolist()
            or initializer["cache_receipt_sha256"] != cache_sha or initializer["output_sha256"] != init_sha):
        raise ValueError("Seed initializer differs from the fixed H2 inputs")
    if verify_arrays:
        if set(cache["arrays_sha256"]) != set(ARRAYS):
            raise ValueError("Unexpected training cache arrays")
        for name, expected in cache["arrays_sha256"].items():
            if sha(seed / "cache" / name) != expected:
                raise ValueError(f"Training array changed since caching: {name}")
    return cache, {"cache_receipt_sha256": cache_sha, "initializer_sha256": init_sha,
                   "initializer_receipt_sha256": sha(init_path), "survey_protocol_sha256": protocol_sha,
                   "source_cameras_sha256": cameras_sha, "raw_manifest_sha256": cache["raw_manifest_sha256"]}
