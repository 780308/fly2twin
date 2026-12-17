"""Produce full-resolution training photographs and new full-SH3 source views."""

import shutil
from time import perf_counter

import cv2
import numpy as np

from recon.io.common import dump
from scripts.phase9.visual.input_data import digest

from .appearance import open_layout, open_survey, read_json, read_rgb, write_rgb


def source_file(folder, arm, frame):
    return folder / arm / f"{frame:03d}.png"


def tile_pixels(image, width, height):
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def bordered(image):
    return cv2.copyMakeBorder(image, 2, 2, 2, 2, cv2.BORDER_REPLICATE)


def build_sources(run, raw):
    import gsplat
    import torch

    from scripts.phase9.visual.render_views import gaussian_renderer
    from scripts.phase10.display.layout import tile

    start = perf_counter()
    survey = open_survey(run, raw)
    layout = open_layout(run, survey)
    export = run / "train/model/export"
    model = export / "gaussians.ply"
    scene_path = export / "scene.json"
    scene = read_json(scene_path)
    identity_path = export.parent / "identity.json"
    identity = read_json(identity_path)
    if (scene["preferred_model"]["path"] != model.name or identity["arm"] != "H2"
            or identity["iteration"] != 50_000 or identity["active_sh_degree"] != 3
            or identity["full_coefficient_count"] != 16):
        raise ValueError("The source renderer requires the new 50k H2 full-SH3 PLY")
    input_manifest = survey.path / "raw_inputs.sha256"
    input_hashes = {}
    if digest(input_manifest) != survey.config["raw_manifest_sha256"]:
        raise ValueError("Raw input manifest differs from this run's survey")
    for line in input_manifest.read_text().splitlines():
        hashed, rel = line.split("  ", 1)
        input_hashes[rel] = hashed

    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if free_bytes < 2100 * 2**20:
        raise RuntimeError(f"Source rendering requires 2100 MiB free after CUDA init, had {free_bytes // 2**20}")
    torch.cuda.set_per_process_memory_fraction(min(3000 * 2**20, free_bytes - 550 * 2**20) / total_bytes)
    torch.cuda.reset_peak_memory_stats()
    render, model_info = gaussian_renderer(export, survey, 640, 480, survey.K)

    output = run / "sources"
    output.mkdir()
    for name in ("RGB", "H2"):
        (output / name).mkdir()
    canonical_atlas = read_rgb(run / "layout/rgb.png", 4096, 4096)
    atlas = canonical_atlas.copy()
    records = []
    for item in layout["selected"]:
        slot, frame = item["slot"], item["frame"]
        inputs = {}
        for name in ("rgb", "depth"):
            rel = survey.rows[frame][name]
            path = (raw / rel).resolve(strict=True)
            if not path.is_relative_to(raw) or digest(path) != input_hashes[rel]:
                raise ValueError(f"Camera {frame} {name} input differs from this run's original images")
            inputs[name] = {"file": rel, "sha256": input_hashes[rel]}

        photo_path = source_file(output, "RGB", frame)
        shutil.copyfile(raw / inputs["rgb"]["file"], photo_path)
        h2_path = source_file(output, "H2", frame)
        rgb, depth, alpha = render(survey.rgb_poses[frame])
        if not all(np.isfinite(array).all() for array in (rgb, depth, alpha)):
            raise ValueError(f"The H2 render has non-finite pixels at training camera {frame}")
        pixels = np.rint(rgb * 255).astype(np.uint8)
        write_rgb(h2_path, pixels)
        left, top, width, height = tile(slot)
        region = np.s_[top-2:top+height+2, left-2:left+width+2]
        np.testing.assert_array_equal(canonical_atlas[region], bordered(tile_pixels(read_rgb(photo_path), width, height)))
        atlas[region] = bordered(tile_pixels(pixels, width, height))
        records.append({
            "slot": slot, "frame": frame, "native_size": [640, 480], "tile_xywh": [left, top, width, height],
            "rgb_c2w_m": survey.rgb_poses[frame].tolist(), "depth_c2w_m": survey.depth_poses[frame].tolist(),
            "raw_inputs": inputs,
            "RGB": {"file": str(photo_path.relative_to(output)), "sha256": digest(photo_path)},
            "H2": {"file": str(h2_path.relative_to(output)), "sha256": digest(h2_path)},
            "H2_alpha_lt_0_6": int((alpha < .6).sum()),
        })
        if (slot + 1) % 20 == 0:
            print(f"Rendered H2 training sources {slot + 1}/102", flush=True)
    atlas_path = output / "H2_atlas.png"
    write_rgb(atlas_path, atlas)
    raster_K = survey.K.copy()
    raster_K[:2, 2] += .5
    dump(output / "manifest.json", {
        "schema": "fly2twin.phase12.appearance_sources.v1",
        "model": str(model.relative_to(run)), "model_sha256": model_info["reopened_sha256"][model.name],
        "model_identity_sha256": digest(identity_path), "scene_sha256": model_info["reopened_sha256"][scene_path.name],
        "gaussians": model_info["gaussians"], "iteration": identity["iteration"], "sh_degree": 3,
        "renderer": model_info["renderer"], "rasterize_mode": "classic", "gsplat_version": gsplat.__version__,
        "K_opencv": survey.K.tolist(), "K_gsplat": raster_K.tolist(), "resolution": [640, 480],
        "layout_sha256": layout["layout_sha256"], "atlas_sha256": digest(atlas_path), "records": records,
        "survey_sha256": layout["survey_sha256"], "raw_input_manifest_sha256": digest(input_manifest),
        "seconds": perf_counter() - start, "free_mib_after_cuda_init": free_bytes / 2**20,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    })


def open_sources(run, layout):
    directory = run / "sources"
    manifest = read_json(directory / "manifest.json")
    export = run / "train/model/export"
    if (manifest["layout_sha256"] != layout["layout_sha256"] or manifest["survey_sha256"] != layout["survey_sha256"]
            or [(row["slot"], row["frame"]) for row in manifest["records"]]
            != [(row["slot"], row["frame"]) for row in layout["selected"]]):
        raise ValueError("Source images are from a different layout or camera roster")
    for path, key in ((export / "gaussians.ply", "model_sha256"), (export / "scene.json", "scene_sha256"),
                      (export.parent / "identity.json", "model_identity_sha256"), (directory / "H2_atlas.png", "atlas_sha256")):
        if digest(path) != manifest[key]:
            raise ValueError(f"Source evidence changed: {path}")
    for row in manifest["records"]:
        if row["RGB"]["sha256"] != row["raw_inputs"]["rgb"]["sha256"]:
            raise ValueError(f"Photograph bytes differ from raw RGB for camera {row['frame']}")
        for arm in ("RGB", "H2"):
            path = source_file(directory, arm, row["frame"])
            if row[arm]["file"] != str(path.relative_to(directory)) or digest(path) != row[arm]["sha256"]:
                raise ValueError(f"Source image changed: {path}")
    return manifest
