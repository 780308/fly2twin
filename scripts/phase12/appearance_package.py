"""Compose both appearances and independently reopen new map, mesh, material and texture."""

from pathlib import Path
from time import perf_counter

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from recon.io.common import dump
from scripts.phase8.scene.build_room import open_tsdf
from scripts.phase9.navigation.package import tum_collision
from scripts.phase9.review_completion.audit_assets import stage_physics
from scripts.phase9.visual.input_data import digest
from scripts.phase10.audit.reopen_assets import usd_stage
from scripts.phase10.display.layout import tile
from scripts.phase10.display.package import build

from .appearance import open_layout, open_survey, read_json, read_rgb
from .appearance_sources import bordered, open_sources, source_file, tile_pixels

ARMS = ("RGB", "H2")
SIZE = 4096
COLLISION_PATHS = ("/World/Collision/Floor", "/World/Collision/MeasuredObstacles")


def base_assets(run):
    base = run / "navigation/base"
    receipt = read_json(base / "package_receipt.json")
    for name, expected in receipt["sha256"].items():
        path = base / name
        if path.parent != base or digest(path) != expected:
            raise ValueError(f"Navigation base asset differs from its receipt: {name}")
    return base, receipt


def c0_trace(layout_data, sources, atlases):
    labels = layout_data["labels"]
    face = int(np.argmax(np.where(labels >= 0, layout_data["area_m2"], -1)))
    uv = layout_data["uv"][face].mean(axis=0)
    x, y = np.floor(np.array([uv[0], 1 - uv[1]]) * SIZE).astype(int)
    slot = labels[face]
    left, top, width, height = tile(slot)
    if not (left <= x < left + width and top <= y < top + height):
        raise ValueError("Trace texel falls outside its assigned source slot")
    row = sources["records"][slot]
    return {
        "atlas_xy": [int(x), int(y)], "face": face, "triangle_vertex_ids": layout_data["faces"][face].tolist(),
        "layout_uv_face_corners": layout_data["uv"][face].tolist(), "slot": int(slot), "frame": row["frame"],
        "source_xy_opencv": [float((x - left + .5) * 640 / width - .5), float((y - top + .5) * 480 / height - .5)],
        "raw_inputs": row["raw_inputs"], "RGB": row["RGB"], "H2": row["H2"],
        "atlas_rgb8": {name: image[y, x].tolist() for name, image in atlases.items()},
    }


def build_arm(run, raw, variant):
    start = perf_counter()
    survey = open_survey(run, raw)
    layout = open_layout(run, survey)
    sources = open_sources(run, layout)
    base, _ = base_assets(run)
    output = run / variant
    output.mkdir()
    if variant == "C0":
        textures = {"RGB": run / "layout/rgb.png", "H2": run / "sources/H2_atlas.png"}
        fusion = None
    elif variant == "C1":
        from .appearance_fusion import fuse

        run_readback(run, "C0")
        textures = fuse(run, output, survey, sources)
        fusion = read_json(output / "fusion.json")
    else:
        raise ValueError(f"Unknown appearance conversion: {variant}")
    layout_path = run / "layout/layout.npz"
    for name, image in textures.items():
        build(base, layout_path, image, output / name)

    if fusion is None:
        with np.load(layout_path, allow_pickle=False) as data:
            witness = c0_trace(data, sources, {name: read_rgb(path, SIZE, SIZE) for name, path in textures.items()})
    else:
        witness = fusion["witness"]
    dump(output / "manifest.json", {
        "schema": "fly2twin.phase12.appearance.v1", "conversion": variant,
        "layout_sha256": layout["layout_sha256"], "geometry_sha256": layout["mesh_sha256"],
        "sources_sha256": digest(run / "sources/manifest.json"), "H2_gaussian_ply_sha256": sources["model_sha256"],
        "navigation_base_sha256": digest(base / "package_receipt.json"), "witness": witness,
        "arms": {name: {"scene": f"{name}/scene.usda", "scene_sha256": digest(output / name / "scene.usda"),
                         "atlas": f"{name}/appearance.png", "atlas_sha256": digest(output / name / "appearance.png"),
                         "package_receipt_sha256": digest(output / name / "package_receipt.json")} for name in textures},
        "fusion_sha256": digest(output / "fusion.json") if fusion is not None else None,
        "seconds_before_readback": perf_counter() - start,
    })
    report = run_readback(run, variant)
    dump(output / "readback.json", report)
    print(f"{variant} readback passed for both appearance arms: {output / 'readback.json'}", flush=True)


def check_collision(stage, geometry):
    result = {}
    for path, (expected_points, expected_faces) in zip(COLLISION_PATHS, geometry):
        mesh = UsdGeom.Mesh.Get(stage, path)
        prim = mesh.GetPrim()
        if (not prim or mesh.ComputeVisibility() != UsdGeom.Tokens.invisible
                or not prim.HasAPI(UsdPhysics.CollisionAPI) or not prim.HasAPI(UsdPhysics.MeshCollisionAPI)
                or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()):
            raise ValueError(f"Missing enabled invisible measured collider: {path}")
        points = np.asarray(mesh.GetPointsAttr().Get())
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        transform = np.asarray(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        np.testing.assert_array_equal(points, expected_points.astype(np.float32))
        np.testing.assert_array_equal(faces, expected_faces)
        np.testing.assert_array_equal(mesh.GetFaceVertexCountsAttr().Get(), np.full(len(faces), 3))
        np.testing.assert_array_equal(transform, np.eye(4))
        result[path] = {"vertices": len(points), "triangles": len(faces), "local_to_world": transform.tolist(),
                        "collision_enabled": True, "visibility": "invisible"}
    return result


def check_shader(stage, mesh, texture):
    material = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()[0]
    surface = UsdShade.Shader(material.ComputeSurfaceSource()[0])
    source, name, _ = surface.GetInput("emissiveColor").GetConnectedSource()
    image = UsdShade.Shader(source.GetPrim())
    reader_source, reader_name, _ = image.GetInput("st").GetConnectedSource()
    reader = UsdShade.Shader(reader_source.GetPrim())
    if (surface.GetIdAttr().Get() != "UsdPreviewSurface" or image.GetIdAttr().Get() != "UsdUVTexture"
            or image.GetPath() != texture["emissive_connection"] or name != "rgb" or texture["colorspace"] != "sRGB"
            or reader.GetIdAttr().Get() != "UsdPrimvarReader_float2" or reader_name != "result"
            or reader.GetInput("varname").Get() != "st" or tuple(surface.GetInput("diffuseColor").Get()) != (0, 0, 0)):
        raise ValueError("Resolved appearance does not use the C0 emissive sRGB st shader")
    return str(material.GetPath())


def validate_c0_atlases(run, images, records):
    for row in records:
        left, top, width, height = tile(row["slot"])
        region = np.s_[top-2:top+height+2, left-2:left+width+2]
        for name in ARMS:
            source = read_rgb(source_file(run / "sources", name, row["frame"]))
            np.testing.assert_array_equal(images[name][region], bordered(tile_pixels(source, width, height)))


def validate_c1_atlases(run, output, images, source_labels, receipt):
    fusion_path = output / "fusion.json"
    if digest(fusion_path) != receipt["fusion_sha256"]:
        raise ValueError("C1 fusion receipt differs")
    fusion = read_json(fusion_path)
    candidate_path = output / "face_candidates.npz"
    if digest(candidate_path) != fusion["face_candidates_sha256"]:
        raise ValueError("C1 geometric candidate report differs")
    with np.load(candidate_path, allow_pickle=False) as data:
        ranked = data["slots"]
    c0_images = {name: read_rgb(run / "C0" / name / "appearance.png", SIZE, SIZE) for name in ARMS}
    c0_receipt = read_json(run / "C0/manifest.json")
    if [row["slot"] for row in fusion["slots"]] != list(range(102)):
        raise ValueError("C1 texel ledger does not cover the 102 packed slots")
    changed = {name: np.any(images[name] != c0_images[name], axis=-1) for name in ARMS}
    for name in ARMS:
        if (digest(run / "C0" / name / "appearance.png") != c0_receipt["arms"][name]["atlas_sha256"]
                or digest(output / name / "appearance.png") != fusion["atlas_sha256"][name]
                or int(changed[name].sum()) != fusion["totals"][f"changed_{name}"]):
            raise ValueError(f"C1 atlas or change count differs for {name}")
    for row in fusion["slots"]:
        slot = row["slot"]
        path = output / "texel_sources" / f"{slot:03d}.npz"
        if digest(path) != row["provenance_sha256"]:
            raise ValueError(f"C1 texel provenance differs for slot {slot}")
        with np.load(path, allow_pickle=False) as data:
            flat, face, accepted = data["atlas_flat"], data["face"], data["slots"]
            left, top, width, height = tile(slot)
            y, x = np.divmod(flat, SIZE)
            counts = np.count_nonzero(accepted >= 0, axis=1)
            if (len(flat) != row["owned_texels"] or np.any(flat[1:] <= flat[:-1])
                    or np.any((x < left) | (x >= left + width) | (y < top) | (y >= top + height))
                    or np.any(source_labels[face] != slot) or np.any((accepted != -1) & (accepted != ranked[face]))
                    or row["accepted_source_histogram"] != np.bincount(counts, minlength=7).tolist()
                    or np.count_nonzero(counts >= 2) != row["fused_texels"]):
                raise ValueError(f"C1 visibility ledger is inconsistent for slot {slot}")
            for name in ARMS:
                actual = changed[name][y, x]
                np.testing.assert_array_equal(actual, data[f"changed_{name.lower()}"])
                if np.any(actual & (counts < 2)) or int(actual.sum()) != row[f"changed_{name}"]:
                    raise ValueError(f"C1 modified a fallback texel in {name}, slot {slot}")
                changed[name][y, x] = False
    if any(mask.any() for mask in changed.values()):
        raise ValueError("C1 modified unused texels, a gutter, or the TSDF color strip")
    return fusion["totals"]


def run_readback(run, variant):
    """Reopen the two actual USDs and verify their evidence against this run's inputs."""
    if variant not in ("C0", "C1"):
        raise ValueError(f"Unknown appearance conversion: {variant}")
    start = perf_counter()
    run = Path(run).resolve(strict=True)
    output = run / variant
    receipt = read_json(output / "manifest.json")
    layout = open_layout(run)
    sources = open_sources(run, layout)
    base, base_receipt = base_assets(run)
    mesh_file = run / "survey/registered_rgbd_tsdf.ply"
    observed = run / "navigation/map/observed_free_map.npz"
    if (receipt["conversion"] != variant or receipt["navigation_base_sha256"] != digest(base / "package_receipt.json")
            or receipt["geometry_sha256"] != digest(mesh_file) or receipt["geometry_sha256"] != layout["mesh_sha256"]
            or receipt["layout_sha256"] != layout["layout_sha256"]
            or receipt["sources_sha256"] != digest(run / "sources/manifest.json")
            or receipt["H2_gaussian_ply_sha256"] != sources["model_sha256"]):
        raise ValueError("The appearance manifest differs from the run-local geometry, model, layout or map")
    reference_points, _, _, reference_faces = open_tsdf(mesh_file)
    with np.load(observed, allow_pickle=False) as grid:
        fp, ff, op, of = tum_collision(mesh_file, grid)
    with np.load(run / "layout/layout.npz", allow_pickle=False) as data:
        uv = data["uv"].reshape(-1, 2)
        labels = data["labels"]
        np.testing.assert_array_equal(data["faces"], reference_faces)
    base_stage = Usd.Stage.Open(str(base / "tum_patrol.usda"))
    physics = stage_physics(base_stage)
    if not physics or any(path not in physics for path in COLLISION_PATHS):
        raise ValueError("The navigation base lacks its measured physics colliders")

    results, images = {}, {}
    for name in ARMS:
        trace = receipt["arms"][name]
        folder = output / name
        stage_path = folder / "scene.usda"
        texture_path = folder / "appearance.png"
        receipt_path = folder / "package_receipt.json"
        for path, key in ((stage_path, "scene_sha256"), (texture_path, "atlas_sha256"),
                          (receipt_path, "package_receipt_sha256")):
            if digest(path) != trace[key]:
                raise ValueError(f"Package evidence differs: {path}")
        package = read_json(receipt_path)
        for file, expected in package["sha256"].items():
            path = folder / file
            if path.parent != folder or digest(path) != expected:
                raise ValueError(f"Package asset differs: {path}")
        for file, expected in base_receipt["sha256"].items():
            if file != "survey_visual.usdc" and package["sha256"][file] != expected:
                raise ValueError(f"Runtime asset differs from the new navigation base: {file}")
        stage, surface, points, faces, texture, dependencies = usd_stage(stage_path)
        if stage_physics(stage) != physics or surface.GetPrim().HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError(f"The composed physics differs from the new base: {stage_path}")
        np.testing.assert_array_equal(points, reference_points)
        np.testing.assert_array_equal(faces, reference_faces)
        np.testing.assert_array_equal(surface.GetFaceVertexCountsAttr().Get(), np.full(len(reference_faces), 3))
        np.testing.assert_array_equal(texture.pop("uv"), uv)
        if Path(texture["path"]) != texture_path or texture["sha256"] != trace["atlas_sha256"]:
            raise ValueError("The USD emissive shader resolved a different atlas")
        texture["path"] = str(texture_path.relative_to(folder))
        images[name] = read_rgb(texture_path, SIZE, SIZE)
        results[name] = {
            "scene": str(stage_path.relative_to(run)), "scene_sha256": trace["scene_sha256"],
            "vertices": len(points), "triangles": len(faces), "face_varying_uvs": len(uv),
            "local_to_world": np.eye(4).tolist(), "meters_per_unit": 1, "up_axis": "Z",
            "material": check_shader(stage, surface, texture), "texture": texture, "dependencies": dependencies,
            "measured_collision": check_collision(stage, ((fp, ff), (op, of))), "physics_prims": len(physics),
        }
    witness = receipt["witness"]
    if variant == "C0":
        validate_c0_atlases(run, images, sources["records"])
        x, y = witness["atlas_xy"]
        for name in ARMS:
            np.testing.assert_array_equal(images[name][y, x], witness["atlas_rgb8"][name])
        fusion_stats = None
    else:
        fusion_stats = validate_c1_atlases(run, output, images, labels, receipt)
        if witness is not None:
            x, y = witness["atlas_xy"]
            for name in ARMS:
                np.testing.assert_array_equal(images[name][y, x], witness["results"][name]["output_rgb8"])
    return {"status": "PASS", "conversion": variant, "geom_sha256": receipt["geometry_sha256"],
            "layout_sha256": receipt["layout_sha256"], "observed_free_map_sha256": digest(observed),
            "collision_layer_sha256": base_receipt["sha256"]["measured_collision.usdc"],
            "H2_gaussian_ply_sha256": sources["model_sha256"], "arms": results, "fusion_texels": fusion_stats,
            "witness": receipt["witness"], "seconds": perf_counter() - start}
