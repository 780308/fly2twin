"""Trace a visible H2 film pixel back to a measured face and its training source."""

import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont, ImageOps

from recon.io.common import dump
from scripts.phase9.visual.input_data import backproject, digest
from scripts.phase10.display.layout import project, tile
from scripts.phase10.film.geometry import camera_from_hydra
from .appearance import open_layout, open_survey, read_rgb
from .appearance_sources import open_sources
from .runtime import read

WIDTH, HEIGHT = 1920, 1080
MARK = "#ffcf64"
INK = "#17231f"
PAPER = "#f6f3eb"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def line_at(path, index):
    import json

    with path.open() as stream:
        return next(json.loads(line) for i, line in enumerate(stream) if i == index)


def raycast(scene, pose, optical_rays):
    directions = (optical_rays @ pose[:3, :3].T).astype(np.float32)
    origins = np.broadcast_to(pose[:3, 3], directions.shape)
    rays = np.concatenate((origins, directions), axis=-1).astype(np.float32)
    result = scene.cast_rays(o3d.core.Tensor(rays), nthreads=2)
    return origins, directions, result


def visible_face(scene, survey, pose, K, frame_visibility, labels, uv, sources):
    ys, xs = np.mgrid[155:930:21, 190:1730:21].reshape(2, -1)
    box = frame_visibility
    outside = ((xs < box[0] - 24) | (xs >= box[2] + 24) | (ys < box[1] - 24) | (ys >= box[3] + 24))
    xs, ys = xs[outside], ys[outside]
    optical = np.column_stack((xs, ys, np.ones_like(xs))) @ np.linalg.inv(K).T
    origins, directions, hits = raycast(scene, pose, optical)
    distance = hits["t_hit"].numpy()
    ids = hits["primitive_ids"].numpy()
    sample = hits["primitive_uvs"].numpy()
    weights = np.column_stack((1 - sample[:, 0] - sample[:, 1], sample))
    valid = np.flatnonzero(np.isfinite(distance) & (distance > .15) & (weights.min(axis=1) > .12))
    valid = valid[labels[ids[valid]] >= 0]
    points = origins[valid] + directions[valid] * distance[valid, None]
    order = np.argsort((xs[valid] - WIDTH / 2)**2 + (ys[valid] - HEIGHT / 2)**2, kind="stable")
    for n in order:
        i = valid[n]
        point = points[n]
        face = int(ids[i])
        slot = int(labels[face])
        source = sources["records"][slot]
        source_pose = survey.rgb_poses[source["frame"]]
        source_uv, source_z = project(point, source_pose, survey.K)
        if source_z <= 0 or not (16 <= source_uv[0] < 624 and 16 <= source_uv[1] < 464):
            continue
        # A marked source pixel must actually see this same patch of measured surface.
        _, _, source_hit = raycast(scene, source_pose, ((point - source_pose[:3, 3]) @ source_pose[:3, :3] / source_z)[None])
        if abs(float(source_hit["t_hit"].numpy()[0]) - source_z) > .02:
            continue
        atlas_uv = weights[i] @ uv[face]
        atlas_xy = np.rint(np.array([atlas_uv[0], 1 - atlas_uv[1]]) * 4096 - .5).astype(int)
        left, top, width, height = tile(slot)
        local = atlas_xy - [left, top]
        if not (([0, 0] <= local).all() and (local < [width, height]).all()):
            continue
        uv_as_source = (local + .5) * 640 / width - .5
        if np.linalg.norm(source_uv - uv_as_source) > 3:
            continue
        return {
            "face": face, "slot": slot, "frame_id": source["frame"],
            "barycentric": weights[i].tolist(), "world_xyz_m": point.tolist(),
            "source_pixel_xy": source_uv.tolist(), "source_optical_z_m": float(source_z),
            "atlas_uv": atlas_uv.tolist(), "atlas_pixel_xy": atlas_xy.tolist(),
            "atlas_slot_pixel_xy": local.tolist(),
            "native_pixel_xy": [int(xs[i]), int(ys[i])], "native_optical_z_m": float(distance[i]),
        }
    raise ValueError("No verified textured environment point in this native frame")


def mesh_plate(scene, pose, K):
    _, _, result = raycast(scene, pose, backproject(640, 480, K))
    valid = np.isfinite(result["t_hit"].numpy())
    normals = result["primitive_normals"].numpy() @ pose[:3, :3]
    light = np.array([-.34, -.35, -.87])
    shade = .38 + .6 * np.abs(normals @ light)
    rgb = np.full((480, 640, 3), [22, 34, 31], dtype=np.uint8)
    rgb[valid] = (shade[valid, None] * [191, 217, 205]).astype(np.uint8)
    return Image.fromarray(rgb)


def film_frame(film, audit, preferred=412):
    capture = read(film / "capture_receipt.json")
    ledger = film / capture["frame_ledger_file"]
    if digest(ledger) != capture["frame_ledger_sha256"]:
        raise ValueError("Native frame ledger changed since capture")
    with (audit / "frame_visibility.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != capture["frame_count"]:
        raise ValueError("Native capture and visibility ledger have different lengths")
    # Try the frozen transition witness first and nearby recorded cameras thereafter.
    import ast

    for visibility in sorted(rows, key=lambda row: abs(int(row["tick"]) - preferred))[:5]:
        frame = line_at(ledger, int(visibility["index"]))
        memo = frame["render"]
        path = film / memo["file"]
        if (frame["index"] != int(visibility["index"]) or frame["tick"] != int(visibility["tick"])
                or memo["file"] != visibility["native_file"] or memo["sha256"] != visibility["native_sha256"]
                or digest(path) != memo["sha256"]):
            raise ValueError("Native frame and visibility hashes differ")
        bounds = ast.literal_eval(visibility["cad_visible_bbox_xyxy"])
        if bounds is not None:
            yield frame, path, bounds


def marked(image, xy, width=None):
    image = image.convert("RGB")
    if width is not None and image.width > width:
        resized = image.resize((width, round(width * image.height / image.width)), Image.Resampling.LANCZOS)
        xy = np.asarray(xy) * [(resized.width / image.width), (resized.height / image.height)]
        image = resized
    x, y = xy
    radius = max(9, image.width / 70)
    draw = ImageDraw.Draw(image)
    box = (x - radius, y - radius, x + radius, y + radius)
    draw.ellipse(box, outline="#101c18", width=6)
    draw.ellipse(box, outline=MARK, width=3)
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        draw.line((x + dx * radius, y + dy * radius, x + dx * (radius + 6), y + dy * (radius + 6)),
                  fill=MARK, width=3)
    return image


def write_board(stages, info, output):
    panel_size = (640, 480)
    width, height, gap = 1380, 1250, 24
    board = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(board)
    title = ImageFont.truetype(FONT, 36, index=2)
    body = ImageFont.truetype(FONT, 22, index=2)
    label = ImageFont.truetype(FONT, 26, index=2)
    draw.text((36, 24), "从实测 RGB-D 到 Isaac 原生轮驱", font=title, fill=INK)
    draw.text((36, 80), "黄色标记指向同一实测表面点。前三图使用固定训练光学机位。", font=body, fill=INK)
    for i, (stage, image) in enumerate(stages):
        x, y = 36 + (i % 2) * (panel_size[0] + gap), 134 + (i // 2) * 534
        draw.text((x, y), stage["label"], font=label, fill=INK)
        tile_image = ImageOps.pad(image, panel_size, method=Image.Resampling.LANCZOS, color="#16251f")
        board.paste(tile_image, (x, y + 44))
        image.save(output / Path(stage["file"]).name, quality=91)
    detail = f"训练帧 {info['frame_id']:03d}  ·  TSDF 面 {info['face']:,}  ·  UV 槽 {info['slot']:03d}  ·  Isaac tick {info['native_tick']}"
    draw.text((36, 1204), detail, font=body, fill=INK)
    board.save(output / "pipeline.webp", quality=92)


def build_witness(run, raw, output, evidence):
    survey = open_survey(run, raw)
    layout = open_layout(run, survey)
    sources = open_sources(run, layout)
    mesh_path = survey.path / "registered_rgbd_tsdf.ply"
    layout_path = run / "layout/layout.npz"
    atlas_path = run / "C0/H2/appearance.png"
    film = run / "film_C0_H2"
    audit = run / "audit_C0_H2"
    record = read(audit / "take_audit.json")
    material_layer = run / "C0/H2/survey_visual.usdc"
    recorded = read(film / "case_spec.json")["assets"]
    if (record["input_sha256"]["mesh"] != digest(mesh_path) or record["input_sha256"]["layout"] != digest(layout_path)
            or not digest(atlas_path) == sources["atlas_sha256"] == recorded["appearance.png"]
            or digest(material_layer) != recorded["survey_visual.usdc"]):
        raise ValueError("Visible film, TSDF and H2 atlas evidence disagree")
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    with np.load(layout_path, allow_pickle=False) as data:
        labels, uv = data["labels"], data["uv"]
        np.testing.assert_array_equal(data["faces"], np.asarray(mesh.triangles))
    for film_row, native, box in film_frame(film, audit):
        stamp = film_row["render"]
        pose, K = camera_from_hydra(stamp["hydra_view_matrix"], stamp["hydra_projection_matrix"], WIDTH, HEIGHT)
        try:
            trace = visible_face(scene, survey, pose, K, box, labels, uv, sources)
        except ValueError:
            continue
        break
    else:
        raise ValueError("Could not verify a visible textured surface sample at the transition witness")
    source = sources["records"][trace["slot"]]
    raw_rgb = raw / source["raw_inputs"]["rgb"]["file"]
    raw_depth = raw / source["raw_inputs"]["depth"]["file"]
    plate = run / "sources" / source["H2"]["file"]
    h2 = read_rgb(plate)
    atlas = read_rgb(atlas_path, 4096, 4096)
    x, y = trace["atlas_pixel_xy"]
    tx, ty = trace["atlas_slot_pixel_xy"]
    _, _, width, height = tile(trace["slot"])
    source_tile = cv2.resize(h2, (width, height), interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(atlas[y, x], source_tile[ty, tx])
    native_rgb = read_rgb(native, WIDTH, HEIGHT)
    nx, ny = trace["native_pixel_xy"]
    trace.update(
        arm="C0_H2",
        native_tick=film_row["tick"],
        native_index=film_row["index"],
        native_image=stamp["file"],
        native_image_sha256=digest(native),
        native_shot=stamp["shot"],
        native_hydra_frame=stamp["hydra_frame_number"],
        native_c2w_m=pose.tolist(),
        native_K=K.tolist(),
        native_rgb8=native_rgb[ny, nx].tolist(),
        atlas_rgb8=atlas[y, x].tolist(),
        atlas_texel_matches_baked_H2_tile=True,
        model_sha256=sources["model_sha256"],
        mesh_sha256=digest(mesh_path),
        layout_sha256=digest(layout_path),
        atlas_sha256=digest(atlas_path),
        native_material_layer_sha256=recorded["survey_visual.usdc"],
        source={**source, "K_opencv": survey.K.tolist()},
        atlas_sampling="C0 重算最近图集纹素，并记下 Isaac 原生材质采样后的实际像素。",
    )
    evidence.mkdir()
    witness_files = {
        "original_rgb.png": (raw_rgb, source["raw_inputs"]["rgb"]["sha256"]),
        "original_depth.png": (raw_depth, source["raw_inputs"]["depth"]["sha256"]),
        "h2_source.png": (plate, source["H2"]["sha256"]),
        "atlas.png": (atlas_path, trace["atlas_sha256"]),
        "native.png": (native, trace["native_image_sha256"]),
    }
    for name, (path, sha) in witness_files.items():
        if digest(path) != sha:
            raise ValueError(f"Trace input differs from its published hash: {path}")
        shutil.copyfile(path, evidence / name)
    trace["bundled_files_sha256"] = {name: sha for name, (_, sha) in witness_files.items()}
    dump(evidence / "trace.json", trace)
    source_point = trace["source_pixel_xy"]
    stages = [
        ({"label": "TUM 原始照片", "file": "images/trace_rgb.webp", "detail": f"训练帧 {source['frame']:03d}"},
         marked(Image.fromarray(read_rgb(raw_rgb)), source_point)),
        ({"label": "实测深度融合网格", "file": "images/trace_mesh.webp", "detail": "同一训练机位 · TSDF 表面法线"},
         marked(mesh_plate(scene, survey.rgb_poses[source["frame"]], survey.K), source_point)),
        ({"label": "完整 H2 直接渲染", "file": "images/trace_h2.webp", "detail": f"SH3 classic · 图集槽 {source['slot']:03d}"},
         marked(Image.fromarray(h2), source_point)),
        ({"label": "Isaac 原生轮驱", "file": "images/trace_isaac.webp", "detail": f"C0 高斯纹理 · tick {film_row['tick']}"},
         marked(Image.fromarray(native_rgb), trace["native_pixel_xy"], width=960)),
    ]
    write_board(stages, trace, output)
    return trace, [stage for stage, _ in stages]
