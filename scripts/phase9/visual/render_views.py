"""Reopen the frozen TSDF or full SH3 Gaussian exports and render one fixed camera list."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from recon.io.common import dump
from recon.io.ply import read_ply
from scripts.phase9.visual.input_data import Survey, backproject, digest


def evaluation_ids(survey):
    return np.r_[survey.holdout, survey.train[survey.config["witness_training_ordinals"]]]


def mesh_renderer(path, rays):
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(path))
    faces = np.asarray(mesh.triangles)
    colors = np.asarray(mesh.vertex_colors)
    if len(faces) != 601282 or len(colors) != 345681:
        raise ValueError("Unexpected Phase VIII triangle or vertex count")
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    def render(pose):
        world_rays = rays @ pose[:3, :3].T
        origins = np.broadcast_to(pose[:3, 3], world_rays.shape)
        cast = scene.cast_rays(o3d.core.Tensor(np.concatenate([origins, world_rays], axis=-1).astype("f4")), nthreads=2)
        depth = cast["t_hit"].numpy()
        hits = np.isfinite(depth)
        rgb = np.zeros((*hits.shape, 3), dtype=np.float32)
        uv = cast["primitive_uvs"].numpy()[hits]
        vertices = faces[cast["primitive_ids"].numpy()[hits]]
        weights = np.column_stack([1 - uv.sum(axis=1), uv])
        rgb[hits] = np.einsum("ni,nij->nj", weights, colors[vertices])
        return rgb, np.where(hits, depth, 0.), hits.astype(np.float32)

    return render, {"faces": len(faces), "vertices": len(colors), "renderer": "Open3D first intersection, barycentric sRGB vertex colors, no lighting"}


def gaussian_renderer(export, survey, width, height, K, *, near=.01, far=1e10):
    import torch

    from recon.gaussian.render import render

    torch.set_num_threads(2)
    model = export / "gaussians.ply"
    identity = json.loads((export.parent / "identity.json").read_text())
    scene = json.loads((export / "scene.json").read_text())
    for name in ("gaussians.ply", "cloud.ply", "scene.json", "cameras.npz"):
        if digest(export / name) != identity["export_sha256"][name]:
            raise ValueError(f"Reopened asset hash differs: {name}")
    if (scene["world_from_normalized"] != {"center": [0., 0., 0.], "meters_per_unit": 1.}
            or scene["world_up"] != [0, 0, 1] or scene["units"] != "meters"
            or scene["preferred_model"]["sh_degree"] != 3 or not scene["preferred_model"]["full_sh"]):
        raise ValueError("Export lost its SH3 or metre-coordinate contract")
    with np.load(export / "cameras.npz", allow_pickle=False) as cameras:
        if (not np.array_equal(cameras["frame_ids"], np.arange(len(survey.rows)))
                or not np.array_equal(cameras["c2w"], survey.rgb_poses.astype("f4"))
                or not np.array_equal(cameras["K"], np.repeat(survey.K[None], len(survey.rows), axis=0))
                or not np.array_equal(cameras["resolution"], [640, 480])):
            raise ValueError("Reopened camera archive differs from frozen native calibration")
    points = read_ply(export / scene["preferred_model"]["path"])
    if not isinstance(points, np.ndarray) or len(points) != scene["gaussian_count"]:
        raise ValueError("Invalid Gaussian count in PLY")

    def fields(*names):
        return np.column_stack([points[name] for name in names])

    values = {
        "means": fields("x", "y", "z"),
        "scales": fields(*(f"scale_{index}" for index in range(3))),
        "quats": fields(*(f"rot_{index}" for index in range(4))),
        "opacities": np.asarray(points["opacity"]).copy(),
        "sh0": fields(*(f"f_dc_{index}" for index in range(3)))[:, None, :],
        "shN": fields(*(f"f_rest_{index}" for index in range(45))).reshape(-1, 3, 15).transpose(0, 2, 1).copy()
    }
    if not all(np.isfinite(value).all() for value in values.values()):
        raise ValueError("Non-finite Gaussian PLY coefficient")
    splats = {key: torch.from_numpy(value).cuda() for key, value in values.items()}
    raster_K = K.astype("f4")
    raster_K[:2, 2] += .5
    intrinsics = torch.from_numpy(raster_K[None]).cuda()

    @torch.inference_mode()
    def render_camera(pose):
        camera = torch.from_numpy(pose.astype("f4")[None]).cuda()
        rgbd, alpha, _ = render(splats, camera, intrinsics, width, height, degree=3, depth=True,
                                     near_plane=near, far_plane=far)
        image = rgbd[0].cpu().numpy()
        return np.clip(image[..., :3], 0, 1), image[..., 3], alpha[0, ..., 0].cpu().numpy()

    return render_camera, {"gaussians": len(points), "sh_degree": 3,
                           "renderer": "gsplat expected optical-z (RGB+ED), full INRIA PLY SH3",
                           "reopened_sha256": identity["export_sha256"]}


def run(survey_path, model, output, config, arm, mode):
    survey = Survey(survey_path, config)
    profile = config[mode]
    width, height = profile["width"], profile["height"]
    K = survey.intrinsics(width, height)
    if arm == "T0":
        if digest(model) != config["frozen_survey_sha256"]["registered_rgbd_tsdf.ply"]:
            raise ValueError("Reopened TSDF differs from the frozen historical baseline")
        render, receipt = mesh_renderer(model, backproject(width, height, K))
    else:
        render, receipt = gaussian_renderer(model, survey, width, height, K)
    output.mkdir(parents=True)
    start = time.perf_counter()
    indices = evaluation_ids(survey)
    if mode == "smoke":
        indices = indices[-1:]
    for index in indices:
        rgb, depth, alpha = render(survey.rgb_poses[index])
        if not all(np.isfinite(value).all() for value in (rgb, depth, alpha)):
            raise ValueError(f"Non-finite pixels on camera {index}")
        if mode == "smoke" and (depth > 0).mean() < .05:
            raise ValueError("Smoke-test Gaussian projected onto less than 5% of the camera")
        np.savez(output / f"{index:03d}.npz", rgb=rgb, depth=depth, alpha=alpha)
    dump(output / "render_receipt.json", dict(receipt, arm=arm, frames=indices.tolist(), camera_K=K.tolist(),
                                             resolution=[width, height], mode=mode, elapsed_s=time.perf_counter()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("arm", choices=("T0", "T1", "T2"))
    parser.add_argument("--mode", choices=("formal", "smoke"), default="formal")
    args = parser.parse_args()
    run(args.survey, args.model, args.output, json.loads(args.config.read_text()), args.arm, args.mode)
