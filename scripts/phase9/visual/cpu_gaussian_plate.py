"""Render the surveyed T2 camera on CPU using gsplat projection and SH conventions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from numba import njit
from gsplat.cuda._torch_impl import _fully_fused_projection, _quat_scale_to_covar_preci, _spherical_harmonics

from recon.io.common import dump
from recon.io.ply import read_ply
from scripts.phase9.visual.input_data import Survey, digest


@njit(cache=False)
def blend(width, height, radii, means, depths, conics, colors, opacity):
    rgb = np.zeros((height, width, 3), dtype=np.float32)
    depth = np.zeros((height, width), dtype=np.float32)
    transmittance = np.ones((height, width), dtype=np.float32)
    for index in range(len(depths)):
        x0, y0 = means[index]
        rx, ry = radii[index]
        a, b, c = conics[index]
        for y in range(max(0, int(np.floor(y0 - ry))), min(height, int(np.ceil(y0 + ry)))):
            dy = y + .5 - y0
            for x in range(max(0, int(np.floor(x0 - rx))), min(width, int(np.ceil(x0 + rx)))):
                t = transmittance[y, x]
                if t < 1e-4:
                    continue
                dx = x + .5 - x0
                energy = .5*(a*dx*dx + c*dy*dy) + b*dx*dy
                alpha = min(.999, opacity[index] * np.exp(-energy))
                if energy < 0. or alpha < 1./255 or t*(1-alpha) < 1e-4:
                    continue
                contribution = alpha*t
                transmittance[y, x] = t*(1-alpha)
                depth[y, x] += contribution*depths[index]
                for channel in range(3):
                    rgb[y, x, channel] += contribution*colors[index, channel]
    alpha = 1 - transmittance
    return np.clip(rgb, 0, 1), depth / np.maximum(alpha, 1e-10), alpha


def gaussian_plate(ply, pose, intrinsic, width, height):
    torch.set_num_threads(3)
    points = read_ply(ply)

    def columns(*names):
        return torch.from_numpy(np.column_stack([points[name] for name in names]))

    means = columns("x", "y", "z")
    quats = columns("rot_0", "rot_1", "rot_2", "rot_3")
    scales = columns("scale_0", "scale_1", "scale_2").exp()
    covars, _ = _quat_scale_to_covar_preci(quats, scales, compute_preci=False)
    K = intrinsic.astype("f4")
    K[:2, 2] += .5
    radii, positions, depths, conics, _ = _fully_fused_projection(
        means, covars, torch.from_numpy(np.linalg.inv(pose)[None].astype("f4")),
        torch.from_numpy(K[None]), width, height)
    valid = torch.nonzero((radii[0] > 0).all(dim=-1), as_tuple=True)[0]
    chosen = valid[torch.argsort(depths[0, valid], stable=True)]
    rest = columns(*(f"f_rest_{index}" for index in range(45)))[chosen].reshape(-1, 3, 15).transpose(1, 2)
    sh = torch.cat([columns("f_dc_0", "f_dc_1", "f_dc_2")[chosen, None], rest], dim=1)
    directions = means[chosen] - torch.from_numpy(pose[:3, 3].astype("f4"))
    colors = (_spherical_harmonics(3, directions, sh) + .5).clamp_min(0.)
    opacity = torch.from_numpy(points["opacity"].copy())[chosen].sigmoid()
    return blend(width, height, radii[0, chosen].numpy(), positions[0, chosen].numpy(),
                 depths[0, chosen].numpy(), conics[0, chosen].numpy(), colors.numpy(), opacity.numpy())


def run(survey_path, camera_path, export, output, config, compare=None):
    survey = Survey(survey_path, config)
    selected = json.loads(camera_path.read_text())
    receipt = json.loads((export.parent / "identity.json").read_text())
    ply = export / "gaussians.ply"
    if digest(ply) != receipt["export_sha256"][ply.name]:
        raise ValueError("Gaussian PLY changed before CPU rendering")
    frame = selected["survey_frame"]
    width, height = selected["capture_resolution"]
    pose = survey.rgb_poses[frame]
    if not np.array_equal(selected["pose_camera_to_world_optical"], pose):
        raise ValueError("View does not match its exact frozen camera")
    rgb, depth, alpha = gaussian_plate(ply, pose, survey.intrinsics(width, height), width, height)
    output.mkdir()
    np.savez(output / "background.npz", rgb=rgb, depth=depth, alpha=alpha, frame=frame)
    info = dict(source_sha256=digest(ply), frame_id=frame, dimensions=[width, height],
                renderer="CPU reference using gsplat pure-Torch camera covariance and SH3, Numba depth-ordered alpha compositing",
                mean_alpha=float(alpha.mean()), optical_z="Opacity-weighted expected depth")
    if compare:
        with np.load(compare, allow_pickle=False) as reference:
            diff = rgb-reference["rgb"]
            common = (alpha >= .6) & (reference["alpha"] >= .6)
            absolute = abs(depth[common]-reference["depth"][common])
            psnr = float(-10 * np.log10(max(np.mean(diff**2), 1e-12)))
            info.update(reference_sha256=digest(compare), cpu_cuda_psnr_db=psnr,
                        cpu_cuda_depth_p50_m=float(np.median(absolute)), common_pixels=int(common.sum()))
            if psnr < 35 or np.median(absolute) > .03:
                raise ValueError(f"CPU reference deviates from the CUDA camera: {info}")
    dump(output / "background_receipt.json", info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey", type=Path)
    parser.add_argument("camera", type=Path)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    run(args.survey, args.camera, args.export, args.output, json.loads(args.config.read_text()), args.compare)
