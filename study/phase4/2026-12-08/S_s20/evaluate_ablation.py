"""Reopen exported S20 SH3 PLYs for fixed RGB scoring and the full frozen route."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts/reproduction'))

import cv2
import numpy as np
import torch
from fit_scene import load_export, score
from prepare_ablation import write_rows
from recon.gaussian.render import render
from s20_prepare import identity, read_json, write_json
from walkthrough import encode, input_mask, inspect_render, render_frame, validate_mp4
from walkthrough_path import FPS, SIZE, build, frozen_input, renderer_K, renderer_pose
from presentation_video import executable


FOCUS = {'parking_08_70': 261, 'ground_60_83': 1825}


def save(path, pixels):
    if not cv2.imwrite(str(path), pixels):
        raise IOError(f'Could not save {path}')


def load_model(root):
    scene = read_json(root / 'export/scene.json')
    if scene['preferred_model'] != dict(path='gaussians.ply', format='INRIA Gaussian PLY', sh_degree=3, full_sh=True):
        raise ValueError('Expected standard full-SH3 PLY model')
    path = root / 'export/gaussians.ply'
    norm = scene['world_from_normalized']
    torch.cuda.synchronize()
    start = time.perf_counter()
    model = load_export(path, norm['center'], norm['meters_per_unit'])
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if len(model['means']) != scene['gaussian_count'] or not all(torch.isfinite(x).all() for x in model.values()):
        raise ValueError('Reopened PLY Gaussian count or finite values failed')
    return scene, model, dict(ply=identity(path), gaussians=len(model['means']), ply_load_seconds=seconds,
                             sh_degree=3, source_coordinate_unit='scene_unit')


@torch.inference_mode()
def evaluate(root):
    from torchmetrics import __file__ as torchmetrics_file, __version__ as torchmetrics_version
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    from torchvision.models import AlexNet_Weights

    start = time.perf_counter()
    output = root / 'paired_readback'
    output.mkdir()
    scene, model, receipt = load_model(root)
    stats = read_json(root / 'train/train_stats.json')
    if receipt['gaussians'] != stats['final_gaussians']:
        raise ValueError('Model count differs from actual training receipt')
    _, _, views, *_ = frozen_input(root)
    views = [view for view in views if view['split'] == 'test']
    normalization = scene['world_from_normalized']
    poses = renderer_pose(np.asarray([view['c2w'] for view in views]), np.asarray(normalization['center']),
                          normalization['meters_per_unit'])
    w, h = read_json(root / 'train/config.json')['resolution']
    cameras = torch.as_tensor(poses, dtype=torch.float32, device='cuda')
    intrinsics = torch.as_tensor(renderer_K(np.asarray([view['K'] for view in views]), w, h),
                                 dtype=torch.float32, device='cuda')
    backbone = Path(torch.hub.get_dir()) / 'checkpoints' / Path(AlexNet_Weights.DEFAULT.url).name
    linear = Path(torchmetrics_file).parent / 'functional/image/lpips_models/alex.pth'
    weights = [identity(path) for path in (backbone, linear)]
    metric = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).cuda().eval()
    rows, regions = [], []
    for i, view in enumerate(views):
        frame = view['id']
        rgb, alpha, _ = render(model, cameras[i:i + 1], intrinsics[i:i + 1], w, h)
        predict = rgb[0, ..., :3].clamp(0, 1).cpu().numpy()
        opacity = alpha[0, ..., 0].cpu().numpy()
        photo = cv2.imread(view['image'], cv2.IMREAD_COLOR)
        target_u8 = cv2.cvtColor(cv2.resize(photo, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        target = target_u8.astype(np.float32) / 255
        mask = cv2.imread(view['mask'], cv2.IMREAD_GRAYSCALE)
        valid = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0
        psnr, ssim, centers = score(predict, target, valid)

        def tensor(array):
            return torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1)[None].cuda()

        fill_prediction = np.where(valid[..., None], predict, target)
        lpips = float(metric(tensor(fill_prediction), tensor(target)))
        metric.reset()
        pred_u8 = np.rint(predict * 255).astype(np.uint8)
        error = np.mean(np.abs(predict - target), axis=2)
        heat = cv2.applyColorMap(np.uint8(np.minimum(error * 3, 1) * 255), cv2.COLORMAP_INFERNO)
        heat[~valid] = 0
        for label, pixels in (('target', cv2.cvtColor(target_u8, cv2.COLOR_RGB2BGR)),
                              ('render', cv2.cvtColor(pred_u8, cv2.COLOR_RGB2BGR)), ('error', heat),
                              ('alpha', np.rint(opacity * 255).astype(np.uint8))):
            save(output / f'{frame}_{label}.png', pixels)
        rows.append(dict(frame=frame, name=view['name'], psnr=psnr, ssim=ssim, lpips_alex=lpips,
                         valid_pixels=int(valid.sum()), ssim_centers=centers,
                         low_alpha_pct=100 * float((opacity[valid] < .1).mean()),
                         strong_alpha_pct=100 * float((opacity[valid] >= .5).mean())))
        # Equal image-index thirds keep the regional diagnostics independent of either render.
        for band, indexes in zip(('top', 'middle', 'bottom'), np.array_split(np.arange(h), 3), strict=True):
            for side, columns in zip(('left', 'center', 'right'), np.array_split(np.arange(w), 3), strict=True):
                crop = np.ix_(indexes, columns)
                current_mask = valid[crop]
                psnr, ssim, local_centers = score(predict[crop], target[crop], current_mask)
                regions.append(dict(frame=frame, band=band, side=side, pixels=int(current_mask.sum()),
                                    ssim_centers=local_centers, psnr=psnr, ssim=ssim,
                                    rgb_mae=float(error[crop][current_mask].mean()),
                                    low_alpha_pct=100 * float((opacity[crop][current_mask] < .1).mean())))
        print(rows[-1], flush=True)

    write_rows(output / 'per_view.csv', rows)
    write_rows(output / 'regions.csv', regions)
    write_json(output / 'summary.json', dict(**receipt, evaluation_seconds=time.perf_counter() - start,
        cameras=identity(root / 'export/cameras.npz'), metrics=identity(output / 'per_view.csv'),
        regions=identity(output / 'regions.csv'), lpips_version=torchmetrics_version, lpips_weights=weights,
        protocol='8 frozen PnP cameras; no alignment. float RGB [0,1]; PSNR in observed mask; valid-window SSIM; AlexNet LPIPS with invalid prediction set to target so the invalid border matches.',
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30))


@torch.inference_mode()
def walkthrough(root):
    start = time.perf_counter()
    output = root / 'walkthrough'
    output.mkdir()
    scene, model, receipt = load_model(root)
    timeline, gaps, anchors, views, ledger = build(root, scene)
    np.savez_compressed(output / 'timeline.npz', **timeline)
    write_json(output / 'anchors.json', anchors)
    poses = torch.as_tensor(timeline['c2w_normalized'], device='cuda')
    intrinsics = torch.as_tensor(timeline['K_gsplat'], device='cuda')
    mask, masks = input_mask(views, anchors, root)
    ffmpeg = executable(None)
    movie = output / 'walkthrough.mp4'
    count = len(timeline['frame'])
    metrics, command = encode(ffmpeg, movie, model, poses, intrinsics, mask, count)
    diagnostics = inspect_render(output, timeline, gaps, metrics, model, poses, intrinsics, mask)
    for label, index in FOCUS.items():
        rgb, alpha = render_frame(model, poses, intrinsics, index)
        save(output / 'samples' / f'{label}_{index:04d}_rgb.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        save(output / 'samples' / f'{label}_{index:04d}_alpha.png', alpha)
        diagnostics['samples'][label] = index
    write_json(output / 'render_receipt.json', dict(**receipt, timeline=identity(output / 'timeline.npz'),
        anchors=identity(output / 'anchors.json'), ledger=ledger, mask_sources=masks, video=identity(movie),
        frame_count=count, fps=FPS, width=SIZE, height=SIZE, command=command,
        ffmpeg=subprocess.check_output([ffmpeg, '-version'], text=True).splitlines()[0], diagnostics=diagnostics,
        focus={label: metrics[index] for label, index in FOCUS.items()},
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30, seconds=time.perf_counter() - start))


def decode(root):
    output = root / 'walkthrough'
    receipt = read_json(output / 'render_receipt.json')
    movie = str(output / 'walkthrough.mp4')
    result = validate_mp4(executable(None), executable(None, 'ffprobe'), movie, receipt['frame_count'], output,
                          receipt['diagnostics']['samples'])
    write_json(output / 'decode_receipt.json', dict(video=identity(movie), **result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('evaluate', 'walkthrough', 'decode'))
    parser.add_argument('arm', choices=('S55', 'S80'))
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    root = args.run.resolve() / args.arm
    {'evaluate': evaluate, 'walkthrough': walkthrough, 'decode': decode}[args.stage](root)


if __name__ == '__main__':
    main()
