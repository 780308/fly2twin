"""Evaluate exported models on the Phase IV fixed cameras and legacy walkthrough."""
import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

from prepare import DEVELOPMENT, FOCUS, HERE, REPO, write_rows
sys.path.insert(0, str(REPO / 'study/phase4/2026-12-08/S_s20'))
from evaluate_ablation import load_model, save
from fit_scene import score
from presentation_video import executable
from recon.gaussian.render import render
from s20_diagnostics import render_points
from s20_prepare import checked, identity, read_json, write_json
from walkthrough import encode, input_mask, inspect_render, render_frame, validate_mp4
from walkthrough_path import FPS, SIZE, renderer_K, renderer_pose

WALK = {'parking': 261, 'ground': 1825}
HISTORICAL = {'A0_s42': 'S80', 'A1_s42': 'S55'}


def old_root(run):
    return run.parents[1] / 'phase4_20261208/s_ablation_01'


def model_root(run, arm):
    return old_root(run) / HISTORICAL[arm] if arm in HISTORICAL else run / arm


def verify_cameras(root, run):
    views = read_json(root / 'input/views.json')
    source = read_json(old_root(run) / 'S80/input/views.json')
    fixed = {v['id']: v for v in source}
    original = [v for v in views if v['id'] in fixed]
    if root.name == 'S55':
        for view in original:
            if view['depth'] is None:
                view['depth'] = fixed[view['id']]['depth']
    if {v['id']: v for v in original} != fixed:
        raise ValueError('Fixed camera, RGB, mask or original depth changed')
    with np.load(root / 'export/cameras.npz', allow_pickle=False) as cameras:
        for key, data in (
            ('frame_ids', [v['id'] for v in views]),
            ('timestamp_ns', [v['record_ns'] for v in views]),
            ('K', [v['K'] for v in views]),
            ('c2w', [v['c2w'] for v in views]),
            ('resolution', [1024, 1024]),
        ):
            if not np.array_equal(cameras[key], data):
                raise ValueError(f'Exported camera array differs from frozen identity: {key}')
    dev = [v for v in views if v['split'] == 'test']
    if tuple(v['id'] for v in dev) != DEVELOPMENT:
        raise ValueError('Frozen development split changed')
    return dev


def region_box(region, width, height):
    x0, y0, x1, y1 = FOCUS[region][2]
    return np.s_[y0 * height // SIZE:y1 * height // SIZE, x0 * width // SIZE:x1 * width // SIZE]


def masked_scores(metric, prediction, target, valid, opacity, point_hit):
    def tensor(array):
        return torch.as_tensor(np.ascontiguousarray(array), device='cuda').permute(2, 0, 1)[None]

    psnr, ssim, centers = score(prediction, target, valid)
    lpips = float(metric(tensor(np.where(valid[..., None], prediction, target)), tensor(target)))
    metric.reset()
    return dict(valid_pixels=int(valid.sum()), ssim_centers=centers, psnr=psnr, ssim=ssim, lpips_alex=lpips,
                rgb_mae=float(np.abs(prediction[valid] - target[valid]).mean()),
                low_alpha_pct=100 * float((opacity[valid] < .1).mean()),
                strong_alpha_pct=100 * float((opacity[valid] >= .5).mean()), point_hit_pixels=int(point_hit.sum()),
                point_hit_pct=100 * float(point_hit.sum() / valid.sum()))


@torch.inference_mode()
def evaluate(run, arm):
    from torchmetrics import __file__ as torchmetrics_file, __version__ as torchmetrics_version
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    from torchvision.models import AlexNet_Weights

    start = time.perf_counter()
    root = model_root(run, arm)
    output = run / arm / 'fixed'
    output.mkdir(parents=True)
    views = verify_cameras(root, run)
    scene, model, receipt = load_model(root)
    if scene['units'] != 'arbitrary' or receipt['gaussians'] != read_json(root / 'train/train_stats.json')['final_gaussians']:
        raise ValueError('Export coordinate or count differs from training')
    norm = scene['world_from_normalized']
    a0 = read_json(old_root(run) / 'S80/export/scene.json')
    if norm != a0['world_from_normalized']:
        raise ValueError('A0/A2 scene normalization must not change')
    w, h = read_json(root / 'train/config.json')['resolution']
    c2w = np.asarray([view['c2w'] for view in views])
    orig_K = np.asarray([view['K'] for view in views])
    poses = torch.as_tensor(renderer_pose(c2w, np.asarray(norm['center']), norm['meters_per_unit']),
                            dtype=torch.float32, device='cuda')
    intrinsics = torch.as_tensor(renderer_K(orig_K, w, h), dtype=torch.float32, device='cuda')
    metric = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).cuda().eval()
    weights = [Path(torch.hub.get_dir()) / 'checkpoints' / Path(AlexNet_Weights.DEFAULT.url).name,
               Path(torchmetrics_file).parent / 'functional/image/lpips_models/alex.pth']
    with np.load(root / 'fuse/initial.npz', allow_pickle=False) as geometry:
        points, colors = geometry['points'], geometry['colors']
    rows, regions = [], []
    for index, view in enumerate(views):
        frame = view['id']
        region = 'parking' if index < 4 else 'ground'
        rendered, alpha, _ = render(model, poses[index:index + 1], intrinsics[index:index + 1], w, h)
        prediction = rendered[0, ..., :3].clamp(0, 1).cpu().numpy()
        opacity = alpha[0, ..., 0].cpu().numpy()
        target_bgr = cv2.resize(cv2.imread(view['image']), (w, h), interpolation=cv2.INTER_AREA)
        target = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        mask = cv2.imread(view['mask'], cv2.IMREAD_GRAYSCALE)
        valid = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0
        projection_K = orig_K[index].copy()
        projection_K[0] *= w / SIZE
        projection_K[1] *= h / SIZE
        z, image = render_points(points, colors, c2w[index], projection_K, valid.shape)
        point_hit = np.isfinite(z) & valid
        rows.append(dict(arm=arm, frame=frame, group='early' if index < 4 else 'late',
                         **masked_scores(metric, prediction, target, valid, opacity, point_hit)))
        rect = region_box(region, w, h)
        crops = [data[rect] for data in (prediction, target, valid, opacity, point_hit)]
        regions.append(dict(arm=arm, frame=frame, roi=region, **masked_scores(metric, *crops)))
        predict_bgr = cv2.cvtColor(np.rint(prediction * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        colored_points = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        error = np.mean(np.abs(prediction - target), axis=2)
        heat = cv2.applyColorMap((np.minimum(error * 3, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        heat[~valid] = 0
        for label, pixels in [('target', target_bgr), ('render', predict_bgr), ('error', heat),
                              ('alpha', np.rint(opacity * 255).astype(np.uint8)), ('cloud', colored_points)]:
            save(output / f'{frame}_{label}.png', pixels)
        print(rows[-1], regions[-1], flush=True)

    if arm in HISTORICAL:
        with (root / 'paired_readback/per_view.csv').open(newline='') as file:
            baseline = list(csv.DictReader(file))
        keys = ('psnr', 'ssim', 'lpips_alex')
        parity = max(abs(row[key] - float(old[key])) for row, old in zip(rows, baseline, strict=True) for key in keys)
        if parity > 1e-5:
            raise ValueError(f'History fixed-metric parity error {parity:g} exceeds tolerance')
    else:
        parity = None
    write_rows(output / 'per_view.csv', rows)
    write_rows(output / 'roi.csv', regions)
    write_json(output / 'receipt.json', dict(**receipt, output=identity(output / 'per_view.csv'),
                regions=identity(output / 'roi.csv'), scene=identity(root / 'export/scene.json'),
                cameras=identity(root / 'export/cameras.npz'), mask=identity(views[0]['mask']),
                cloud=identity(root / 'fuse/initial.npz'), lpips_version=torchmetrics_version,
                lpips_weights=[identity(path) for path in weights], historical_metric_parity_max_abs=parity,
                seconds=time.perf_counter() - start, peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30))


@torch.inference_mode()
def walkthrough(run, arm):
    output = run / arm / 'walkthrough'
    output.mkdir(parents=True)
    root = model_root(run, arm)
    start = time.perf_counter()
    views = verify_cameras(root, run)
    scene, model, receipt = load_model(root)
    historical = old_root(run) / 'S80/walkthrough'
    prior_render = read_json(historical / 'render_receipt.json')
    old_route = checked(prior_render['timeline'])
    shutil.copyfile(old_route['path'], output / 'timeline.npz')
    with np.load(output / 'timeline.npz', allow_pickle=False) as file:
        timeline = dict(file)
    anchors = read_json(historical / 'anchors.json')
    shutil.copyfile(historical / 'anchors.json', output / 'anchors.json')
    with (historical / 'anchor_gaps.csv').open(newline='') as file:
        gaps = list(csv.DictReader(file))
    for gap in gaps:
        for key in ('first_video_frame', 'last_video_frame', 'left_anchor_id', 'right_anchor_id'):
            gap[key] = int(gap[key])
        gap['gap_s'] = float(gap['gap_s'])
    norm = scene['world_from_normalized']
    repeated_poses = renderer_pose(timeline['c2w'], np.asarray(norm['center']), norm['meters_per_unit'])
    assert np.array_equal(repeated_poses.astype(np.float32), timeline['c2w_normalized'])
    poses = torch.as_tensor(timeline['c2w_normalized'], device='cuda')
    intrinsics = torch.as_tensor(timeline['K_gsplat'], device='cuda')
    mask, masks = input_mask(views, anchors, root)
    ffmpeg = executable(None)
    movie = output / 'walkthrough.mp4'
    count = len(timeline['frame'])
    metrics, command = encode(ffmpeg, movie, model, poses, intrinsics, mask, count)
    diagnostics = inspect_render(output, timeline, gaps, metrics, model, poses, intrinsics, mask)
    focus = {}
    for region, index in WALK.items():
        rgb, alpha = render_frame(model, poses, intrinsics, index)
        previous, _ = render_frame(model, poses, intrinsics, index - 1)
        save(output / 'samples' / f'{region}_{index:04d}_rgb.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        save(output / 'samples' / f'{region}_{index:04d}_alpha.png', alpha)
        diagnostics['samples'][region] = index
        crop = region_box(region, SIZE, SIZE)
        valid = mask[crop] > 0
        focus[region] = dict(**metrics[index], roi_pixels=int(valid.sum()),
                             roi_alpha_low_pct=100 * float((alpha[crop][valid] < 26).mean()),
                             roi_mean_alpha=float(alpha[crop][valid].mean() / 255),
                             roi_rgb_change_8bit=float(cv2.absdiff(rgb[crop], previous[crop])[valid].mean()))
    write_json(output / 'render_receipt.json', dict(**receipt, timeline=identity(output / 'timeline.npz'),
               historical_timeline=old_route, mask_sources=masks, video=identity(movie), command=command,
               frame_count=count, fps=FPS, width=SIZE, height=SIZE, diagnostics=diagnostics,
               focus=focus, seconds=time.perf_counter() - start))


def decode(run, arm):
    output = run / arm / 'walkthrough'
    receipt = read_json(output / 'render_receipt.json')
    movie = checked(receipt['video'])['path']
    result = validate_mp4(executable(None), executable(None, 'ffprobe'), movie, receipt['frame_count'], output,
                          receipt['diagnostics']['samples'])
    write_json(output / 'decode_receipt.json', dict(video=identity(movie), **result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('evaluate', 'walkthrough', 'decode'))
    parser.add_argument('arm')
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    {'evaluate': evaluate, 'walkthrough': walkthrough, 'decode': decode}[args.stage](args.run.resolve(), args.arm)
