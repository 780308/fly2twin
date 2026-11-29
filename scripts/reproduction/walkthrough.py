"""Render and verify the real-time S20 walkthrough from the complete SH3 export."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
import torch

from fit_scene import load_export
from presentation_video import executable
from recon.gaussian.render import render
from s20_prepare import identity, read_json, write_json
from walkthrough_path import (
    FPS, SIZE, SCENE, build, renderer_K, renderer_pose, write_csv,
)


def fixed_camera_check(root, destination, model, views, center, scale, resolution):
    width, height = resolution
    check_root = destination / 'fixed_cameras'
    check_root.mkdir(exist_ok=True)
    poses = renderer_pose(np.asarray([row['c2w'] for row in views]), center, scale)
    intrinsics = renderer_K(np.asarray([row['K'] for row in views]), width, height)
    poses_gpu = torch.as_tensor(poses, dtype=torch.float32, device='cuda')
    intrinsics_gpu = torch.as_tensor(intrinsics, dtype=torch.float32, device='cuda')
    checks = []
    for index, row in enumerate(views):
        image, _, _ = render(model, poses_gpu[index:index + 1], intrinsics_gpu[index:index + 1], width, height)
        pixels = np.rint(image[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        reference_path = root / 'evaluation/render' / f'{row["id"]}.png'
        reference = cv2.imread(str(reference_path), cv2.IMREAD_COLOR)
        actual = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
        if reference is None or reference.shape != actual.shape:
            raise ValueError(f'Fixed-camera PNG missing or wrong shape: {reference_path}')
        difference = np.abs(actual.astype(np.int16) - reference.astype(np.int16))
        output = check_root / reference_path.name
        if not cv2.imwrite(str(output), actual):
            raise RuntimeError(f'Could not write {output}')
        checks.append(dict(
            frame_id=row['id'], record_ns=row['record_ns'], c2w=row['c2w'],
            c2w_normalized_used=poses_gpu[index].cpu().tolist(), K_native=row['K'],
            K_gsplat_used=intrinsics_gpu[index].cpu().tolist(),
            reference=identity(reference_path), rerender=identity(output),
            compared_pixels=width * height, unequal_pixels=int(np.any(difference != 0, axis=2).sum()),
            max_channel_difference=int(difference.max()),
            mean_channel_difference=float(difference.mean()), equal=bool(np.array_equal(actual, reference)),
        ))
    write_json(destination / 'fixed_camera_check.json', dict(resolution=resolution, views=checks))
    if any(not row['equal'] for row in checks):
        raise RuntimeError('One or more fixed camera PNGs did not match the archived RGB pixels')
    return checks


def input_mask(views, anchors, root):
    ids = {anchor['id'] for anchor in anchors}
    observed_views = [row for row in read_json(root / 'input/views.json') if row['id'] in ids] + views
    files = [identity(Path(path)) for path in sorted({row['mask'] for row in observed_views})]
    if len({item['sha256'] for item in files}) != 1:
        raise ValueError('Frozen walkthrough cameras do not share the same observed image domain')
    mask = cv2.imread(files[0]['path'], cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != (SIZE, SIZE):
        raise ValueError('Walkthrough image domain missing or wrong shape')
    return np.uint8(mask > 0), files


def frame_metrics(rgb, alpha, mask, previous, half_mask):
    middle = slice(SIZE // 4, 3 * SIZE // 4)
    small = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
    alpha_low = cv2.compare(alpha, 26, cv2.CMP_LT)
    alpha_half = cv2.compare(alpha, 128, cv2.CMP_GE)
    missing = cv2.bitwise_and(alpha_low, mask)
    strong = cv2.bitwise_and(alpha_half, mask)
    center_mask = mask[middle, middle]
    features = dict(
        mean_alpha_in_domain=cv2.mean(alpha, mask)[0] / 255,
        alpha_below_0_1_fraction=cv2.countNonZero(missing) / cv2.countNonZero(mask),
        alpha_at_least_0_5_fraction=cv2.countNonZero(strong) / cv2.countNonZero(mask),
        central_alpha_below_0_1_fraction=cv2.countNonZero(missing[middle, middle]) / cv2.countNonZero(center_mask),
        mean_rgb_change_8bit=(None if previous is None else np.mean(cv2.mean(cv2.absdiff(small, previous), half_mask)[:3])),
    )
    return features, small


def render_frame(model, poses, intrinsics, index):
    rgb, alpha, _ = render(model, poses[index:index + 1], intrinsics[index:index + 1], SIZE, SIZE)
    pixels = (torch.cat((rgb[0, ..., :3], alpha[0]), dim=-1).clamp_(0, 1) * 255).round_().to(torch.uint8)
    rgba = pixels.cpu().numpy()
    return np.ascontiguousarray(rgba[..., :3]), np.ascontiguousarray(rgba[..., 3])


def encode(ffmpeg, output, model, poses, intrinsics, mask, frame_count):
    command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
               '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{SIZE}x{SIZE}',
               '-framerate', str(FPS), '-i', 'pipe:0', '-an', '-filter_threads', '1',
               '-c:v', 'libx264', '-threads', '2', '-preset', 'veryfast', '-crf', '18',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output)]
    rows, previous, last_rgb = [], None, None
    half_mask = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        try:
            for i in range(frame_count):
                rgb, alpha = render_frame(model, poses, intrinsics, i)
                row, previous = frame_metrics(rgb, alpha, mask, previous, half_mask)
                row['duplicate_raw_rgb_of_previous'] = last_rgb is not None and np.array_equal(last_rgb, rgb)
                last_rgb = rgb
                process.stdin.write(memoryview(rgb))
                rows.append(row)
                if (i + 1) % 150 == 0 or i + 1 == frame_count:
                    print(f'Rendered {i + 1}/{frame_count} frames', flush=True)
            process.stdin.close()
            if process.wait():
                raise RuntimeError('FFmpeg video encoding failed')
        except BaseException:
            process.terminate()
            raise
    return rows, command


def inspect_render(destination, timeline, gaps, metrics, model, poses, intrinsics, mask):
    weak = np.asarray([row['alpha_below_0_1_fraction'] for row in metrics])
    movement = np.asarray([row['mean_rgb_change_8bit'] for row in metrics[1:]])
    poses_rotation = timeline['c2w'][:, :3, :3]
    angular_step = np.degrees(np.arccos(np.clip(
        (np.einsum('fij,fij->f', poses_rotation[1:], poses_rotation[:-1]) - 1) / 2, -1, 1)))
    distance_step = np.linalg.norm(np.diff(timeline['c2w'][:, :3, 3], axis=0), axis=1)
    capture_ns = timeline['record_ns']
    duration = np.diff(capture_ns) / 1e9
    for index, row in enumerate(metrics):
        row.update({key: values[index].item() for key, values in timeline.items() if values.ndim == 1})
        row['translation_speed_scene_unit_per_s'] = distance_step[index - 1] / duration[index - 1] if index else None
        row['rotation_speed_deg_per_s'] = angular_step[index - 1] / duration[index - 1] if index else None
    write_csv(destination / 'per_frame_quality.csv', metrics)

    window = 2 * FPS
    window_start = int(np.argmax(np.convolve(weak, np.ones(window) / window, mode='valid')))
    worst_frame = int(np.argmax(weak))
    worst_motion = 1 + int(np.argmax(movement))
    for row in gaps:
        first, last = row['first_video_frame'], row['last_video_frame']
        row['mean_alpha_below_0_1_fraction'] = float(weak[first:last + 1].mean())
        row['max_alpha_below_0_1_fraction'] = float(weak[first:last + 1].max())
    write_csv(destination / 'anchor_gaps.csv', gaps)
    largest = sorted(gaps, key=lambda row: row['gap_s'], reverse=True)[:5]
    samples = dict(
        first=0, last=len(metrics) - 1, worst_alpha=worst_frame, worst_two_seconds=window_start + window // 2,
        largest_rgb_change=worst_motion,
    )
    for row in largest:
        label = f'gap_{row["left_anchor_id"]}_{row["right_anchor_id"]}'
        samples[label] = (row['first_video_frame'] + row['last_video_frame']) // 2
    sample_root = destination / 'samples'
    sample_root.mkdir(exist_ok=True)
    for label, frame in samples.items():
        rgb, alpha = render_frame(model, poses, intrinsics, frame)
        paths = {'rgb': cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 'alpha': alpha}
        for suffix, image in paths.items():
            path = sample_root / f'{label}_{frame:04d}_{suffix}.png'
            if not cv2.imwrite(str(path), image):
                raise RuntimeError(f'Could not write {path}')
    return dict(
        metric_domain_pixels=cv2.countNonZero(mask), whole_frame_pixels=SIZE * SIZE,
        alpha_metric='Quantized 8-bit opacity; low <=25/255, strong >=128/255; observed-domain pixel denominator',
        temporal_metric='Mean per-channel absolute RGB change in 8-bit levels at 256×256 on nearest-downsampled observed mask',
        mean_low_alpha_fraction=float(weak.mean()),
        median_low_alpha_fraction=float(np.median(weak)),
        worst_alpha_frame=metrics[worst_frame],
        worst_two_second_window=dict(start=window_start, end=window_start + window - 1,
                                     mean_low_alpha_fraction=float(weak[window_start:window_start + window].mean())),
        largest_rgb_change_frame=metrics[worst_motion],
        largest_translation_speed_frame=metrics[1 + int(np.argmax(distance_step / duration))],
        largest_rotation_speed_frame=metrics[1 + int(np.argmax(angular_step / duration))],
        duplicate_raw_rgb_frame_count=sum(row['duplicate_raw_rgb_of_previous'] for row in metrics),
        outside_capture_corridor_frames=int((~timeline['within_capture_corridor']).sum()),
        largest_anchor_gaps=largest, samples=samples,
    )


def validate_mp4(ffmpeg, ffprobe, filename, frame_count, destination, samples):
    output = subprocess.check_output([ffprobe, '-v', 'error', '-show_streams', '-show_format', '-of', 'json', filename], text=True)
    probe = json.loads(output)
    streams = probe['streams']
    if len(streams) != 1:
        raise ValueError('Walkthrough must contain one continuous video stream')
    stream = streams[0]
    if (stream['codec_name'], stream['width'], stream['height'], stream['pix_fmt'], stream['avg_frame_rate'],
            int(stream['nb_frames']), float(stream['duration'])) != (
            'h264', SIZE, SIZE, 'yuv420p', f'{FPS}/1', frame_count, frame_count / FPS):
        raise ValueError(f'Unexpected MP4 metadata: {stream}')
    output = subprocess.check_output([ffmpeg, '-hide_banner', '-loglevel', 'error', '-xerror', '-nostdin',
                                      '-threads', '2', '-i', filename, '-map', '0:v:0', '-progress', 'pipe:1',
                                      '-nostats', '-f', 'null', '-'], text=True)
    progress = dict(row.split('=', maxsplit=1) for row in output.splitlines() if '=' in row)
    if progress.get('progress') != 'end' or int(progress['frame']) != frame_count:
        raise RuntimeError(f'Full decode failed or counted a different number of frames: {progress}')
    # These PNGs show what the encoded file actually contains at the decisive frames.
    indices = sorted(set(samples.values()))
    selected = '+'.join(f'eq(n,{i})' for i in indices)
    decoded = destination / 'samples' / 'decoded'
    decoded.mkdir(exist_ok=True)
    subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-xerror', '-nostdin', '-y',
                    '-threads', '2', '-i', filename, '-map', '0:v:0', '-vf', f"select='{selected}'",
                    '-fps_mode', 'passthrough', '-threads', '1', str(decoded / 'tmp_%02d.png')], check=True)
    for number, index in enumerate(indices, start=1):
        (decoded / f'tmp_{number:02d}.png').replace(decoded / f'frame_{index:04d}.png')
    return dict(ffprobe=probe, full_decode_progress=progress, decoded_sample_frames=indices)


def git(repo, *arguments):
    return subprocess.check_output(['git', '-C', str(repo), *arguments], text=True).strip()


@torch.inference_mode()
def run(work, destination, ffmpeg_path):
    root = work / SCENE
    destination.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    scene = read_json(root / 'export/scene.json')
    evaluation = read_json(root / 'evaluation/summary.json')
    normalization = scene['world_from_normalized']
    center = np.asarray(normalization['center'])
    scale = normalization['meters_per_unit']
    model_ref = identity(root / 'export' / scene['preferred_model']['path'])
    if (scene['preferred_model']['sh_degree'], scene['preferred_model']['full_sh'], scene['gaussian_count'],
            evaluation['model_points'], evaluation['ply_sha256']) != (3, True, 714264, 714264, model_ref['sha256']):
        raise ValueError('Source must match the full 714,264-Gaussian SH3 export and fixed evaluation')
    timeline, gaps, anchors, tests, ledger = build(root, scene)
    mask, mask_sources = input_mask(tests, anchors, root)
    np.savez_compressed(destination / 'walkthrough_cameras.npz', **timeline)
    write_json(destination / 'walkthrough_anchors.json', anchors)
    frame_count = len(timeline['frame'])
    ffmpeg, ffprobe = (executable(ffmpeg_path, name) for name in ('ffmpeg', 'ffprobe'))
    pending = destination / '.walkthrough-render.mp4'
    lock_path = work / 'environment/continuation/gpu.lock'
    with lock_path.open('a') as lock:
        print('Waiting for GPU lock', flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        start = time.monotonic()
        gpu_before = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.free,memory.used',
                                             '--format=csv,noheader'], text=True).strip()
        print(gpu_before, flush=True)
        model = load_export(Path(model_ref['path']), center, scale)
        if model['shN'].shape != (714264, 15, 3):
            raise ValueError('Loaded PLY did not contain all SH3 coefficients')
        checks = fixed_camera_check(root, destination, model, tests, center, scale, evaluation['resolution'])
        print(f'{len(checks)}/{len(checks)} fixed-camera RGB PNGs match', flush=True)
        poses = torch.from_numpy(timeline['c2w_normalized']).cuda()
        intrinsics = torch.from_numpy(timeline['K_gsplat']).cuda()
        rows, ffmpeg_command = encode(ffmpeg, pending, model, poses, intrinsics, mask, frame_count)
        diagnostics = inspect_render(destination, timeline, gaps, rows, model, poses, intrinsics, mask)
        gpu_seconds = time.monotonic() - start
    final = destination / 'walkthrough.mp4'
    validation = validate_mp4(ffmpeg, ffprobe, pending, frame_count, destination, diagnostics['samples'])
    validation['ffprobe']['format']['filename'] = str(final)
    pending.replace(final)
    write_json(destination / 'walkthrough_quality.json', diagnostics)
    write_json(destination / 'walkthrough_video_check.json', validation)
    repo = Path(__file__).resolve().parents[2]
    import gsplat
    write_json(destination / 'walkthrough_manifest.json', dict(
        source_commit=git(repo, 'rev-parse', 'HEAD'), worktree_status=git(repo, 'status', '--short'),
        source_files=[identity(path) for path in (
            Path(__file__), Path(__file__).with_name('walkthrough_path.py'), Path(__file__).with_name('fit_scene.py'),
            repo / 'recon/gaussian/render.py', repo / 'recon/geometry/transforms.py',
            root / 'input/views.json', root / 'input/selection.json', root / 'export/cameras.npz',
            root / 'train/config.json', root / 'export/scene.json', root / 'evaluation/summary.json')],
        model=model_ref, model_gaussians=714264, sh_degree=3, historical_split_ledger=ledger,
        mask_sources=mask_sources, fixed_camera_check='fixed_camera_check.json',
        anchor_count=len(anchors), anchor_ids=[row['id'] for row in anchors],
        control_ids=[row['id'] for row in tests], source_timestamps_ns=[int(timeline['record_ns'][i]) for i in (0, -1)],
        source_elapsed_s=timeline['capture_elapsed_s'][-1], video_frames=frame_count,
        resolution=[SIZE, SIZE], fps=FPS, playback_duration_s=frame_count / FPS,
        motion='Linear position, shortest-path quaternion SLERP in original record time; exact first and last source poses',
        camera='OpenCV c2w, native integer-centered K, normalized renderer c2w and half-pixel-centered renderer K',
        normalization=normalization, coordinate_units='arbitrary scene units',
        renderer='gsplat classic pinhole RGB, black background, unpacked, near .01 normalized, far 1e10, SH3',
        rendering_near_plane_scene_units=0.01 * scale, gsplat_version=gsplat.__version__, torch_version=torch.__version__,
        ffmpeg_version=subprocess.check_output([ffmpeg, '-version'], text=True).splitlines()[0],
        ffmpeg_command=ffmpeg_command, gpu_lock=str(lock_path), gpu_before=gpu_before, gpu_seconds=gpu_seconds,
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        files={name: identity(destination / name) for name in (
            'walkthrough.mp4', 'walkthrough_cameras.npz', 'walkthrough_anchors.json', 'per_frame_quality.csv',
            'anchor_gaps.csv', 'walkthrough_quality.json', 'walkthrough_video_check.json', 'fixed_camera_check.json')},
    ))
    print(f'Verified {frame_count} decoded frames in {final}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=os.environ.get('FLY2TWIN_WORK'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--ffmpeg')
    args = parser.parse_args()
    if args.work is None:
        parser.error('Set FLY2TWIN_WORK by activating the environment or pass --work')
    work = args.work.resolve()
    output = args.output or work / 'progress/round2/video'
    run(work, output.resolve(), args.ffmpeg)
