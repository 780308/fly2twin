"""Release only the forty blind RGB inputs expressly permitted by the committed Phase XVI lock."""

import argparse
import json
from pathlib import Path
import re
import resource
import subprocess
from time import perf_counter

from scripts.phase12.runtime import REPO, now, read, sha, write
from .gallery_sandbox import require_file, run_isolated


LOCK = 'study/phase16/evidence/locks/confirmation.json'
ROLE = 'new_queries_rgb'
SCENE = 'kings_hall'
SOURCE_SHA256 = 'b14e29e17f5e31d86a1002eefd77b7d345b265006481739ae480a847e6623f56'
QUERY_IDS = [f'new{section}_{i:02d}_h018' for section in range(4) for i in range(10)]
RELEASE_SOURCES = {
    'scripts/phase15/room.py', 'scripts/phase15/room_sensor.py',
    'scripts/phase16/gallery_sandbox.py', 'scripts/phase16/holdout_release.py',
}


def authorize(commit, source, geometry, out):
    if not re.fullmatch(r'[a-f0-9]{40}', commit or ''):
        raise ValueError('Release requires the exact committed Phase XVI confirmation lock')
    subprocess.run(['git', 'merge-base', '--is-ancestor', commit, 'HEAD'], cwd=REPO, check=True)
    frozen_bytes = subprocess.check_output(['git', 'show', f'{commit}:{LOCK}'], cwd=REPO)
    if require_file(REPO / LOCK).read_bytes() != frozen_bytes:
        raise ValueError('The committed confirmation lock differs from the working copy')
    record = json.loads(frozen_bytes)['release']
    sources = record['sources']
    if (record['role'] != ROLE or record['source_sha256'] != SOURCE_SHA256
            or record['output'] != str(out.resolve()) or not RELEASE_SOURCES <= sources.keys()):
        raise ValueError('Confirmation lock does not grant this single query RGB release')
    for name, digest in sources.items():
        path = require_file(REPO / name)
        if not path.is_relative_to(REPO) or sha(path) != digest:
            raise ValueError(f'Implementation no longer matches the confirmation lock: {name}')
    actual_geometry = require_file(geometry / 'geometry.json')
    poses = require_file(geometry / 'poses.json')
    if (sha(source) != SOURCE_SHA256 or sha(actual_geometry) != record['geometry_sha256']
            or sha(poses) != record['poses_sha256']):
        raise ValueError('The allowed source asset or sealed geometry identity changed')
    design = read(actual_geometry)
    if (design['status'] != 'PASS' or design['scene'] != SCENE or not design['no_render']
            or design['new_pose_n'] != len(QUERY_IDS) or design['raw_glb_sha256'] != SOURCE_SHA256
            or design['poses_sha256'] != record['poses_sha256']):
        raise ValueError('Release requires the sealed four-by-ten geometry-only design')
    return poses, {
        'role': ROLE, 'scene': SCENE, 'freeze_commit': commit, 'lock_sha256': sha(REPO / LOCK),
        'poses_sha256': record['poses_sha256'], 'geometry_sha256': record['geometry_sha256'],
        'source_sha256': SOURCE_SHA256, 'output': str(out.resolve()),
    }


def render(source, poses, out, authorized_sha):
    import numpy as np
    from PIL import Image
    from scripts.phase15.room import validate_frames
    from scripts.phase15.room_sensor import Room

    if sha(poses) != authorized_sha:
        raise ValueError('Isolated renderer received different poses from those authorized')
    plan = read(poses)
    frames = plan['frames']
    if ([r['id'] for r in frames] != QUERY_IDS or any(r['height_m'] != .18 for r in frames)
            or any(r['segment'] != r['id'].split('_')[0] for r in frames)):
        raise ValueError('Unexpected confirmation query roster')
    validate_frames(plan, [r | {'id': r['id'].replace('new', 'confirm', 1)} for r in frames])
    started = perf_counter()
    scene = Room(source, color=True)
    calibration = np.asarray(plan['K'])
    (out / 'rgb').mkdir()
    products = []
    for frame in frames:
        key = frame['id']
        rgb, _ = scene.render(calibration, np.asarray(frame['c2w'], dtype=np.float64))
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError(f'Sensor returned invalid RGB8 for {key}')
        relative = f'rgb/{key}.png'
        Image.fromarray(rgb).save(out / relative, compress_level=1)
        products.append({'id': key, 'rgb': relative, 'sha256': {'rgb': sha(out / relative)}})
    write(out / 'manifest.json', {
        'status': 'PASS', 'role': ROLE, 'scene': SCENE, 'K': plan['K'], 'width': 640, 'height': 480,
        'pixel_centres': 'integer', 'frames': products, 'total': len(products),
    })
    write(out / 'render_receipt.json', {
        'elapsed_s': perf_counter() - started, 'finished': now(), 'source_sha256': SOURCE_SHA256,
        'poses_sha256': authorized_sha, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'renderer': 'Phase XV Room, Open3D/Embree positive first opaque surface, unlit texture RGB8',
        'rendered_png_sha256': {row['rgb']: row['sha256']['rgb'] for row in products},
    })


def validate_output(out, approved):
    blind, renderer = (read(out / name) for name in ('manifest.json', 'render_receipt.json'))
    if (blind['role'] != approved['role'] or blind['scene'] != approved['scene'] or blind['status'] != 'PASS'
            or blind['total'] != len(QUERY_IDS) or [r['id'] for r in blind['frames']] != QUERY_IDS
            or renderer['source_sha256'] != approved['source_sha256']
            or renderer['poses_sha256'] != approved['poses_sha256']):
        raise ValueError('The existing confirmation output no longer has its approved identity')
    index = {}
    for row in blind['frames']:
        name = f'rgb/{row["id"]}.png'
        if set(row) != {'id', 'rgb', 'sha256'} or row['rgb'] != name or set(row['sha256']) != {'rgb'}:
            raise ValueError('Unexpected entry in the RGB-only manifest')
        digest = sha(require_file(out / name))
        if digest != row['sha256']['rgb']:
            raise ValueError(f'Confirmation RGB digest mismatch: {name}')
        index[name] = digest
    if sorted(index) != sorted(str(p.relative_to(out)) for p in (out / 'rgb').iterdir()):
        raise ValueError('An unexpected file is present in the blind RGB directory')
    if index != renderer['rendered_png_sha256']:
        raise ValueError('Confirmation PNG set differs from the render receipt')
    if set(blind) != {'status', 'role', 'scene', 'K', 'width', 'height', 'pixel_centres', 'frames', 'total'}:
        raise ValueError('The blind manifest includes unexpected fields')
    reads = read(out / 'reads.json')['data_read_only']
    if ({name: row['sha256'] for name, row in reads.items()} != {
            '/input/room.glb': approved['source_sha256'], '/input/poses.json': approved['poses_sha256']}):
        raise ValueError('Confirmation renderer input permissions do not match the lock')
    return dict(approved, manifest_sha256=sha(out / 'manifest.json'), reads_sha256=sha(out / 'reads.json'),
                renderer_receipt_sha256=sha(out / 'render_receipt.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-commit')
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--authorized-poses-sha256', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.authorized_poses_sha256:
        if (args.source, args.geometry, args.out) != (Path('/input/room.glb'), Path('/input/poses.json'), Path('/output')):
            raise ValueError('Internal renderer requires its designated read-only mounts')
        render(args.source, args.geometry, args.out, args.authorized_poses_sha256)
        return
    poses, approved = authorize(args.freeze_commit, require_file(args.source), args.geometry, args.out)
    receipt = args.out / 'release_receipt.json'
    if args.verify or args.out.exists():
        if read(require_file(receipt)) != validate_output(args.out, approved):
            raise ValueError('The existing run no longer matches its original release receipt')
        print(f'VERIFIED {ROLE}: {len(QUERY_IDS)}')
        return
    run_isolated(args.out, 'scripts.phase16.holdout_release', [
        '--source', '/input/room.glb', '--geometry', '/input/poses.json', '--out', '/output',
        '--authorized-poses-sha256', approved['poses_sha256'],
    ], {'/input/room.glb': args.source, '/input/poses.json': poses})
    write(receipt, validate_output(args.out, approved))
    print(f'PASS {ROLE}: {len(QUERY_IDS)}')


if __name__ == '__main__':
    main()
