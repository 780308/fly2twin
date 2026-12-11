"""Assemble the offline visual comparison, full Gaussian assets and synchronized patrol films."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

from PIL import Image

REPO = Path(__file__).resolve().parents[3]
DOCS = REPO / 'study/phase9/2026-12-11'
P0 = DOCS / 'P0_tum_3dgs'


def link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)
    return str(target)


def poster(source, target):
    with Image.open(source) as image:
        image.thumbnail((1152, 720))
        image.convert('RGB').save(target, quality=87)


def populate(run, media, engineering, out):
    shutil.copy2(Path(__file__).with_name('index.html'), out / 'index.html')
    for filename in ['kings_hall_long_range_robot_patrol.mp4', 'top_down_long_route.mp4',
                     'technical_route_overlay.mp4', 'physics_validation.json', 'trajectory.csv',
                     'video_receipt.json']:
        link_or_copy(media / filename, out / filename)
    for arm in ['T1', 'T2']:
        shutil.copytree(run / f'visual_{arm.lower()}_001/export', out / arm, copy_function=link_or_copy)
        link_or_copy(run / 'visual_web_001' / f'{arm}_full_sh3.spz', out / arm / 'gaussians.spz')
    viewer = out / 'viewer'
    viewer.mkdir()
    for dirname in ['src', 'vendor']:
        shutil.copytree(REPO / 'viewer' / dirname, viewer / dirname)
    shutil.copy2(REPO / 'viewer/index.html', viewer / 'index.html')
    shutil.copytree(P0 / 'visual_comparison', out / 'comparison')
    link_or_copy(run / 'visual_video_002/tum_3dgs_progress.mp4', out / 'tum_3dgs_progress.mp4')
    link_or_copy(engineering / 'tum_t0_t2_physx_composite.mp4', out / 'tum_engineering_compare.mp4')
    link_or_copy(engineering / 'composite_receipt.json', out / 'engineering_video_receipt.json')
    link_or_copy(run / 'eng_pair_001/pair_readback.json', out / 'engineering_physics.json')
    shutil.copy2(P0 / 'metrics.csv', out / 'tum_metrics.csv')
    shutil.copy2(DOCS / 'P3_outdoor1_metric/trajectory_map.png', out / 'outdoor.png')
    shutil.copy2(DOCS / 'P2_s20_calibration/heldout_validation/high_582_backwall_floor.jpg',
                 out / 'calibration_582.jpg')
    poster(run / 'nav_castle_record_005/frames/000210.png', out / 'castle.webp')
    poster(engineering / 'frames/000080.png', out / 'tum_engineering.webp')
    shutil.copy2(Path(__file__).with_name('sources.md'), out / 'sources.md')
    files = sorted(path for path in out.rglob('*') if path.is_file())
    with (out / 'artifacts.sha256').open('w') as manifest:
        for path in files:
            digest = hashlib.sha256()
            with path.open('rb') as source:
                for chunk in iter(lambda: source.read(1 << 20), b''):
                    digest.update(chunk)
            manifest.write(f'{digest.hexdigest()}  {path.relative_to(out)}\n')


def build(run, media, engineering, out):
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        staging = Path(temp) / 'delivery'
        staging.mkdir()
        populate(run, media, engineering, staging)
        staging.rename(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ['run', 'media', 'engineering', 'out']:
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    build(args.run, args.media, args.engineering, args.out)
