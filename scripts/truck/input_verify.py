#!/usr/bin/env python3
"""Verify downloaded Truck assets and register each source version separately."""
import argparse
from binascii import crc32
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from zipfile import ZipFile

import numpy as np
from PIL import Image
from plyfile import PlyData

from input_sources import FILES, INRIA, OBSERVED_BYTES, OFFICIAL_GT_BUNDLE, read_official_mapping
from input_prepare import save_contact_sheet, save_json


def link_cached(cache, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not destination.samefile(cache):
            raise ValueError(f'Existing source is different from verified cache: {destination}')
    else:
        destination.symlink_to(cache.resolve())
    return destination


def video_verification(video, output, ffprobe, ffmpeg):
    video_stream = subprocess.run([
        ffprobe, '-v', 'error', '-select_streams', 'v:0', '-show_streams', '-show_format', '-of', 'json', str(video),
    ], check=True, capture_output=True, text=True)
    media = json.loads(video_stream.stdout)
    if len(media['streams']) != 1:
        raise ValueError(f'Missing primary video stream in {video}')
    stream = media['streams'][0]
    duration = float(media['format']['duration'])
    if min(stream['width'], stream['height'], duration) <= 0:
        raise ValueError('Invalid video size or duration')
    pts = []
    time_base = Fraction(stream['time_base'])
    log = output / 'full_decode.log'
    with log.open('w') as diagnostics:
        subprocess.run([ffmpeg, '-hide_banner', '-nostdin', '-v', 'info', '-xerror', '-threads', '8',
                        '-i', str(video), '-map', '0:v:0', '-vf', 'showinfo', '-an',
                        '-fps_mode', 'passthrough', '-f', 'null', '-'],
                       stderr=diagnostics, stdout=subprocess.DEVNULL, check=True)
    with log.open() as diagnostics:
        frames = re.compile(r'\[Parsed_showinfo[^]]*\].*\bn:\s*(\d+)\s+pts:\s*(-?\d+)')
        for line in diagnostics:
            row = frames.search(line)
            if row:
                frame, timestamp = map(int, row.groups())
                if frame != len(pts) or (pts and timestamp <= pts[-1]):
                    raise ValueError(f'Non-increasing decoded presentation order near frame {frame}')
                pts.append(timestamp)
    if not pts or (stream.get('nb_frames') not in (None, 'N/A') and len(pts) != int(stream['nb_frames'])):
        raise ValueError('Unexpected count from full video decode')
    with (output / 'video_frame_pts.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('source_frame_index', 'pts', 'time_base', 'timestamp_ns'))
        writer.writerows((index, p, str(time_base), round(p * time_base * 10 ** 9)) for index, p in enumerate(pts))
    sample_rows = []
    for label, p in zip(('first', 'middle', 'last'), (pts[0], pts[len(pts) // 2], pts[-1])):
        image = output / f'{label}.jpg'
        completed = subprocess.run([ffmpeg, '-hide_banner', '-nostdin', '-v', 'error', '-xerror', '-threads', '8',
                                    '-ss', str(float((p - pts[0]) * time_base)), '-i', str(video),
                                    '-map', '0:v:0', '-frames:v', '1', '-y', str(image)],
                                   check=True, capture_output=True)
        if not image.exists():
            raise RuntimeError(f'End-to-end frame seek did not produce {image}: {completed.stderr.decode()}')
        with Image.open(image) as decoded:
            decoded.load()
        sample_rows.append({'path': str(image), 'pts': p, 'time_base': str(time_base)})
    save_contact_sheet([Path(row['path']) for row in sample_rows], ['first', 'middle', 'last'],
                       output / 'video_contact_sheet.jpg', columns=3, count=3)
    return {
        'media': media, 'decode': 'pass', 'ffmpeg_xerror_decode_count': len(pts), 'time_base': str(time_base),
        'monotonic_pts': True, 'pts_csv': str(output / 'video_frame_pts.csv'), 'samples': sample_rows,
    }


def extract_sampled_images(path, output):
    if output.exists():
        return
    staging = output.with_name(output.name + '.part')
    staging.mkdir(parents=True, exist_ok=True)
    with ZipFile(path) as archive:
        for row in archive.infolist():
            if row.is_dir() or Path(row.filename).suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                continue
            relative = Path(row.filename)
            final = (staging / relative).resolve()
            if not final.is_relative_to(staging.resolve()):
                raise ValueError(f'Unsafe path in official sample ZIP: {row.filename}')
            final.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(row) as source, final.open('wb') as destination:
                shutil.copyfileobj(source, destination)
    if not any(staging.rglob('*.jpg')) and not any(staging.rglob('*.png')):
        raise ValueError('Sampled image archive has no supported RGB files')
    staging.replace(output)


def official_samples(archive, directory, pts_csv, mapping):
    images_dir = directory / 'images'
    extract_sampled_images(archive, images_dir)
    pairs = []
    for image in images_dir.rglob('*'):
        if image.suffix.lower() not in ('.jpg', '.jpeg', '.png') or not image.is_file():
            continue
        numeric_tail = re.search(r'(\d+)$', image.stem)
        if numeric_tail is None:
            raise ValueError(f'Cannot identify numeric order for sampled image {image}')
        pairs.append((int(numeric_tail.group(1)), image))
    pairs.sort()
    ids = [image_id for image_id, _ in pairs]
    if not ids or ids != list(range(ids[0], ids[0] + len(ids))):
        raise ValueError(f'Nonconsecutive official frame filenames: {ids}')
    mapping_rows, expected_video_frames = read_official_mapping(mapping) if mapping else ([], None)
    if mapping_rows and len(mapping_rows) != len(ids):
        raise ValueError('Official sample ZIP image count differs from reference mapping')
    pts = {}
    if pts_csv and pts_csv.exists():
        with pts_csv.open() as handle:
            pts = {int(row['source_frame_index']): row for row in csv.DictReader(handle)}
        if expected_video_frames is not None and len(pts) != expected_video_frames:
            raise ValueError(f'Decoded raw frames {len(pts)} differ from reference mapping {expected_video_frames}')
    rows, dimensions = [], set()
    for ordinal, (image_id, image) in enumerate(pairs):
        with Image.open(image) as decoded:
            decoded.load()
            if decoded.mode != 'RGB':
                raise ValueError(f'Expected RGB in {image}')
            dimensions.add(decoded.size)
        raw_id = mapping_rows[ordinal] if mapping_rows else None
        raw = pts.get(raw_id, {})
        rows.append({
            'source_version': 'official_tnt_samples', 'official_sample_index': ordinal, 'filename_index': image_id,
            'original_image_name': image.relative_to(images_dir).as_posix(), 'path': str(image),
            'image_sha256': hashlib.sha256(image.read_bytes()).hexdigest(),
            'video_index_from_website_recipe': ordinal * 2997 // 100,
            'video_index_from_reference_mapping': raw_id, 'raw_video_pts': raw.get('pts'),
            'raw_video_time_base': raw.get('time_base'), 'raw_video_timestamp_ns': raw.get('timestamp_ns'),
            'reference_camera_index': ordinal if mapping_rows else None,
        })
    with (directory / 'frame_map.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_contact_sheet([image for _, image in pairs], [str(i) for i in range(len(pairs))],
                       directory / 'contact_sheet.jpg')
    return {'images': len(pairs), 'resolution': [list(r) for r in sorted(dimensions)],
            'decoded': True, 'reference_mapping_available': bool(mapping_rows),
            'raw_video_pts_available_for_reference_frames': bool(pts and mapping_rows),
            'raw_video_cross_version_pixel_match': 'pending'}


def compare_official_fragments(archive, fragments):
    comparison = []
    if not fragments.is_dir():
        return comparison
    with archive.open('rb') as received:
        for path in sorted(fragments.iterdir()):
            byte_range = re.fullmatch(r'(\d+)-(\d+)(?:\.part)?', path.name)
            if not byte_range or path.stat().st_size == 0:
                continue
            start, end = map(int, byte_range.groups())
            size = path.stat().st_size
            if size > end - start + 1:
                raise ValueError(f'Official fragment extends past its range {path}')
            received.seek(start)
            with path.open('rb') as source:
                for chunk in iter(lambda: source.read(4 * 1024 * 1024), b''):
                    if chunk != received.read(len(chunk)):
                        raise ValueError(f'Published image ZIP differs from official HTTP fragment at {start}')
            comparison.append({'offset': start, 'bytes_equal': size})
    return comparison


def validate_auxiliary(path):
    if path.suffix == '.ply':
        vertices = PlyData.read(path, mmap='r')['vertex'].data
        if not len(vertices) or not all(np.isfinite(vertices[axis]).all() for axis in ('x', 'y', 'z')):
            raise ValueError(f'Invalid PLY vertices in {path}')
        return {'point_count': len(vertices),
                'bbox': [[float(fun(vertices[axis])) for axis in ('x', 'y', 'z')] for fun in (np.min, np.max)]}
    if path.suffix == '.log':
        lines = path.read_text().splitlines()
        if not lines or len(lines) % 5:
            raise ValueError(f'Malformed 5-line pose records in {path}')
        header = np.array([list(map(int, line.split())) for line in lines[::5]])
        matrices = np.array([[list(map(float, line.split())) for line in lines[i + 1:i + 5]]
                             for i in range(0, len(lines), 5)])
        if header.shape != (len(matrices), 3) or matrices.shape[1:] != (4, 4) or not np.isfinite(matrices).all():
            raise ValueError(f'Invalid pose records in {path}')
        valid = np.all(np.isclose(matrices[:, 3], [0, 0, 0, 1]), axis=1)
        return {'poses': len(matrices), 'homogeneous_bottom_rows': int(valid.sum()),
                'first_header': header[0].tolist(), 'last_header': header[-1].tolist()}
    if path.name == 'Truck_trans.txt':
        matrix = np.loadtxt(path)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1]):
            raise ValueError(f'Invalid 4x4 reference transform in {path}')
        singular = np.linalg.svd(matrix[:3, :3], compute_uv=False)
        if not np.allclose(singular, singular[0]) or np.linalg.det(matrix[:3, :3]) <= 0:
            raise ValueError(f'Non-similarity transform in {path}')
        return {'reference_to_gt_scale': float(np.mean(singular))}
    if path.name == 'Truck_mapping_reference.txt':
        raw, source_frames = read_official_mapping(path)
        diff = np.array(raw) - np.arange(len(raw)) * 2997 // 100
        return {'samples': len(raw), 'source_frames': source_frames, 'first_pair': [0, raw[0]],
                'last_pair': [len(raw) - 1, raw[-1]], 'different_from_website_formula': int(np.count_nonzero(diff)),
                'raw_index_minus_website_formula_range': [int(diff.min()), int(diff.max())]}
    if path.suffix == '.json':
        crop = json.loads(path.read_text())
        return {'crop_axis': crop['orthogonal_axis'], 'vertices': len(crop['bounding_polygon'])}
    return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    parser.add_argument('--ffprobe', default='ffprobe')
    args = parser.parse_args()
    data = args.data.resolve()
    downloads = data / 'downloads'
    raw_dir = data / 'sources/truck_tnt_raw'
    official_dir = data / 'sources/truck_tnt_samples'
    gt_dir = data / 'sources/truck_tnt_gt'
    details = {}
    missing_blockers = data / 'download_blockers.json'
    blockers = json.loads(missing_blockers.read_text()) if missing_blockers.exists() else {}
    bundle_manifest = downloads / 'truck_gt_bundle_member_manifest.json'
    bundle_members = json.loads(bundle_manifest.read_text())['members'] if bundle_manifest.exists() else {}
    pts_csv = raw_dir / 'video_frame_pts.csv'
    reference_mapping = downloads / 'Truck_mapping_reference.txt'
    mapping = reference_mapping if reference_mapping.is_file() else None
    for name, entry in FILES.items():
        source = INRIA if entry is None else OFFICIAL_GT_BUNDLE
        if entry and entry[0]:
            source = f'https://drive.google.com/file/d/{entry[0]}/view'
        if entry and entry[1]:
            source += f'?resourcekey={entry[1]}'
        verification = downloads / f'{name}.verification.json'
        record = {'source_url': source, 'status': 'pending'}
        if name in OBSERVED_BYTES:
            record['expected_bytes'] = OBSERVED_BYTES[name]
        if name in blockers:
            record['status'] = 'blocked_at_source'
            record['last_blocker'] = blockers[name]
        ranges = downloads / f'{name}.ranges'
        if ranges.is_dir():
            record['retained_partial_bytes'] = sum(path.stat().st_size for path in ranges.iterdir() if path.is_file())
        details[name] = record
        if not verification.is_file() or not (downloads / name).is_file():
            staged = official_dir / 'member_verification.json'
            if name == 'Truck.zip' and staged.is_file() and (official_dir / 'images').is_dir():
                record['staged_image_verification'] = json.loads(staged.read_text())
                record['dataset_check'] = official_samples(downloads / name, official_dir, pts_csv, mapping)
                record['status'] = 'all_jpeg_members_verified_archive_pending'
            continue
        record.update(json.loads(verification.read_text()))
        record['status'] = 'transfer_verified'
        file = downloads / name
        record['cache'] = str(file)
        if name in bundle_members:
            checksum = 0
            with file.open('rb') as handle:
                for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
                    checksum = crc32(chunk, checksum)
            member = bundle_members[name]
            if member['bytes'] != file.stat().st_size or member['crc32'] != f'{checksum:08x}':
                raise ValueError(f'{name} differs from the independently published GT ZIP member')
            record['reference_bundle_member_crc32'] = member['crc32']
        if name == 'Truck.mp4':
            raw_dir.mkdir(parents=True, exist_ok=True)
            record['dataset_check'] = video_verification(file, raw_dir, args.ffprobe, args.ffmpeg)
            link_cached(file, raw_dir / name)
        elif name == 'Truck.zip':
            target = link_cached(file, official_dir / name)
            record['dataset_check'] = official_samples(target, official_dir, pts_csv, mapping)
            record['official_download_fragment_comparison'] = compare_official_fragments(
                file, downloads / 'Truck.zip.google-drive.ranges')
        elif name.startswith('Truck'):
            target = link_cached(file, gt_dir / name)
            record['dataset_check'] = validate_auxiliary(target)

    inria = data / 'prepared/A/observation_reprojection.json'
    if inria.is_file():
        prepared = json.loads(inria.read_text())
        details['tandt_db.zip']['truck_prepared'] = {
            k: prepared[k] for k in ('registered_frames', 'resolution', 'train_frames', 'development_frames', 'sparse_points')
        }
    save_json(data / 'dataset_sources.json', details)
    inventory_fields = ('status', 'cache', 'last_blocker', 'truck_prepared', 'expected_bytes', 'retained_partial_bytes')
    save_json(data / 'data_inventory.json',
              {name: {k: v for k, v in row.items() if k in inventory_fields} for name, row in details.items()})


if __name__ == '__main__':
    main()
