"""Join direct and Isaac scores exactly on the twenty preselected known cameras."""
import csv
from statistics import mean

from scripts.phase10.training.inputs import RUN, read
from .assemble import dump


def join(score, output):
    formal = RUN / "film/formal"
    cameras = [c for c in read(formal / 'dev_plan.json')['frames'] if c['split'] in ('legacy','extra')]
    with (score / 'per_frame.csv').open() as fp:
        direct = {(r['split'], int(r['frame_id']), r['arm']): r for r in csv.DictReader(fp)}
    with (formal / 'native_metrics/per_view_roi.csv').open() as fp:
        native = {(r['label'], r['arm']): r for r in csv.DictReader(fp) if r['region'] == 'full'}
    rows = []
    metrics = ('psnr_db', 'lpips_alex')
    for camera in cameras:
        name = camera['label']
        row = {'camera': name, 'rgb': camera['rgb']}
        for arm in ('R0','H2','M-GS-old','M-GS-new','M-RGB'):
            if arm in ('R0','H2'):
                source = direct[camera['split'], camera['frame'], arm]
                if abs(float(source['rgb_s']) - camera['timestamp_s']) > .000001:
                    raise ValueError(f"Timestamp mismatch at {name}")
            else:
                source = native[name, arm]
                if not source['raw_image'].endswith(camera['rgb']):
                    raise ValueError(f"Unpaired ground truth at {name}")
            for k in metrics:
                row[f'{arm}_{k}'] = float(source[k])
        rows.append(row)
    if len({row['camera'] for row in rows}) != 20:
        raise ValueError("Unexpected native development views")
    with (output / 'matched_cameras.csv').open('w') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    result = {'cameras': len(rows), 'scope': 'All native development cameras, 640x480. Compare arms within each renderer.'}
    for key, old, new in [('direct','R0','H2'),('native','M-GS-old','M-GS-new')]:
        averages = {arm: {k: mean(r[f'{arm}_{k}'] for r in rows) for k in metrics} for arm in (old,new)}
        result[key] = {**averages, 'gain_db': averages[new]['psnr_db'] - averages[old]['psnr_db'],
                       'lpips_reduction_fraction': 1 - averages[new]['lpips_alex'] / averages[old]['lpips_alex'],
                       'lower_lpips_views': sum(r[f'{new}_lpips_alex'] < r[f'{old}_lpips_alex'] for r in rows)}
    dump(output/'matched_cameras.json', result)
