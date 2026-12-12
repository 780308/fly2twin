"""Verify package contents, frame timing and, optionally, archived server inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as fp:
        for block in iter(lambda: fp.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def check_file(path, expected, size=None):
    if size is not None and path.stat().st_size != size:
        raise ValueError(f'Incorrect byte count: {path}')
    if sha256(path) != expected:
        raise ValueError(f'Incorrect SHA-256: {path}')


def verify(root, server):
    evidence = root / 'evidence'
    manifest = json.loads((evidence / 'artifact_manifest.json').read_text())
    for row in manifest['files']:
        path = (root / row['path']).resolve()
        if root not in path.parents:
            raise ValueError(f'Invalid package path: {path}')
        check_file(path, row['sha256'], row['size'])
    config = json.loads((evidence / 'selected_config.json').read_text())
    lock = json.loads((evidence / 'decision_lock.json').read_text())
    check_file(root / 'model/best_full_gaussians.ply', lock['models'][lock['selected_model']]['sha256'])
    metrics = json.loads((evidence / 'film_metrics.json').read_text())
    if metrics['film_arm'] != config['film_arm']:
        raise ValueError('Wrong primary film')
    with (evidence / 'frame_manifest.csv').open() as fp:
        main = list(csv.DictReader(fp))
    if len(main) != 602:
        raise ValueError('Incomplete main film manifest')
    total = 0
    for arm, take in metrics['takes'].items():
        records = (evidence / f'{arm}_frames.jsonl').read_text().splitlines()
        if len(records) != len(main):
            raise ValueError(f'Incomplete ledger for {arm}')
        for i, line in enumerate(records):
            frame = json.loads(line)
            if frame['index'] != i or frame['tick'] != 4*i or abs(frame['t_s']-i/30) > 1e-7:
                raise ValueError(f'Frame clock mismatch for {arm} at frame {i}')
            render = frame['render']
            source = Path(take['scene']) / render['file']
            if arm == config['film_arm'] and (
                    int(main[i]['tick']) != frame['tick'] or main[i]['sha256'] != render['sha256']
                    or main[i]['source_png'] != str(source)):
                raise ValueError(f'Primary manifest mismatch at frame {i}')
            if server:
                check_file(source, render['sha256'])
            total += 1
    if server:
        for row in manifest['external_artifacts']:
            check_file(Path(row['path']), row['sha256'], row['size'])
    print(json.dumps(dict(status='PASS', package_files=len(manifest['files']), ledgers=len(metrics['takes']),
                          frames=total, checked_external_files=len(manifest['external_artifacts']) if server else 0,
                          checked_source_png=total if server else 0)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--server', action='store_true')
    args = parser.parse_args()
    verify(args.directory.resolve(), args.server)
