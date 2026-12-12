"""Write SHA-256 inventories for the Phase IX repository and server evidence."""
import argparse
import hashlib
from pathlib import Path


def write_manifest(root, files, output):
    with output.open('w') as manifest:
        for path in sorted(files):
            if path == output or not path.is_file():
                continue
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b''):
                    digest.update(chunk)
            manifest.write(f'{digest.hexdigest()}  {path.relative_to(root)}\n')


def completion_files(root):
    # Bundle contents are verified by their own manifests. The private session
    # transcript, transient display sockets and shader caches are not deliverables.
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            if folder.suffix == '.time':
                yield folder
            continue
        if folder.name.startswith(('session_recovery_', 'native_rtx_cache_', 'completion_http_')):
            continue
        if folder.name.startswith('completion_delivery_'):
            yield folder / 'artifacts.sha256'
            continue
        for path in folder.rglob('*'):
            if any(part in {'__pycache__', 'cache_snapshot', 'relocated_delivery_003_tum_usd'}
                   for part in path.relative_to(root).parts):
                continue
            if path.is_file():
                yield path


def main(run, completion=None):
    repo = Path(__file__).resolve().parents[3]
    docs = repo / 'study/phase9/2026-12-11'
    # The delivery manifest verifies every local viewer asset. Per-frame PNG identities
    # live in the native ledger and were checked against the entire captured sequence.
    patterns = [
        'delivery_001/artifacts.sha256', 'delivery_browser_001/browser_receipt.json',
        'nav_castle_record_005/{case_spec.json,capture_receipt.json,native_frames.jsonl,rigid_link_poses.jsonl}',
        'nav_castle_record_005/contacts_*.csv', 'nav_castle_media_001/*.mp4',
        'nav_castle_media_001/{video_receipt.json,physics_validation.json,trajectory.csv}',
        'nav_castle_usd_001/*', 'nav_tum_usd_002/*', 'nav_castle_map_003/*.npz',
        'nav_tum_map_002/*.npz', 'nav_tum_map_002/input_depth_manifest.csv',
        'eng_map_001/*', 'eng_t0_assets_002/*', 'eng_t2_assets_002/*', 'eng_pair_001/*.json',
        'eng_t?_physx_001/trajectory*.csv', 'eng_t?_physx_001/contacts*.csv',
        'eng_t?_physx_001/rigid_link_poses.jsonl', 'visual_t?_001/export/*',
        'visual_web_001/*.spz', 'visual_t2_eng_composite_001/*.json*',
        'visual_t2_eng_composite_001/*.mp4', 'visual_video_002/*.mp4',
        'baseline_001/source_check.json', 's20_replay_001/*/inputs.sha256',
        'vggt_001/*.npz', 'vggt_001/results.json', 'calib_verified_001/fit/*.json',
        'calib_verified_001/holdout/*/heldout*.csv', 'calib_verified_001/comparison/*.json',
        'calib_verified_001/surfaces/surfaces.json', 'outdoor_lio_001/inputs.sha256',
        'outdoor_align_001/results.json', 'outdoor_rtk_001/fixed_trajectory.csv',
        'outdoor_map_002/*.npz', 'outdoor_map_002/collision_mesh.ply', 'outdoor_map_002/map.json',
        'visual_t2_native_00[123]_record/receipt.json',
        'visual_t2_native_00[23]/{gaussian_native_exception.txt,native_frames.jsonl}',
        'review_001/{usd_reopen.json,physical_readback.json,composite_media_readback.json}',
        'review_001/{castle_media_readback.json,castle_ray_complete.json,tum_native_supplement.json}',
    ]
    server_files = set()
    for pattern in patterns:
        if '{' in pattern:
            parent, names = pattern.split('{')
            expanded = [parent + name for name in names.rstrip('}').split(',')]
        else:
            expanded = [pattern]
        for match in expanded:
            files = [p for p in run.glob(match) if p.is_file()]
            if not files:
                raise FileNotFoundError(run / match)
            server_files.update(files)
    write_manifest(run, server_files, docs / 'server_artifacts.sha256')
    if completion is not None:
        write_manifest(completion, completion_files(completion), docs / 'supplement/server_artifacts.sha256')
    tracked_evidence = list(docs.rglob('*')) + list((repo / 'scripts/phase9').rglob('*'))
    write_manifest(repo, [p for p in tracked_evidence if '__pycache__' not in p.parts],
                   docs / 'artifacts.sha256')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--completion', type=Path)
    args = parser.parse_args()
    main(args.run.resolve(), args.completion.resolve() if args.completion else None)
