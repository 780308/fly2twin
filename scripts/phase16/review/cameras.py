"""Reconstruct camera frames analytically and join original archives, budgets and geometry."""
from collections import Counter
from pathlib import Path

import numpy as np

from .common import A, CAP, EVIDENCE, K, LIST, NEW, PREP, Q, R, SCENE, W, errors, publish, read, rows, sha


def validate(frame):
    theta = np.deg2rad(frame['yaw_deg'])
    c, s = np.cos(theta), np.sin(theta)
    h = frame['height_m']
    assert h in (.18, 1.40)
    xy = np.asarray(frame['base_xy_m']) + .055 * np.asarray([c, s])
    wanted = [[s, 0, c, xy[0]], [-c, 0, s, xy[1]], [0, -1, 0, h], [0, 0, 0, 1]]
    assert np.allclose(frame['c2w'], wanted, atol=1e-10, rtol=0), frame['id']
    assert (frame['height'], frame['width']) == (480, 640) and np.array_equal(frame['K'], K)


def main():
    inv = read(EVIDENCE/'locks/inputs.json')
    summary = {}
    for key in ('room_q', 'room_A', 'room_W', 'room_cameras', 'room_scene', 'room_model'):
        record = inv[key]
        root = Path(record['root'])
        actual = {str(p.relative_to(root)): sha(p) for p in root.rglob('*') if p.is_file()}
        assert actual == record['sha256'], key
        summary[key] = len(actual)
    lock = read(EVIDENCE/'locks/development.json')
    old_lock = read(LIST/'lock.json')
    assert all(sha(LIST/name) == digest for name, digest in old_lock['files'].items())
    assert sha(PREP/'source/skokloster-castle.glb') == old_lock['glb_sha256']
    for name in ('H', 'M36', 'M90'):
        members = read(LIST/'groups.json')[name]
        captured = rows(CAP/name/'manifest.json')
        build = rows(LIST/'build.json')
        assert set(members) == set(captured)
        assert len(set(k.split('_')[0] for k in members)) == len(members) == 362
        assert sum(k.endswith('h018') for k in members) == {'H':0, 'M36':36, 'M90':90}[name]
        scouts = read(LIST/'scouts.json')['scouts']
        assert len(scouts) == len(set(scouts)) == 72 and set(scouts) <= set(members)
        assert all(captured[k]['c2w'] == build[k]['c2w'] for k in members)
    gallery, build, historical, new = [rows(p) for p in (
        LIST/'gallery_low.json', LIST/'build.json', LIST/'confirm.json', NEW/'poses.json')]
    geom = read(NEW/'geometry.json')
    assert lock['room']['reserved_geometry'] == sha(NEW/'poses.json') == geom['poses_sha256']
    for p in [LIST/'gallery_low.json', LIST/'build.json', LIST/'confirm.json', NEW/'poses.json']:
        meta = read(p)
        assert meta['convention'] == 'opencv_c2w' and meta['pixel_centres'] == 'integer'
        assert meta['near_m'] == .05 and meta['far_m'] == 10
        for frame in meta['frames']:
            validate(frame)
    assert len(gallery) == 96 and set(gallery) == set(rows(W/'manifest.json')) == set(rows(A/'manifest.json'))
    assert sha(LIST/'gallery_low.json') == read(A/'manifest.json')['requests_sha256']
    rows_w = rows(W/'manifest.json')
    for k in gallery:
        assert rows_w[k]['c2w'] == gallery[k]['c2w']
    assert len(build) == 724 and len(historical) == 80 and set(historical) == set(rows(Q/'manifest.json'))
    assert len(new) == 40 and set(new).isdisjoint(gallery.keys() | historical.keys() | build.keys())
    assert sorted(k for k in historical if k.endswith('h018')) == lock['room']['query']
    assert sorted(gallery) == lock['room']['gallery']
    qmanifest = rows(Q/'manifest.json')
    assert all(f['c2w'] == qmanifest[k]['c2w'] for k, f in historical.items())
    eligible = {}
    min_distances = {k:[] for k in ('build', 'historical', 'gallery')}
    near_duplicates = 0
    for k, f in new.items():
        for label, ref in (('build', build), ('historical', historical), ('gallery', gallery)):
            distances = [(other, *errors(f['c2w'], r['c2w'])) for other, r in ref.items()]
            near_duplicates += sum(d < .05 and a < 5 for _, d, a in distances)
            min_distances[label].append(min(d for _, d, _ in distances))
        eligible[k] = sorted(other for other, d, a in distances if d <= .5 and a <= 30)
    reported = {f['id']: sorted(f['qualified_gallery']) for s in geom['selected'] for f in s['per_frame']}
    assert eligible == reported and not near_duplicates
    groups = Counter(f['segment'] for f in new.values())
    assert len(groups) == 4 and set(groups.values()) == {10}
    reads = read(NEW/'reads.json')
    assert sha(NEW/'open.trace') == reads['trace_sha256']
    expected_paths = {LIST/k for k in ['build.json','confirm.json','gallery_low.json','lock.json']} | {PREP/'source/skokloster-castle.glb'}
    assert {Path(x['source']) for x in reads['data_read_only'].values()} == expected_paths
    traces = (NEW/'open.trace').read_text()
    assert '/input/room.glb' in traces and '/rgb/' not in traces and '/z/' not in traces
    return dict(original_files_verified=summary, camera_frames_checked=96+724+80+40,
                group_low={'H':0,'M36':36,'M90':90},group_total=362, common_scouts=72,
                holdout_segments=groups, near_duplicates=near_duplicates,
                holdout_geometrically_covered=sum(bool(v) for v in eligible.values()),
                holdout_geometry_sha256=sha(NEW/'poses.json'),
                nearest_reference_min_m={k:min(v) for k,v in min_distances.items()},
                geometry_input_files=len(expected_paths),geometry_actual_trace_sha256=sha(NEW/'open.trace'))


if __name__ == '__main__':
    publish('cameras', main())
