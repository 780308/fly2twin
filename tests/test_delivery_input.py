import json

import numpy as np
import pytest

from recon.io.delivery import load


def package(tmp_path, ba):
    K = np.array([[900., 0, 640], [0, 900, 360], [0, 0, 1]])
    lio = np.tile(np.eye(4), (2, 1, 1))
    lio[1, 0, 3] = 1.
    np.savez(tmp_path / 'poses.npz', frame_ids=np.arange(2), timestamp_ns=np.array([10, 20]), c2w=lio,
             K=np.stack([K, K]), blur=np.ones(2))
    meta = dict(schema_version=1, units='meters', resolution=[1280, 720], hashes={},
                frames=[dict(frame_id=i, path='keyframes/%06d.jpg' % i) for i in range(2)])
    if ba:
        (tmp_path / 'onboard_ba').mkdir()
        refined = lio.copy()
        refined[1, 0, 3] = 1.02
        np.savez(tmp_path / 'onboard_ba/cameras.npz', frame_ids=np.arange(2), c2w=refined)
        meta['onboard_ba'] = dict(poses='onboard_ba/cameras.npz', completed=True)
    (tmp_path / 'manifest.json').write_text(json.dumps(meta))
    return tmp_path


def test_landing_ba_poses_are_preferred(tmp_path):
    manifest, source = load(package(tmp_path, ba=True))
    assert source == 'landing global BA'
    assert manifest['frames'][1]['c2w'][0][3] == 1.02
    assert manifest['K'][0][0] == 900. and manifest['resolution'] == [1280, 720]
    assert manifest['frames'][0]['path'].endswith('keyframes/000000.jpg')


def test_lio_poses_without_ba(tmp_path):
    manifest, source = load(package(tmp_path, ba=False))
    assert source == 'onboard LIO frame_pose'
    assert manifest['frames'][1]['c2w'][0][3] == 1.


def test_onboard_inventory_contains_actual_camera_and_rgb_files(tmp_path):
    from recon.io.delivery import files
    folder = package(tmp_path, ba=True)
    assert {p.relative_to(folder).as_posix() for p in files(folder)} == {
        'manifest.json', 'poses.npz', 'onboard_ba/cameras.npz',
        'keyframes/000000.jpg', 'keyframes/000001.jpg',
    }


def test_refuse_truncated_or_inconsistent_frame_association(tmp_path):
    folder = package(tmp_path, ba=True)
    path = folder/'manifest.json'
    good = path.read_text()
    for change in ('missing', 'frame_id', 'timestamp_ns', 'pose_convention', 'path'):
        data = json.loads(good)
        if change == 'missing':
            data['frames'].pop()
        elif change == 'pose_convention':
            data[change] = 'world_to_camera'
        elif change == 'path':
            data['frames'][0][change] = '../other.jpg'
        else:
            data['frames'][1][change] = 0
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match='delivery'):
            load(folder)


def test_reject_unrelated_cameras_in_metric_delivery(tmp_path):
    from recon.config import validate
    with pytest.raises(ValueError, match='delivery'):
        validate(dict(delivery=str(tmp_path), cameras='unscaled.npz', output='out'))


def test_new_onboard_image_must_not_hit_old_prepare(tmp_path):
    cv2 = pytest.importorskip('cv2')
    from recon.io.common import digest
    from recon.pipeline import run
    folder = tmp_path/'package'
    folder.mkdir()
    package(folder, ba=True)
    (folder/'keyframes').mkdir()
    rgb = folder/'keyframes/000000.jpg'
    for idx in (0, 1):
        assert cv2.imwrite(str(folder/f'keyframes/{idx:06d}.jpg'), np.full((720, 1280, 3), 10+idx, np.uint8))
    cfg = dict(delivery=str(folder), output=str(tmp_path/'results'), pose=dict(provider='external'))
    before = run(cfg, through='pose')
    assert json.loads((before/'pose/report.json').read_text())['units'] == 'meters'
    assert cv2.imwrite(str(rgb), np.full((720, 1280, 3), 42, np.uint8))
    after = run(cfg, through='pose')
    assert (before/'prepare').resolve() != (after/'prepare').resolve()
    path = folder/'manifest.json'
    meta = json.loads(path.read_text())
    meta['hashes'] = {str(p.relative_to(folder)):digest(p) for p in folder.rglob('*') if p.is_file() and p!=path}
    path.write_text(json.dumps(meta))
    verified = run(cfg, through='pose')
    assert (verified/'pose/cameras.npz').is_file()
    assert json.loads((verified/'prepare/delivery.json').read_text())['verified_hashes'] == 4
    assert json.loads((before/'prepare/delivery.json').read_text())['verified_hashes'] == 0
    assert cv2.imwrite(str(rgb), np.full((720, 1280, 3), 99, np.uint8))
    with pytest.raises(ValueError, match='hash.*000000.jpg'):
        run(cfg, through='pose')
    assert json.loads((verified.parent/'latest.json').read_text())['root'] == str(verified)


@pytest.mark.parametrize('field, value', [
    ('K', [999., 0., 640., 0., 900., 360., 0., 0., 1.]),
    ('K', [100.]), ('width', 640), ('height', 320),
    ('D', [0., 0., 0.002]), ('D', [float('nan')]),
])
def test_camera_info_must_agree_with_onboard_poses(tmp_path, field, value):
    folder = package(tmp_path, ba=False)
    path = folder/'manifest.json'
    meta = json.loads(path.read_text())
    camera = dict(width=1280, height=720, K=[900., 0., 640., 0., 900., 360., 0., 0., 1.], D=[0.] * 5)
    meta['camera_info'] = [dict(camera), dict(camera)]
    path.write_text(json.dumps(meta))
    assert len(load(folder)[0]['frames']) == 2
    meta['camera_info'][0][field] = value
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=r'delivery.camera_info\[0\]'):
        load(folder)


def test_reject_partial_camera_info_and_double_clock_offset(tmp_path):
    folder = package(tmp_path, ba=True)
    path = folder/'manifest.json'
    meta = json.loads(path.read_text())
    for fields in (dict(camera_info=[]), dict(pose_time_offset_stage='backend'),
                   dict(backend_additional_offset_ms=1)):
        path.write_text(json.dumps(dict(meta, **fields)))
        with pytest.raises(ValueError, match='delivery'):
            load(folder)
