"""Versioned RGB-D transforms, provenance and CPU asset export."""
import json

import numpy as np
import pytest

from recon.io.common import dump, load_json
from recon.io.scene import load_scene
from recon.pipeline import export, run


def _source(tmp_path):
    cv2 = pytest.importorskip('cv2')
    width, height = 32, 24
    color = np.zeros((height, width, 3), dtype=np.uint8)
    color[:, :, 2] = 180
    assert cv2.imwrite(str(tmp_path/'image.png'), color)
    np.save(tmp_path/'depth.npy', np.full((height, width), 2.0))
    rows = []
    for i in range(4):
        pose = np.eye(4)
        pose[0, 3] = i*.10
        rows.append(dict(frame_id=i, timestamp_ns=i*10**8, path='image.png', pose=pose.tolist(),
                         depth_path='depth.npy', depth_timestamp_ns=i*10**8))
    manifest = dict(schema_version=1, calibration=dict(camera_axes='opencv', distortion='none',
        pixel_centers='integer', pose_direction='c2w', pose_units='m', scale_source='test ruler',
        world_frame='test lab'), resolution=[width, height], world_up=[0, 0, 1],
        K=[[30,0,15.5],[0,30,11.5],[0,0,1]], depth=dict(unit='m', convention='optical_z',
            registered_to_rgb=True,max_time_delta_ns=1_000_000), frames=rows)
    path = tmp_path/'frames.json'
    cfg = dict(manifest=str(path), output=str(tmp_path/'out'), depth=dict(backend='registered'),
               split=dict(mode='all_clear', exclude_blur=False),
               export=dict(representation='point_cloud', require_metric=True))
    return path, manifest, cfg


def test_calibrated_cloud_reopen_and_equivalent_pose_and_depth(tmp_path):
    path, manifest, cfg = _source(tmp_path)
    dump(path, manifest)
    a = run(cfg)
    scene = load_scene(a/'export')
    points, colors = scene.points()
    np.testing.assert_array_equal(scene.train_ids, [0, 1, 2, 3])
    np.testing.assert_allclose(points[:, 2], 2)
    np.testing.assert_allclose(colors, np.tile(np.array([180,0,0])/255, (len(colors),1)), atol=1e-6)
    assert scene.meta['scale_source'] == 'test ruler'
    assert scene.meta['units'] == 'meters'
    assert scene.gaussians == {}
    with pytest.raises(ValueError, match='point cloud'):
        scene.torch_splats()

    manifest['calibration'].update(pose_direction='w2c', pose_units='mm', pixel_centers='half_integer',
                                   source_resolution=[50,44], crop=[6,8,32,24])
    manifest['K'][0][2] += 6.5
    manifest['K'][1][2] += 8.5
    manifest['depth'].update(unit='mm', convention='ray_distance')
    y,x = np.mgrid[:24,:32]
    rays = np.sqrt(1+((x-15.5)/30)**2+((y-11.5)/30)**2)
    np.save(tmp_path/'range.npy', 2000*rays)
    for row in manifest['frames']:
        world_to_camera = np.linalg.inv(row['pose'])
        world_to_camera[:3,3] *= 1000
        row.update(pose=world_to_camera.tolist(), depth_path='range.npy')
    manifest['frames'].reverse()
    dump(path, manifest)
    b = run(cfg)
    assert a != b
    equivalent = load_scene(b/'export')
    np.testing.assert_array_equal(equivalent.train_ids, scene.train_ids)
    np.testing.assert_allclose(equivalent.train_K, scene.train_K, atol=0, rtol=0)
    np.testing.assert_allclose(equivalent.train_c2w, scene.train_c2w, atol=1e-10, rtol=0)
    np.testing.assert_allclose(equivalent.points()[0], points, atol=1e-7, rtol=0)
    np.testing.assert_array_equal(equivalent.points()[1], colors)


@pytest.mark.parametrize('problem,message', [
    ('duplicate','Duplicate frame_id 0'),
    ('skew','Frame 1 depth_timestamp_ns differs'),
    ('unknown_unit','needs unit m/mm/encoded'),
    ('wrong_pose_unit','contradicts manifest.calibration.pose_units'),
    ('k','zero-skew pinhole'),
    ('empty_depth','Frame 0 has 0/768 valid'),
    ('missing_depth','Frame 0 training depth_path is missing'),
    ('not_metric','Registered metric depth requires metric external poses'),
])
def test_registered_failures_name_the_field(tmp_path, problem, message):
    path, manifest, cfg = _source(tmp_path)
    if problem=='duplicate':
        manifest['frames'].append(dict(manifest['frames'][0]))
    if problem=='skew':
        manifest['frames'][1]['depth_timestamp_ns']+=2_000_000
    if problem=='unknown_unit':
        manifest['depth']['unit']='other'
    if problem=='wrong_pose_unit':
        cfg['pose']=dict(provider='external', units='arbitrary')
    if problem=='k':
        manifest['K'][0][1]=1
    if problem=='empty_depth':
        np.save(tmp_path/'depth.npy', np.zeros((24,32)))
    if problem=='missing_depth':
        manifest['frames'][0].pop('depth_path')
        manifest['frames'][0].pop('depth_timestamp_ns')
    if problem=='not_metric':
        manifest['calibration'].update(pose_units='relative',scale_source='unknown')
    dump(path, manifest)
    with pytest.raises(ValueError, match=message):
        run(cfg)
    assert not (tmp_path/'out/latest.json').exists()


def test_registered_withholds_depth_for_holdout(tmp_path):
    path, manifest, cfg = _source(tmp_path)
    manifest['frames'][-1]['depth_path'] = 'deliberately_unavailable.npy'
    dump(path, manifest)
    split_path = tmp_path/'split.json'
    dump(split_path, dict(train_indices=[0,1,2],test_indices=[3]))
    cfg['selection'] = str(split_path)
    root = run(cfg)
    report = load_json(root/'depth/report.json')
    assert report['withheld_depth_ids'] == [3]
    assert not np.load(root/'fuse/cache/good.npy')[3].any()


@pytest.mark.parametrize('representation',['point_cloud','gaussians'])
def test_metric_export_requires_pose_scale_provenance(tmp_path,representation):
    (tmp_path/'pose').mkdir()
    cfg=dict(export=dict(representation=representation, require_metric=True))
    for pose in (dict(units='arbitrary'),dict(units='meters'),dict(units='meters',scale_source=None)):
        dump(tmp_path/'pose/report.json',pose)
        with pytest.raises(ValueError, match='Metric export requires a declared scale source'):
            export(cfg,tmp_path/'export',tmp_path)


def test_legacy_pose_archive_without_units_stays_relative(tmp_path):
    path, manifest, cfg = _source(tmp_path)
    rows = [dict(frame_id=r['frame_id'],timestamp_ns=r['timestamp_ns'],path=r['path']) for r in manifest['frames']]
    dump(path,dict(K=manifest['K'],resolution=manifest['resolution'],frames=rows))
    archive = tmp_path/'legacy.npz'
    np.savez(archive, frame_ids=[0,1,2,3], c2w=[r['pose'] for r in manifest['frames']],
             K=np.repeat(np.asarray(manifest['K'])[None],4,axis=0))
    cfg.update(cameras=str(archive), depth={})
    root = run(cfg, through='pose')
    assert load_json(root/'pose/report.json')['units']=='arbitrary'
    cfg['pose']=dict(provider='external',units='meters',scale_source='field-measured baseline')
    root = run(cfg,through='pose')
    assert load_json(root/'pose/report.json')['scale_source']=='field-measured baseline'


def test_registered_input_is_not_given_a_legacy_fingerprint(tmp_path):
    from recon.pipeline import file_inputs, fingerprint
    path, manifest, cfg = _source(tmp_path)
    dump(path, manifest)
    with pytest.raises(ValueError, match='legacy inputs only'):
        file_inputs(cfg)
    with pytest.raises(ValueError, match='legacy inputs only'):
        fingerprint(cfg)
