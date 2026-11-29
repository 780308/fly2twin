# SPDX-License-Identifier: Apache-2.0
import json

import numpy as np
import pytest
from scipy.spatial import cKDTree

from recon.io.ply import point_vertices, write_ply
from recon.sim import outdoor


def test_outdoor_uses_observed_points_and_supported_pairs(tmp_path, monkeypatch):
    monkeypatch.setattr(outdoor, 'GRID_RESOLUTION', .5)
    x, y = np.meshgrid(np.arange(0., 12.01, .1), np.arange(0., 7.01, .1))
    ground = np.stack([x, y, np.zeros_like(x)], axis=-1).reshape(-1, 3)
    wy, wz = np.meshgrid(np.arange(0., 3.51, .1), np.arange(0., 2.01, .1))
    barrier = np.stack([np.full_like(wy, 6.), wy, wz], axis=-1).reshape(-1, 3)
    points = np.concatenate([ground, barrier])
    write_ply(tmp_path / 'cloud.ply', point_vertices(points, np.full(points.shape, .5)))
    (tmp_path / 'scene.json').write_text(json.dumps(dict(units='arbitrary')))
    poses = np.tile(np.eye(4), (4, 1, 1))
    poses[:, :3, 3] = [[2., 2., 1.6], [4., 2., 1.6], [5., 2., 1.6], [1., 2., 9.]]
    np.savez(tmp_path / 'cameras.npz', frame_ids=[1, 2, 3, 4], c2w=poses)
    with pytest.raises(ValueError, match='explicit sandbox'):
        outdoor.prepare(tmp_path)
    scene = outdoor.prepare(tmp_path, assumed_scale=1., up_export=[0., 0., 1.], assumed_source='test fixture',
                            ground_camera_ids=[1, 2, 3])
    assert len(scene['points']) == len(points) == int(scene['observed_count'])
    assert json.loads(str(scene['info']))['ground_camera_ids'] == [1, 2, 3]
    assert json.loads(str(scene['info']))['synthetic_ceiling_points'] == 0
    inv = scene['export_from_world']
    assert np.allclose(scene['points'] @ inv[:3, :3].T + inv[:3, 3], points, atol=1e-6)
    pairs = outdoor.sample_pairs(scene, 4, 20261030, (4., 6.), 2, controls=True)
    main = pairs['pair_kind'] == 'qualified'
    assert main.sum() == 4 and pairs['straight_blocked'][main].sum() >= 2
    assert pairs['eligible_blocked'] > 0
    assert pairs['eligible_clear'] + pairs['eligible_blocked'] + pairs['rejected_unsupported_straight'] == pairs['proposals']
    assert set(pairs['pair_kind']) == {'qualified', 'positive_control', 'collision_control', 'out_of_bounds_control'}

    # A height cap ends the episode but adds no depth or collision surface.
    flight = pytest.importorskip('recon.sim.outdoor_flight')
    tree = cKDTree(scene['points'])
    start = pairs['starts'][0]
    event, clearance, touched, outside, unknown = flight.segment_status(scene, tree, start, start + [0, 0, 5], .3)
    assert event == 'out_of_bounds' and outside
    assert clearance >= outdoor.ENDPOINT_CLEARANCE and not touched and not unknown
