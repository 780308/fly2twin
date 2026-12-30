"""Interpolation uses the timestamped trajectory, even through stationary intervals."""
import numpy as np
import pytest
from recon.geometry.transforms import interpolate
from recon.io.common import dump
from recon.pipeline import run


def _make(tmp_path, times, positions):
    cv2 = pytest.importorskip("cv2")
    assert cv2.imwrite(str(tmp_path/"rgb.png"), np.ones((16, 32, 3), dtype=np.uint8))
    frames = [dict(frame_id=i, timestamp_ns=i*10**9, path="rgb.png") for i in range(3)]
    dump(tmp_path/"input.json", dict(resolution=[32, 16], frames=frames,
                                   K=[[20, 0, 16], [0, 20, 8], [0, 0, 1]]))
    xyz = np.zeros((len(positions), 3))
    xyz[:, 0] = positions
    q = np.tile([0., 0., 0., 1.], (len(times), 1))
    q[1::2] *= -1  # Both signs encode the very same rotation.
    np.savez(tmp_path/"body.npz", timestamp_ns=np.asarray(times)*10**9, position=xyz, quaternion_xyzw=q)
    return dict(manifest=str(tmp_path/"input.json"), output=str(tmp_path/"results"),
                body_poses=str(tmp_path/"body.npz"), body_from_camera=np.eye(4).tolist(),
                split=dict(exclude_blur=False))


@pytest.mark.parametrize("x", [[0, 0, 2], [0, 2, 2], [1, 1, 1]])
def test_preserve_stops(tmp_path, x):
    cfg = _make(tmp_path, [0, 1, 1, 2], [x[0], x[1], x[1], x[2]])
    root = run(cfg, through="pose")
    with np.load(root/"pose/cameras.npz") as bundle:
        np.testing.assert_array_equal(bundle['c2w'][:, 0, 3], x)


def test_conflicting_body_samples(tmp_path):
    cfg = _make(tmp_path, [0, 1, 1, 2], [0, 1, 1.25, 2])
    with pytest.raises(ValueError, match="Conflicting.*1000000000"):
        run(cfg, through="pose")


def test_offset_does_not_wrap_int64():
    hi = np.iinfo(np.int64).max
    with pytest.raises(ValueError, match="offset"):
        interpolate([hi], [-hi, -hi+10**9], np.zeros((2, 3)), np.tile([0, 0, 0, 1], (2, 1)), offset_ms=1)
