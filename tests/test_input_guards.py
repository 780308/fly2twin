"""Failures on the maintenance boundary must be explicit and preserve prior products."""
import json
from pathlib import Path

import numpy as np
import pytest

from recon import cache
from recon.config import load, validate
from recon.io.common import dump
from recon.pipeline import run
from test_registered_rgbd import _source


def test_phone_dependency_and_local_metric_weights_are_in_identity(tmp_path, monkeypatch):
    # Inspect identities without importing torch or downloading any models.
    hub = tmp_path / "hub/checkpoints"
    hub.mkdir(parents=True)
    weights = hub / "alexnet-owt-7be5be79.pth"
    weights.write_bytes(b"metric fixture")
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    for stage in ("train", "eval", "export"):
        assert "recon/video/pipeline.py" in cache._source_files(stage, {"protocol": "phone"})
    assert weights in set(cache._file_inputs("eval", {}, tmp_path))
    assert weights not in set(cache._file_inputs("prepare", {}, tmp_path))


def test_duplicate_yaml_key_is_not_last_one_wins(tmp_path):
    config = tmp_path / 'config.yaml'
    config.write_text('manifest: frames.json\noutput: dest\npose:\n  units: meters\n  units: arbitrary\n')
    with pytest.raises(ValueError, match='[Dd]uplicate.*units'):
        load(config)


@pytest.mark.parametrize('settings, label', [
    (dict(time_offset_ms=float("nan")), "time_offset_ms"),
    (dict(threads=-3), "threads"),
    (dict(split=dict(exclude_blur='false')), "exclude_blur"),
    (dict(pose=dict(units='meters', scale_source=' UNKNOWN ')), "scale_source"),
    (dict(depth=dict(min_valid_fraction=0.5)), "min_valid_fraction"),
])
def test_reject_invalid_parameters(settings, label):
    with pytest.raises(ValueError, match=label):
        validate(dict(manifest="image.json", output="dest", **settings))


@pytest.mark.parametrize("bad", ["identity", "fractional", "missing", "overlap"])
def test_bad_frozen_split(tmp_path, bad):
    manifest, source, cfg = _source(tmp_path)
    dump(manifest, source)
    selection = dict(train_indices=[0, 1, 2], test_indices=[3], train_frame_ids=[0, 1, 2])
    if bad == "identity":
        selection["train_frame_ids"][2] = 99
    elif bad == "fractional":
        selection["train_indices"][0] = 0.1
    elif bad == "missing":
        del selection["test_indices"]
    else:
        selection.update(holdout_frame_ids=[3], interpolation_frame_ids=[3])
    cfg["selection"] = str(tmp_path / "split.json")
    dump(cfg["selection"], selection)
    with pytest.raises(ValueError, match="split|indices|subset"):
        run(cfg, through="prepare")
    assert not (Path(cfg["output"]) / "latest.json").exists()


def test_registered_rgb16_would_be_implicitly_converted(tmp_path):
    cv2 = pytest.importorskip("cv2")
    manifest, source, cfg = _source(tmp_path)
    dump(manifest, source)
    assert cv2.imwrite(str(tmp_path / "image.png"), np.full((24, 32, 3), 1024, dtype=np.uint16))
    with pytest.raises(ValueError, match="Frame 0.*RGB8"):
        run(cfg, through="prepare")


def test_unknown_scale_whitespace(tmp_path):
    manifest, source, cfg = _source(tmp_path)
    source["calibration"]["scale_source"] = " Unknown "
    dump(manifest, source)
    with pytest.raises(ValueError, match="scale_source"):
        run(cfg)


def test_inconsistent_camera_metadata_prevents_reopen(tmp_path):
    from recon.io.scene import load_scene
    manifest, source, cfg = _source(tmp_path)
    dump(manifest, source)
    folder = run(cfg) / "export"
    metadata = json.loads((folder / "scene.json").read_text())
    metadata["capture_corridor"]["training_frame_ids"].append(999)
    dump(folder / "scene.json", metadata)
    with pytest.raises(ValueError, match="training_frame_ids"):
        load_scene(folder)


def test_point_count_corruption_prevents_reopen(tmp_path):
    from recon.io.scene import load_scene
    manifest, source, cfg = _source(tmp_path)
    dump(manifest, source)
    folder = run(cfg) / "export"
    metadata = json.loads((folder / "scene.json").read_text())
    metadata["point_count"] += 3
    dump(folder / "scene.json", metadata)
    with pytest.raises(ValueError, match="point_count"):
        load_scene(folder).points()


def test_copied_run_never_reuses_original_depth(tmp_path):
    import shutil

    manifest, source, cfg = _source(tmp_path)
    dump(manifest, source)
    old = run(cfg, through="depth")
    copied = tmp_path / "copied"
    shutil.copytree(old.parent, copied, symlinks=True)
    depth = np.load(old / "depth/depth_m.npy", mmap_mode="r+")
    depth[:] = 3
    depth.flush()
    other = run(dict(cfg, output=str(copied)))
    assert (other / "fuse/cache/depth_m.npy").resolve().is_relative_to(copied)
    with np.load(other / "fuse/initial.npz") as cloud:
        np.testing.assert_array_equal(cloud["points"][:, 2], 2)
    old.parent.rename(tmp_path / "offline")
    assert run(dict(cfg, output=str(copied)), only="export") == other


def test_modified_external_input_during_fusion_must_not_publish(tmp_path, monkeypatch):
    from test_pipeline_cpu import scene
    from recon import pipeline
    cfg = scene(tmp_path, pytest.importorskip("cv2"))
    cfg["export"] = dict(representation="point_cloud")
    original = run(cfg, through="depth")
    saved = (original.parent / "latest.json").read_bytes()
    fuse = pipeline.fuse

    def change_prediction(cfg, out, root):
        fuse(cfg, out, root)
        table = Path(cfg["depth"]["cache"]) / "windows.json"
        table.write_text(table.read_text() + " ")

    monkeypatch.setattr(pipeline, "fuse", change_prediction)
    with pytest.raises(RuntimeError, match="inputs changed"):
        run(cfg)
    assert (original.parent / "latest.json").read_bytes() == saved
