"""Recovery from partial attempts and identity-sensitive prerequisite validation."""
import copy

import numpy as np
import pytest

from recon.io.common import load_json
from recon.pipeline import run
from test_pipeline_cpu import scene


def _fixture(tmp_path):
    cv2 = pytest.importorskip('cv2')
    cfg = scene(tmp_path, cv2)
    cfg['export'] = dict(representation='point_cloud')
    return cfg


def test_restart_after_interruption_preserves_last_success(tmp_path, monkeypatch):
    import recon.pipeline as pipeline
    cfg = _fixture(tmp_path)
    first = run(cfg)
    last = load_json(first.parent/'latest.json')
    previous = (first/'export/scene.json').read_bytes()
    newer = copy.deepcopy(cfg)
    newer['export']['name'] = 'Second export'
    exporter = pipeline.export

    def interrupted(cfg, out, root):
        (out/'cloud.ply').write_bytes(b'partial')
        raise KeyboardInterrupt('interruption test')

    monkeypatch.setattr(pipeline, 'export', interrupted)
    with pytest.raises(KeyboardInterrupt):
        run(newer, only='export')
    assert load_json(first.parent/'latest.json') == last
    assert (first/'export/scene.json').read_bytes() == previous
    failure, = list((first.parent/'.stages/export').glob('*/*/failure.json'))
    assert not (failure.parent/'result/complete.json').exists()

    monkeypatch.setattr(pipeline, 'export', exporter)
    repaired = run(newer, only='export')
    assert repaired != first
    assert (repaired/'fuse').resolve() == (first/'fuse').resolve()
    assert load_json(repaired/'export/scene.json')['name'] == 'Second export'
    assert (failure.parent/'result/cloud.ply').read_bytes() == b'partial'


def test_only_checks_corruption_and_repair_uses_new_attempt(tmp_path):
    cfg = _fixture(tmp_path)
    before = run(cfg)
    source = (before/'fuse').resolve()
    (source/'report.json').write_text('{}')
    with pytest.raises(RuntimeError, match='fuse artifact changed'):
        run(cfg, only='export')
    assert run(cfg, through='export', repair=True) != before
    latest = load_json(before.parent/'latest.json')
    assert latest['root'] != str(before)
    assert (source/'report.json').read_text() == '{}'


@pytest.mark.parametrize('damage', ['link','receipt'])
def test_view_damage_is_detected_and_can_be_republished(tmp_path, damage):
    cfg = _fixture(tmp_path)
    view = run(cfg)
    verified_export = (view/'export').resolve()
    approved = run(cfg,through='fuse')
    latest = load_json(view.parent/'latest.json')
    if damage == 'link':
        (view/'export').unlink()
        (view/'export').symlink_to(view/'fuse')
    else:
        (view/'run.json').write_text('{}')
    with pytest.raises(RuntimeError, match='Published run view changed'):
        run(cfg)
    assert load_json(view.parent/'latest.json') == latest
    reconstructed = run(cfg, repair=True)
    assert reconstructed == view
    assert (reconstructed/'export').resolve() == verified_export
    assert (approved/'fuse').exists()


def test_stage_cache_scope_output_root_and_backend_failure(tmp_path):
    cfg = _fixture(tmp_path)
    first = run(cfg)
    assert run(cfg)==first
    settings = copy.deepcopy(cfg)
    settings['train'] = dict(seed=10)
    settings['eval'] = dict(alignment_steps=5)
    assert run(settings)==first  # The point-cloud pipeline never consumes either stage.
    settings['output'] = str(tmp_path/'different')
    with pytest.raises(RuntimeError,match='prerequisite stage prepare'):
        run(settings,only='export')
    distinct=run(settings)
    assert distinct.parent!=first.parent
    with np.load(distinct/'fuse/initial.npz') as a, np.load(first/'fuse/initial.npz') as b:
        np.testing.assert_array_equal(a['points'],b['points'])
    invalid = copy.deepcopy(cfg)
    invalid['depth']['cache']=str(tmp_path/'missing-cache')
    with pytest.raises(FileNotFoundError,match='depth input missing'):
        run(invalid)
    assert load_json(first.parent/'latest.json')['root']==str(first)
    with pytest.raises(ValueError,match='Unknown reconstruction stage'):
        run(cfg, through='unexpected')


def test_old_empty_receipt_is_rejected_by_only(tmp_path):
    from recon.io.common import dump
    cfg = _fixture(tmp_path)
    root = run(cfg)
    dump(root/'prepare/complete.json', dict(outputs={}))
    with pytest.raises(RuntimeError, match='prepare artifact changed'):
        run(cfg, only='export')


def test_changed_predictions_invalidate_depth_without_repreparing(tmp_path):
    from pathlib import Path
    cfg = _fixture(tmp_path)
    before = run(cfg)
    prediction = Path(cfg['depth']['cache'])/'first/prediction.npz'
    with np.load(prediction,allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays['depth'] *= np.float32(.99)
    np.savez(prediction, **arrays)
    with pytest.raises(RuntimeError,match='prerequisite stage depth'):
        run(cfg,only='export')
    after = run(cfg)
    assert (after/'prepare').resolve() == (before/'prepare').resolve()
    assert (after/'pose').resolve() == (before/'pose').resolve()
    assert (after/'depth').resolve() != (before/'depth').resolve()
    assert (after/'fuse').resolve() != (before/'fuse').resolve()


@pytest.mark.parametrize('source', ['image', 'upstream', 'removed', 'replacement'])
def test_changes_to_previous_stage_during_fusion_abort_publication(tmp_path, monkeypatch, source):
    """A later stage also consumes files that were fingerprinted by earlier stages."""
    from recon import pipeline
    cfg = _fixture(tmp_path)
    before = run(cfg, through='depth')
    pointer = before.parent/'latest.json'
    latest = pointer.read_bytes()
    target = before/'pose/report.json' if source == 'upstream' else tmp_path/'101.png'
    saved = target.read_bytes()
    fuse = pipeline.fuse

    def change_during_fuse(cfg, out, root):
        fuse(cfg, out, root)
        if source == 'removed':
            target.unlink()
        elif source == 'replacement':
            import os
            stamp = target.stat()
            other = tmp_path/'new.png'
            other.write_bytes(saved[:-1] + bytes([saved[-1] ^ 1]))
            os.utime(other, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            other.replace(target)
        else:
            target.write_bytes(saved + b' ')

    monkeypatch.setattr(pipeline, 'fuse', change_during_fuse)
    with pytest.raises(RuntimeError, match='inputs changed'):
        run(cfg)
    assert pointer.read_bytes() == latest
    assert not list((before.parent/'.stages/fuse').glob('*/current.json'))
    assert not list((before.parent/'.stages/fuse').glob('*/*/result/complete.json'))
    target.write_bytes(saved)
    monkeypatch.setattr(pipeline, 'fuse', fuse)
    assert (run(cfg)/'export/scene.json').is_file()


@pytest.mark.parametrize('source', ['image', 'upstream'])
def test_cached_inputs_are_observed_before_hashing(tmp_path, monkeypatch, source):
    """Interleave an edit just after a file read, before the next digest in the batch."""
    from recon import cache
    cfg = _fixture(tmp_path)
    depth = run(cfg, through='depth')
    pointer = depth.parent/'latest.json'
    latest = pointer.read_bytes()
    target = tmp_path/'101.png' if source == 'image' else (depth/'pose/report.json').resolve()
    saved = target.read_bytes()
    digest = cache.digest
    changed = False

    def interleave(path):
        nonlocal changed
        value = digest(path)
        if path == target and not changed:
            changed = True
            target.write_bytes(saved + b' ')
        return value

    monkeypatch.setattr(cache, 'digest', interleave)
    with pytest.raises(RuntimeError, match='inputs changed'):
        run(cfg)
    assert changed
    assert pointer.read_bytes() == latest
    assert not list((depth.parent/'.stages/fuse').glob('*/current.json'))
    target.write_bytes(saved)
    assert (run(cfg)/'export/scene.json').is_file()
