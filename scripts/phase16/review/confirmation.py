"""Require committed release authority and all 24 post-seal scores before reviewer RGB access."""
import subprocess
from .common import EVIDENCE, NEW, R, REPO, read, sha


def authorized_scored(run):
    lock=EVIDENCE/'locks/confirmation.json'
    spec=read(lock)
    assert run==spec['run']
    root=R/'room'/run
    gallery=R/'room/holdout_confirm_001'
    expected={f'{d}_{v}_{a}_{t}' for d in ('AlexNet','NetVLAD') for v in ('V00','V01','V10','V11','W')
              for a in (('A','W') if v=='W' else ('A',)) for t in ('X','SIFT')}
    assert set(spec['series'])==expected=={p.stem for p in (root/'series').glob('*.json')}
    blind=read(root/'all_blind.json')
    released=read(gallery/'release_receipt.json')
    commit=released['freeze_commit']
    assert len(commit)==40 and all(c in '0123456789abcdef' for c in commit)
    frozen=subprocess.check_output(['git','show',commit+':'+str(lock.relative_to(REPO))],cwd=REPO)
    assert frozen==lock.read_bytes()
    subprocess.run(['git','merge-base','--is-ancestor',commit,'HEAD'],cwd=REPO,check=True)
    assert released['lock_sha256']==sha(lock)==blind['binding']['lock']
    assert sha(gallery/'release_receipt.json')==blind['binding']['release']
    assert {k:sha(root/'series'/(k+'.json')) for k in expected}==blind['binding']['series']
    for key in expected:
        score=read(root/'scored'/(key+'.receipt.json'))
        assert score['status']=='complete' and score['started']>=blind['sealed']
        assert score['parents']['params']['series']==blind['binding']['series'][key]
        assert sha(root/'scored'/key/'queries.json')==score['files']['queries.json']
    assert spec['release']['poses_sha256']==sha(NEW/'poses.json')
    ids=sorted(spec['ids'])
    assert len(ids)==len(set(ids))==40
    return gallery,ids
