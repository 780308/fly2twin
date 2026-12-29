"""Bind every stage to actual sources, inputs, opaque worker outputs and protocol."""
from pathlib import Path
import os
import time
import sys

from scripts.phase12.runtime import (REPO, DEFAULT, now, read, write, files, sha,
                                     revision, fingerprint, storage)
from scripts.phase12.runner import lock
from .freeze import D, LOCK


def code(names):
    paths=['phase12/runtime.py','phase12/runner.py','phase12/server.json',
           'phase16/ledger.py','phase16/freeze.py',*names]
    return {k:sha(REPO/'scripts'/k) for k in paths}


def files_for(bank, names, mode):
    suffix={'rgb':'.png','z':'.npy'}[mode]
    h={}
    for k in sorted(set(names)):
        if Path(k).name!=k or not k.endswith('_h018'):
            raise ValueError(k)
        p=bank/mode/(k+suffix)
        if not p.is_file() or p.is_symlink():
            raise ValueError(p)
        h[k]=sha(p)
    return h


def verify(out):
    receipt=out.parent/(out.name+'.receipt.json')
    rec=read(receipt)
    if rec['status']!='complete' or files(out)!=rec['files'] or fingerprint(rec['files'])!=rec['digest']:
        raise ValueError('Missing or damaged stage '+str(out))
    if rec['identity']!=fingerprint(rec['parents']):
        raise ValueError('Invalid parent digest')
    return rec


def stage(out, params, execute, check=False):
    """Return only an exact hit. Archive interrupted outputs, never replace a sealed stage."""
    out=out.absolute()
    out.parent.mkdir(parents=True,exist_ok=True)
    receipt=out.parent/(out.name+'.receipt.json')
    parents=dict(params=params,protocol=sha(D/'protocol.md'),development=sha(LOCK/'development.json'))
    identity=fingerprint(parents)
    with lock(out.parent/(out.name+'.lock')):
        if receipt.exists():
            prev=read(receipt)
            if prev['identity']!=identity:
                raise ValueError(f'Parents or code changed at {out}. Use a new run.')
            if prev['status']=='complete':
                verify(out)
                print('VERIFIED',out,flush=True)
                return out
        if check:
            raise RuntimeError('Unfinished '+str(out))
        if out.exists() or receipt.exists():
            saved=out.parent/'failed'/str(time.time_ns())
            saved.mkdir(parents=True)
            for item in (out,receipt):
                if item.exists():
                    item.rename(saved/item.name)
        out.mkdir()
        git={'head':os.environ['SCENE_CODE_REV']} if 'SCENE_CODE_REV' in os.environ else revision()
        rec=dict(identity=identity,parents=parents,pid=os.getpid(),status='running',started=now(),
                 cmd=sys.argv,git=git,free_gib=storage(read(DEFAULT),out))
        t=time.monotonic()
        write(receipt,rec)
        print(now(),'START',out,flush=True)
        try:
            execute(out)
            inventory=files(out)
            rec.update(files=inventory,bytes=sum((out/p).stat().st_size for p in inventory),
                       digest=fingerprint(inventory),status='complete')
        except BaseException as exc:
            rec.update(error=repr(exc),status='failed')
            raise
        finally:
            rec.update(seconds=time.monotonic()-t,ended=now())
            write(receipt,rec)
            print(now(),rec['status'],out.name,round(rec['seconds'],3),flush=True)
    return out
