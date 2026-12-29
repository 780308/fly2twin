"""Run the independent room sensor after the signed lock, capturing open calls and receipts."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from scripts.phase12.runtime import now, read, write, sha, files, fingerprint, config, DEFAULT, storage
from scripts.phase12.runner import lock
from .bench import PAPER, ROOT
from .room import permit, EVAL_ROLES

LOCK=PAPER/'evidence/locks/confirmation.json'
PREP=ROOT/'room/prep_001'
GROUPS=PAPER/'room/groups_frozen.json'


def validate(folder,role,auth,plan):
    m=read(folder/'manifest.json')
    assert m['status']=='PASS' and m['role']==role and m['inputs'][str(auth)]==sha(auth)
    if role in EVAL_ROLES:
        expected=[r['id'] for r in read(plan)['frames']]
        parts={'rgb','z'}
    else:
        expected=read(plan)[role]
        parts={'rgb','depth'}
        assert m['reused_pilot']==72
    assert expected==[r['id'] for r in m['frames']]
    manifest={r[k]:r['sha256'][k] for r in m['frames'] for k in parts}
    assert files(folder)=={**manifest,'manifest.json':sha(folder/'manifest.json')}
    return fingerprint(manifest)


def release(stage,verify=False):
    commit=subprocess.check_output(['git','log','-1','--format=%H','--',str(LOCK)],text=True).strip()
    frozen=read(LOCK)
    batch=PREP/'capture_001'
    ops=ROOT/'room/release_001'
    batch.mkdir(exist_ok=True)
    ops.mkdir(exist_ok=True)
    grant=dict(stage=stage,freeze_commit=commit,room_lock_sha256=sha(PREP/'lists/lock.json'),
               allowed=frozen['allowed'][stage])
    auth=ops/(stage+'.json')
    if not auth.exists() and not verify:
        write(auth,grant)
    assert read(auth)==grant
    if stage=='confirmation' and set(grant['allowed'])!={'confirm','gallery_low'}:
        raise ValueError('Expect one combined evaluation list and one gallery')
    for role in grant['allowed']:
        construct=stage=='construction'
        where=batch/role
        plan=GROUPS if construct else PREP/'lists'/(role+'.json')
        permit(PREP,auth,stage,role,plan)
        current=ops/(role+'.json')
        if current.is_file():
            old=read(current)
            if old['status']=='complete':
                assert old['data_sha256']==validate(where,role,auth,plan)
                assert sha(where/'manifest.json')==old['manifest_sha256']
                assert sha(Path(old['trace']))==old['trace_sha256']
                print('VERIFIED',role,flush=True)
                continue
        # Never issue a second evaluation for an existing batch.
        if current.is_file() and old.get('status')!='complete' and where.exists():
            raise RuntimeError(f'{role} exists without a complete audit. Preserve the data and inspect {current}.')
        if verify or where.exists():
            raise ValueError('Missing release receipt or data already present. Inspect '+role)
        pending=where.with_suffix('.pending')
        if pending.exists():
            raise RuntimeError(f'Preserve the partial acquisition and inspect {pending} before retrying.')
        attempt=ops/str(time.time_ns())
        attempt.mkdir()
        trace=attempt/'open.trace'
        command=['strace','-f','-qq','-yy','-z','-s','1024','-e','trace=open,openat','-o',str(trace),
                 sys.executable,'-B','-m','scripts.phase15.room','--root',str(PREP)]
        command+=['construct','--group',role,'--groups',str(plan)] if construct else ['evaluate','--role',role]
        command+=['--permit',str(auth),'--out',str(where)]
        record=dict(command=command,pid=os.getpid(),started=now(),status='running',
                    trace=str(trace),disk_gib=storage(config(DEFAULT),batch))
        write(current,record)
        t0=time.monotonic()
        try:
            p=subprocess.Popen(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',
                                                OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'))
            record.update(worker_pid=p.pid)
            write(current,record)
            record['exit']=p.wait()
            if record['exit']:
                raise RuntimeError('Sensor release failed')
            paths=set()
            for line in trace.read_text(errors='replace').splitlines():
                m=re.search(r' = \d+<(/[^>]+)>$',line)
                if m and 'O_WRONLY' not in line and 'O_DIRECTORY' not in line:
                    file=Path(m[1])
                    if file.is_relative_to(PREP) and not file.is_relative_to(where.with_suffix('.pending')):
                        paths.add(str(file.relative_to(PREP)))
            if any(x.startswith('capture_001/') for x in paths):
                raise RuntimeError('Read from another released group')
            n=sum(n.startswith('pilot/') and n.endswith('.png') for n in paths)
            if n!=(144 if construct else 0):
                raise RuntimeError(f'Unexpected scout image reads: {n}')
            record.update(reads=sorted(paths),trace_sha256=sha(trace),manifest_sha256=sha(where/'manifest.json'),
                          data_sha256=validate(where,role,auth,plan),status='complete')
        finally:
            record.update(ended=now(),seconds=time.monotonic()-t0)
            write(current,record)
            write(attempt/'receipt.json',record)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['construction','confirmation'])
    p.add_argument('--verify',action='store_true')
    with lock(ROOT/'room/.release.lock'):
        release(**vars(p.parse_args()))
