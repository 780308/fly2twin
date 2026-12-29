"""Stream opaque samples across a read-only, networkless process boundary."""
import contextlib
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from scripts.phase12.runtime import REPO, DEFAULT, config, gpu, now, sha, storage, write
from scripts.phase12.runner import lock

WEIGHTS = {'rank':'7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02',
           'X':'d73c54720370ba0690cd477e38404a626e881292cc0be09a6801da0cc6f53198'}
ENTRIES = {'rank':'phase13/blind.py','X':'phase15/pixels.py','SIFT':'phase15/pixels.py',
           'solve':'phase15/solve.py'}


def stream(out, kind, arrays, *, cpu=False):
    """Only numeric arrays on stdin. No project, identifiers, maps or home mounted."""
    out.mkdir(parents=True)
    cfg = config(DEFAULT)
    base = Path(cfg['cuda'])
    work = Path(cfg['work'])
    tools = work/'phase15_task_real2sim/tools'
    is_gpu = kind=='X' and not cpu
    entry = REPO/'scripts'/ENTRIES[kind]
    mounts = {Path('/usr'):'/usr',base:'/opt/python',entry:'/code/entry.py',
              Path('/etc/ld.so.cache'):'/etc/ld.so.cache'}
    if kind in ('SIFT','solve'):
        mounts[REPO/'scripts/phase14/localize/pnp.py']='/code/pnp.py'
    if kind=='rank':
        dest = 'hub/checkpoints/alexnet-owt-7be5be79.pth'
        model = Path(cfg['torch_home'])/dest
        mounts[model]='/model/'+dest
    if kind=='X':
        model = tools/'loftr/loftr_indoor.ckpt'
        mounts[model]='/model/indoor.ckpt'
        mounts[tools/'kornia']='/deps'
    if kind in WEIGHTS and sha(model)!=WEIGHTS[kind]:
        raise RuntimeError('Model identity changed')
    cmd = ['bwrap','--unshare-all','--new-session','--die-with-parent','--clearenv',
           '--proc','/proc','--tmpfs','/tmp','--symlink','usr/bin','/bin',
           '--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64','--dev','/dev']
    if is_gpu:
        mounts[Path('/sys')]='/sys'
        for d in ('/dev/nvidia0','/dev/nvidiactl','/dev/nvidia-uvm','/dev/nvidia-uvm-tools'):
            cmd += ['--dev-bind',d,d]
    for src,dst in mounts.items():
        cmd += ['--ro-bind',str(src),dst]
    env = dict(PATH='/usr/bin:/bin',LC_ALL='C.UTF-8',HOME='/tmp',PYTHONNOUSERSITE='1',
               CUDA_VISIBLE_DEVICES='0' if is_gpu else '',TORCH_HOME='/model',PYTHONPATH='/deps',
               OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='4',OMP_NUM_THREADS='4',NUMEXPR_NUM_THREADS='1')
    for k,v in env.items():
        cmd += ['--setenv',k,v]
    for k in ('time','opens'):
        (out/k).touch()
        cmd+=['--bind',str(out/k),'/tmp/'+k]
    cmd += ['--chdir','/code','--','strace','-f','-qq','-yy','-z','-s','512','-e','trace=open,openat',
            '-o','/tmp/opens','/usr/bin/time','-v','-o','/tmp/time',
            '/opt/python/bin/python','-B','/code/entry.py',kind]
    inp=out/'stream.in'
    with inp.open('xb') as f:
        for array in arrays:
            np.save(f,array,allow_pickle=False)
    audit=dict(kind=kind,cmd=cmd,model=WEIGHTS.get(kind),source={str(k):sha(k) for k in mounts if k.is_file()},
               input_sha256=sha(inp), input_bytes=inp.stat().st_size, shapes=[list(a.shape) for a in arrays],
               free_gib=storage(cfg,out))
    start=time.monotonic()
    with lock(work/'.phase12-gpu0.lock') if is_gpu else contextlib.nullcontext():
        if is_gpu:
            audit['gpu']=gpu()
            if audit['gpu']['free_mib']<cfg['min_gpu_free_mib']:
                write(out/'audit.json',audit)
                raise RuntimeError('Insufficient GPU headroom')
        audit['started']=now()
        with inp.open('rb') as f,(out/'result').open('xb') as g,(out/'err').open('xb') as log:
            child=subprocess.Popen(cmd, stdin=f,stdout=g,stderr=log,close_fds=True)
            audit['pid']=child.pid
            write(out/'audit.json',audit)
            audit['exit']=child.wait()
        audit.update(ended=now(),seconds=time.monotonic()-start,sha256=sha(out/'result'))
        write(out/'audit.json',audit)
    if audit['exit']:
        raise RuntimeError((out/'err').read_text()[-1800:])
    inp.unlink()  # only temporary serialized copy, digest retained
    return out/'result'
